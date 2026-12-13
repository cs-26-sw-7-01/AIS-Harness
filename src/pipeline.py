"""The query pipeline: from a question to SQL, rows and a short text answer.

    1. embed the question and look up similar templates in Qdrant
    2. ask Jev which template fits, if any
    3. reuse the selected template, or have the LLM write a new one
    4. write the short text answer from the rows

A template is a query plan (plan.py) or SQL with placeholders (direct.py), depending on
`sql_generation` in config.toml. Everything else is the same for both kinds.

`run_query` is the entry point for both the server and the benchmark.
"""

import logging
import time
from collections.abc import Sequence

from src.utils.answer import format_answer
from src.caching.cache import embed, find_cached_templates, store_template
from src.core.config import PipelineConfig
from src.core.db import query_db
import src.core.jev as jev
from src.sql_generation.direct import generate_sql
from src.caching.parameters import ExtractionError
from src.sql_generation.plan import generate_plan
from src.sql_generation.template import TemplateError
from benchmark.report import QueryReport, current_report
from src.caching.resolve import resolve_parameters
from src.validation.validation import ValidationError, validate

log = logging.getLogger(__name__)

# The stage names for generating a template and resolving its parameters, per `sql_generation`.
GENERATION_STAGE = {"plan": "plan_generation", "direct": "sql_generation"}
RESOLVE_STAGE = {"plan": "plan_resolve", "direct": "sql_resolve"}


def run_query(question: str, config: PipelineConfig) -> QueryReport:
    """Runs the whole pipeline. It never raises: a failure is reported in `report.error`.

    The server passes [pipeline] from config.toml.
    """
    report = QueryReport(question=question)
    # While the pipeline runs, LLM calls and database queries are recorded in this report.
    token = current_report.set(report)
    started = time.perf_counter()
    try:
        run_pipeline(question, config, report)
    except (TemplateError, ExtractionError):
        # The question mentions something that is not in the data. That is not a server failure.
        report.path = "unanswerable"
        report.answer = "I couldn't answer that: the question mentions something that isn't in the data."
    except ValidationError as error:
        report.path = "unanswerable"
        # Kept so the benchmark records why validation gave up.
        report.validation_errors = [str(error)]
        report.answer = "I couldn't produce a result for this question that I can be certain is correct."
    except Exception as error:
        # The stage that was running when it went wrong tells where to look.
        report.path = "failed"
        report.error = f"{report.last_stage}: {error}"
    finally:
        current_report.reset(token)
    report.total_ms = round((time.perf_counter() - started) * 1000, 1)
    return report


def run_pipeline(question: str, config: PipelineConfig, report: QueryReport) -> None:

    embedding: list[float] = []
    template = None

    if config.cache:
        # 1. Turn the question into a vector.
        with report.stage("embed_question"):
            embedding = embed(question)

        # 2. Look for a stored template that fits the question.
        templates = find_cached_templates(question, embedding, config, report)
        if templates:
            # 3. Let Jev choose among the usable templates.
            descriptions = {
                template_id: f"Intent: {template.intent}. Template: {template.describe_for_jev()}."
                for template_id, template in templates.items()
            }
            report.jev_candidates = len(descriptions)
            with report.stage("jev"):
                selection = jev.select_candidate(question, descriptions, config.jev_timeout_secs)
                log.info("JEV selected: %s", selection)
            below_min_confidence = selection.confidence < config.jev_confidence_requirement
            report.jev = {
                "selected": selection.choice is not None,
                "confidence": selection.confidence,
                "choice_probability": selection.choice_probability,
                "below_min_confidence": below_min_confidence,
                "input_tokens": selection.input_tokens,
                "output_tokens": selection.output_tokens,
            }

            # An uncertain selection is not reused: a wrong template gives a wrong answer
            # without any error, while generating new SQL only costs time.
            if selection.choice is not None and not below_min_confidence:
                template = templates[selection.choice]
            else:
                reason = "no template selected" if selection.choice is None else "confidence below threshold"
                log.info(
                    "Not reusing cached template: reason=%s choice=%s confidence=%.2f threshold=%.2f",
                    reason, selection.choice, selection.confidence, config.jev_confidence_requirement,
                )

        # 4. Reuse the selected template, or generate new SQL if there is none or it cannot be filled in.
        reused_sql = None
        if template is not None:
            try:
                with report.stage("template_resolve"):
                    reused_sql = resolve_parameters(question, template, cached=True)
            except (TemplateError, ExtractionError) as error:
                # A database error is not caught here: it would fail for a new template too.
                log.warning("cached parameter resolution failed; generating a new template: %s", error)

        if reused_sql is not None:
            # Reused templates skip validation on purpose: they were validated when first stored.
            log.info("SQL succesfully generated from template: %s", reused_sql)
            with report.stage("db_query"):
                report.sql, report.rows = reused_sql, query_db(reused_sql)
            report.jev_hit = True
            report.path = "cache_reuse"
        else:
            log.info("Generating new SQL")
            generate_new_sql(question, embedding, config, report)
            report.path = "generated" if template is None else "cache_fallback"

    else:
        log.info("Generating new SQL")
        generate_new_sql(question, embedding, config, report)
        report.path = "generated"

    # 5. Write the short text answer.
    with report.stage("answer"):
        report.answer = format_answer(report.rows)


def generate(question: str, config: PipelineConfig, errors: Sequence[str] = ()) -> tuple[object, str]:
    """The LLM writes a new template. Returns it with the corrected wording of the question.

    Non-empty `errors` come from a failed validation attempt and are shown to the LLM.
    """
    if config.sql_generation == "direct":
        return generate_sql(question, errors)
    return generate_plan(question, errors)


def generate_new_sql(question: str, embedding: list[float], config: PipelineConfig, report: QueryReport) -> None:
    """The LLM writes a template, the template becomes SQL, and the SQL runs."""
    with report.stage(GENERATION_STAGE[config.sql_generation]):
        template, corrected_question = generate(question, config)
    with report.stage(RESOLVE_STAGE[config.sql_generation]):
        draft_sql = resolve_parameters(question, template, cached=False)

    def regenerate(errors: list[str]) -> tuple[str, object, str]:
        """Validation calls this after a failed attempt, to start over from a new template."""
        new_template, new_corrected_question = generate(question, config, errors)
        new_sql = resolve_parameters(question, new_template, cached=False)
        return new_sql, new_template, new_corrected_question

    if config.validate:
        with report.stage("validation"):
            validated = validate(draft_sql, question, template, corrected_question, regenerate)
        report.sql, report.rows, report.validation_retries, report.validation_errors = validated.sql, validated.rows, validated.retries, validated.errors
        # After a retry, the template that produced the final SQL is the regenerated one.
        template, corrected_question = validated.template, validated.corrected_question
    else:
        with report.stage("db_query"):
            report.sql, report.rows = draft_sql, query_db(draft_sql)

    if config.cache:

        # Store the template for later questions. This is best-effort: the user still gets an
        # answer when it fails, but the reason is reported because the cache stops learning.
        corrected_question = corrected_question.strip()
        if not corrected_question:
            report.template_not_stored_reason = "the LLM returned an empty corrected_question"
        else:
            try:
                store_template(question, corrected_question, embedding, template, config, report)
                report.template_stored = True
            except Exception as error:
                report.template_not_stored_reason = f"storing the query template failed: {error}"
        if report.template_not_stored_reason:
            log.warning("template not stored: %s", report.template_not_stored_reason)
    else:
        log.info("template not stored because cache: %s", config.cache)
