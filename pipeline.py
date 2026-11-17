"""The query pipeline: from a question to SQL, rows and a short text answer.

    1. embed the question
    2. look for a stored query template that fits it (Qdrant, then Jev)
    3. reuse that template, or have the LLM write a new query plan
    4. write the short text answer

`run_query` is the entry point for both the server and the benchmark.
"""

import json
import logging
import time

from build_sql import build_sql
from cache import embed, select_cached_template, store_template
from config import PipelineConfig
from db import query_db
from llm import prompt_llm
from parameters import ExtractionError
from plan import PlanError, generate_plan
from report import QueryReport
from resolve import resolve_parameters
from validation import validate

log = logging.getLogger(__name__)

ANSWER_INSTRUCTION = (
    "You answer questions about maritime vessel data. "
    "The data provided is the result of a database search that was already filtered to match "
    "the question, so every row in it is a match. "
    "Using only the data provided, reply in 1-3 plain-text sentences. "
    "Do not mention SQL, JSON or databases. "
    "Only if the data is an empty list, say no matching vessels were found."
)


def run_query(question: str, config: PipelineConfig) -> QueryReport:
    """Runs the whole pipeline. It never raises: a failure is reported in `report.error`.

    The server passes [pipeline] from config.toml, the benchmark one of the [ablations].
    """
    report = QueryReport(question=question)
    started = time.perf_counter()
    try:
        run_pipeline(question, config, report)
    except Exception as error:
        # The stage that was running when it went wrong tells where to look.
        report.path = "failed"
        report.error = f"{report.last_stage}: {error}"
    report.total_ms = round((time.perf_counter() - started) * 1000, 1)
    return report


def run_pipeline(question: str, config: PipelineConfig, report: QueryReport) -> None:
    # 1. Turn the question into a vector.
    with report.stage("embed_question"):
        embedding = embed(question)

    # 2. Look for a stored template that fits the question.
    template = select_cached_template(question, embedding, config, report)

    # 3. Reuse that template, or generate new SQL if there is none or it cannot be filled in.
    reused_sql = None
    if template is not None:
        try:
            with report.stage("template_resolve"):
                reused_sql = build_sql(resolve_parameters(question, template))
        except (PlanError, ExtractionError):
            report.path = "cache_fallback"

    if reused_sql is not None:
        # Reused templates skip validation on purpose: they were validated when first stored.
        with report.stage("db_query"):
            report.sql, report.rows = reused_sql, query_db(reused_sql)
        report.path = "cache_reuse"
    else:
        generate_new_sql(question, embedding, config, report)
        if report.path != "cache_fallback":
            report.path = "generated"

    # 4. Write the short text answer. A failure here still returns the rows.
    try:
        with report.stage("answer"):
            report.answer = write_answer(question, report.rows, config.max_answer_data_chars)
    except Exception as error:
        log.warning("answer generation failed: %s", error)
        report.answer = "Here are the results I found."


def generate_new_sql(question: str, embedding: list[float], config: PipelineConfig, report: QueryReport) -> None:
    """The LLM writes a query plan, the plan becomes SQL, and the SQL runs."""
    with report.stage("plan_generation"):
        generated = generate_plan(question)
    with report.stage("plan_resolve"):
        draft_sql = build_sql(resolve_parameters(question, generated.query_plan))

    if config.validate:
        with report.stage("validation"):
            report.sql, report.rows, report.validation_retries = validate(draft_sql, question)
    else:
        with report.stage("db_query"):
            report.sql, report.rows = draft_sql, query_db(draft_sql)

    # Store the plan as a template for later questions. This is best-effort: the user
    # still gets an answer when it fails, the cache just does not learn from this question.
    corrected_question = generated.corrected_question.strip()
    if report.sql != draft_sql:
        log.warning("template not stored: validation changed the SQL, so the plan no longer matches it")
    elif not corrected_question:
        log.warning("template not stored: the LLM returned an empty corrected_question")
    else:
        try:
            store_template(question, corrected_question, embedding, generated.query_plan, config, report)
            report.template_stored = True
        except Exception as error:
            log.warning("template not stored: %s", error)


def write_answer(question: str, rows: list[dict], max_data_chars: int) -> str:
    """An LLM describes the rows in 1-3 sentences. It only sees the first part of large results."""
    data = json.dumps(rows)[:max_data_chars]
    return prompt_llm(f"Question: {question}\n\nData:\n{data}", ANSWER_INSTRUCTION)
