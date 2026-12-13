"""The order of the pipeline's stages and its three paths, with every other module faked."""

import dataclasses
from types import SimpleNamespace

import psycopg
import pytest

import src.pipeline as pipeline
import benchmark.report as report_module
from src.core.config import load_config
from src.caching.parameters import ExtractionError
from src.core.jev import JevSelection
from src.sql_generation.template import TemplateError

CONFIG = dataclasses.replace(load_config().pipeline, validate=True, sql_generation="plan")
ROWS = [{"mmsi": 266331000}]
ANSWER = "Found 1 matching result: MMSI: 266331000."
QUESTION = "what is the mmsi of the vessel STENA GERMANICA"
# Templates are only passed along by the pipeline, so a name is enough here.
PLAN, SECOND_PLAN, DIRECT = "plan", "second plan", "direct template"


class CachedTemplate(str):
    intent = "Find a cached result"

    def describe_for_jev(self):
        return "Select mmsi; filters: [name = (VesselNameFromDb parameter)]"


STORED = CachedTemplate("stored template")
SQL = {PLAN: "SELECT plan", SECOND_PLAN: "SELECT second_plan", DIRECT: "SELECT direct", STORED: "SELECT stored"}


@pytest.fixture
def fakes(monkeypatch):
    """Replaces every outside service. Returns the list of templates that were stored."""
    stored = []

    def validate(sql, question, template, corrected_question, regenerate):
        return SimpleNamespace(sql=sql, rows=ROWS, retries=0, errors=[], template=template,
                               corrected_question=corrected_question)

    def store_template(question, corrected_question, embedding, template, config, report):
        stored.append((corrected_question, template))

    monkeypatch.setattr(pipeline, "embed", lambda text: [0.1, 0.2])
    monkeypatch.setattr(pipeline, "find_cached_templates", lambda question, embedding, config, report: {})
    monkeypatch.setattr(pipeline, "generate_plan", lambda question, errors=(): (PLAN, "Fixed?"))
    monkeypatch.setattr(pipeline, "generate_sql", lambda question, errors=(): (DIRECT, "Fixed directly?"))
    monkeypatch.setattr(pipeline, "resolve_parameters", lambda question, template, cached: SQL[template])
    monkeypatch.setattr(pipeline, "validate", validate)
    monkeypatch.setattr(pipeline, "query_db", lambda sql: ROWS)
    monkeypatch.setattr(pipeline, "store_template", store_template)
    return stored


def cache_template(monkeypatch, selection):
    seen = {}

    def find_cached_templates(question, embedding, config, report):
        with report.stage("qdrant_search"):
            pass
        return {"template_0": STORED}

    def select_candidate(question, candidates, timeout_secs):
        seen.update(candidates)
        return selection

    monkeypatch.setattr(pipeline, "find_cached_templates", find_cached_templates)
    monkeypatch.setattr(pipeline.jev, "select_candidate", select_candidate)
    return seen


def test_a_new_question_is_generated_validated_and_stored(fakes):
    report = pipeline.run_query(QUESTION, CONFIG)

    assert (report.path, report.error) == ("generated", None)
    assert report.origin == "generated"
    assert (report.sql, report.rows, report.answer) == (SQL[PLAN], ROWS, ANSWER)
    assert (report.template_stored, report.template_not_stored_reason) == (True, None)
    assert fakes == [("Fixed?", PLAN)]
    assert list(report.stage_ms) == ["embed_question", "plan_generation", "plan_resolve", "validation", "answer"]
    assert [span["stage"] for span in report.spans] == list(report.stage_ms)


def test_direct_mode_uses_the_sql_generator_and_its_own_stage_names(fakes):
    report = pipeline.run_query(QUESTION, dataclasses.replace(CONFIG, sql_generation="direct"))

    assert (report.path, report.sql) == ("generated", SQL[DIRECT])
    assert report.origin == "generated"
    assert fakes == [("Fixed directly?", DIRECT)]
    assert list(report.stage_ms) == ["embed_question", "sql_generation", "sql_resolve", "validation", "answer"]


def test_validation_can_be_switched_off(fakes):
    report = pipeline.run_query(QUESTION, dataclasses.replace(CONFIG, validate=False))

    assert (report.path, report.sql, report.rows) == ("generated", SQL[PLAN], ROWS)
    assert "validation" not in report.stage_ms and "db_query" in report.stage_ms
    assert report.template_stored


def test_after_a_validation_retry_the_regenerated_template_is_stored(fakes, monkeypatch):
    def generate_plan(question, errors=()):
        return (SECOND_PLAN, "Second wording?") if errors else (PLAN, "Fixed?")

    def validate(sql, question, template, corrected_question, regenerate):
        new_sql, new_template, new_corrected_question = regenerate(["semantic validation failed: Contradiction"])
        return SimpleNamespace(sql=new_sql, rows=ROWS, retries=1, errors=["retried once"],
                               template=new_template, corrected_question=new_corrected_question)

    monkeypatch.setattr(pipeline, "generate_plan", generate_plan)
    monkeypatch.setattr(pipeline, "validate", validate)

    report = pipeline.run_query(QUESTION, CONFIG)

    assert (report.sql, report.validation_retries) == (SQL[SECOND_PLAN], 1)
    assert fakes == [("Second wording?", SECOND_PLAN)]
    assert report.template_stored


def test_a_template_that_cannot_be_stored_still_gives_an_answer(fakes, monkeypatch):
    def qdrant_is_down(*arguments):
        raise ConnectionError("qdrant unreachable")

    monkeypatch.setattr(pipeline, "store_template", qdrant_is_down)
    report = pipeline.run_query(QUESTION, CONFIG)

    assert (report.error, report.rows, report.template_stored) == (None, ROWS, False)
    assert report.template_not_stored_reason == "storing the query template failed: qdrant unreachable"

    monkeypatch.setattr(pipeline, "generate_plan", lambda question, errors=(): (PLAN, "  "))
    report = pipeline.run_query(QUESTION, CONFIG)
    assert report.template_not_stored_reason == "the LLM returned an empty corrected_question"


def test_a_cached_template_is_reused_without_generating_or_validating(fakes, monkeypatch):
    resolved = []
    cache_template(monkeypatch, JevSelection("template_0", 0.95, 0.9, input_tokens=50, output_tokens=1))

    def resolve_parameters(question, template, cached):
        resolved.append((template, cached))
        return SQL[template]

    monkeypatch.setattr(pipeline, "resolve_parameters", resolve_parameters)
    monkeypatch.setattr(pipeline, "generate_plan", lambda *arguments: pytest.fail("the LLM must not be asked for a plan"))
    monkeypatch.setattr(pipeline, "validate", lambda *arguments: pytest.fail("reused templates are not validated"))

    report = pipeline.run_query(QUESTION, CONFIG)

    assert (report.path, report.sql, report.rows, report.answer) == ("cache_reuse", SQL[STORED], ROWS, ANSWER)
    assert report.origin == "cached"
    assert resolved == [(STORED, True)]
    assert report.jev_hit and not report.template_stored and fakes == []
    assert list(report.stage_ms) == ["embed_question", "qdrant_search", "jev", "template_resolve", "db_query", "answer"]


def test_jev_runs_as_a_pipeline_stage_and_gates_low_confidence_choices(fakes, monkeypatch):
    descriptions = cache_template(
        monkeypatch, JevSelection("template_0", 0.6, 0.8, input_tokens=40, output_tokens=1)
    )

    report = pipeline.run_query(QUESTION, CONFIG)

    assert (report.path, report.jev_hit) == ("generated", False)
    assert report.jev_candidates == 1
    assert descriptions == {
        "template_0": "Intent: Find a cached result. Template: "
        "Select mmsi; filters: [name = (VesselNameFromDb parameter)]."
    }
    assert report.jev == {"selected": True, "confidence": 0.6, "choice_probability": 0.8,
                          "below_min_confidence": True, "input_tokens": 40, "output_tokens": 1}
    assert list(report.stage_ms) == ["embed_question", "qdrant_search", "jev", "plan_generation",
                                     "plan_resolve", "validation", "answer"]


@pytest.mark.parametrize("error", [ExtractionError("no matching value was found"), TemplateError("unknown parameter")])
def test_a_template_that_cannot_be_filled_in_falls_back_to_generating(fakes, monkeypatch, error):
    def resolve_parameters(question, template, cached):
        if cached:
            raise error
        return SQL[template]

    cache_template(monkeypatch, JevSelection("template_0", 0.95, 0.9))
    monkeypatch.setattr(pipeline, "resolve_parameters", resolve_parameters)

    report = pipeline.run_query(QUESTION, CONFIG)

    assert (report.path, report.error, report.sql) == ("cache_fallback", None, SQL[PLAN])
    assert report.origin == "cached"
    assert not report.jev_hit
    assert fakes == [("Fixed?", PLAN)]
    assert list(report.stage_ms) == ["embed_question", "qdrant_search", "jev", "template_resolve",
                                     "plan_generation", "plan_resolve", "validation", "answer"]


def test_a_database_error_while_filling_in_a_cached_template_is_not_a_fallback(fakes, monkeypatch):
    def database_is_down(question, template, cached):
        raise psycopg.OperationalError("database unreachable")

    cache_template(monkeypatch, JevSelection("template_0", 0.95, 0.9))
    monkeypatch.setattr(pipeline, "resolve_parameters", database_is_down)

    report = pipeline.run_query(QUESTION, CONFIG)

    assert (report.path, report.error) == ("failed", "template_resolve: database unreachable")
    assert report.origin is None
    assert "plan_generation" not in report.stage_ms
    assert list(report.stage_ms) == ["embed_question", "qdrant_search", "jev", "template_resolve"]


def test_a_failing_stage_is_reported_and_not_raised(fakes, monkeypatch):
    def validation_fails(*arguments):
        raise RuntimeError("validation failed after max retries: a; b")

    monkeypatch.setattr(pipeline, "validate", validation_fails)
    report = pipeline.run_query(QUESTION, CONFIG)

    assert report.path == "failed"
    assert report.error == "validation: validation failed after max retries: a; b"
    assert fakes == []


def test_the_report_is_the_current_report_only_while_the_pipeline_runs(fakes, monkeypatch):
    def query_db(sql):
        report_module.record_db_query("query", ms=3.21, ok=True, rows=len(ROWS))
        return ROWS

    monkeypatch.setattr(pipeline, "query_db", query_db)
    report = pipeline.run_query(QUESTION, dataclasses.replace(CONFIG, validate=False))

    assert report.db_queries == [{"purpose": "query", "stage": "db_query", "ms": 3.2, "ok": True, "rows": 1}]
    assert report_module.current_report.get() is None


def test_cache_can_be_switched_off(fakes, monkeypatch):
    monkeypatch.setattr(pipeline, "embed", lambda *arguments: pytest.fail("embedding must not run when cache is disabled"))
    monkeypatch.setattr(pipeline, "find_cached_templates",
                        lambda *arguments: pytest.fail("cache lookup must not run when cache is disabled"))
    monkeypatch.setattr(pipeline, "store_template",
                        lambda *arguments: pytest.fail("cache storage must not run when cache is disabled"))

    report = pipeline.run_query(QUESTION, dataclasses.replace(CONFIG, cache=False))

    assert (report.path, report.sql, report.rows) == ("generated", SQL[PLAN], ROWS)
    assert report.origin == "generated"
    assert (report.template_stored, report.template_not_stored_reason) == (False, None)
    assert list(report.stage_ms) == ["plan_generation", "plan_resolve", "validation", "answer"]


def test_cache_disabled_still_runs_the_database_query(fakes):
    report = pipeline.run_query(
        QUESTION,
        dataclasses.replace(CONFIG, cache=False, validate=False),
    )

    assert (report.path, report.sql, report.rows) == ("generated", SQL[PLAN], ROWS)
    assert "embed_question" not in report.stage_ms
    assert "db_query" in report.stage_ms
    assert fakes == []
