"""The order of the pipeline's stages and its three paths, with every outside service faked."""

import dataclasses

import pytest

import pipeline
from config import load_config
from parameters import ExtractionError
from plan import GeneratedPlan, QueryPlan

CONFIG = load_config().pipeline
ROWS = [{"mmsi": 266331000}]
PLAN = QueryPlan.model_validate({
    "intent": "Find a vessel MMSI by vessel name",
    "select": ["mmsi"],
    "parameters": [{"name": "vessel_name", "extractor": "vessel_name_from_db", "value": "STENA GERMANICA"}],
    "filters": [{"field": "name", "operator": "eq", "parameter": "vessel_name"}],
})
SQL = "SELECT DISTINCT mmsi FROM ais_all WHERE name = 'STENA GERMANICA' LIMIT 1"
QUESTION = "what is the mmsi of the vessel STENA GERMANICA"


@pytest.fixture
def fakes(monkeypatch):
    """Replaces every outside service. Returns the list of templates that were stored."""
    stored = []
    monkeypatch.setattr(pipeline, "embed", lambda text: [0.1, 0.2])
    monkeypatch.setattr(pipeline, "select_cached_template", lambda question, embedding, config, report: None)
    monkeypatch.setattr(pipeline, "generate_plan", lambda question: GeneratedPlan(corrected_question="Fixed?", query_plan=PLAN))
    monkeypatch.setattr(pipeline, "validate", lambda sql, question: (sql, ROWS, 0))
    monkeypatch.setattr(pipeline, "query_db", lambda sql: ROWS)
    monkeypatch.setattr(pipeline, "prompt_llm", lambda prompt, instruction: "The MMSI is 266331000.")
    monkeypatch.setattr(pipeline, "store_template", lambda *arguments: stored.append(arguments))
    return stored


def test_a_new_question_is_generated_validated_and_stored(fakes):
    report = pipeline.run_query(QUESTION, CONFIG)

    assert (report.path, report.error) == ("generated", None)
    assert (report.sql, report.rows, report.answer) == (SQL, ROWS, "The MMSI is 266331000.")
    assert report.template_stored and len(fakes) == 1
    assert list(report.stage_ms) == ["embed_question", "plan_generation", "plan_resolve", "validation", "answer"]


def test_validation_can_be_switched_off(fakes):
    report = pipeline.run_query(QUESTION, dataclasses.replace(CONFIG, validate=False))

    assert report.path == "generated"
    assert "validation" not in report.stage_ms and "db_query" in report.stage_ms


def test_a_template_is_not_stored_when_validation_changed_the_sql(fakes, monkeypatch):
    monkeypatch.setattr(pipeline, "validate", lambda sql, question: ("SELECT 1", ROWS, 0))
    report = pipeline.run_query(QUESTION, CONFIG)

    assert report.sql == "SELECT 1"
    assert not report.template_stored and fakes == []


def test_a_cached_template_is_reused_without_asking_the_llm_for_a_plan(fakes, monkeypatch):
    monkeypatch.setattr(pipeline, "select_cached_template", lambda *arguments: PLAN.reusable_template())
    monkeypatch.setattr(pipeline, "generate_plan", lambda question: pytest.fail("the LLM must not be asked for a plan"))

    report = pipeline.run_query(QUESTION, CONFIG)

    assert (report.path, report.sql, report.rows) == ("cache_reuse", SQL, ROWS)
    assert list(report.stage_ms) == ["embed_question", "template_resolve", "db_query", "answer"]


def test_a_template_that_cannot_be_filled_in_falls_back_to_generating(fakes, monkeypatch):
    def cannot_fill_in(question, template):
        if template.parameters[0].value is None:
            raise ExtractionError("no matching value was found")
        return template.model_copy(update={"filters": [], "all": True})

    monkeypatch.setattr(pipeline, "select_cached_template", lambda *arguments: PLAN.reusable_template())
    monkeypatch.setattr(pipeline, "resolve_parameters", cannot_fill_in)

    report = pipeline.run_query(QUESTION, CONFIG)

    assert (report.path, report.error) == ("cache_fallback", None)
    assert "plan_generation" in report.stage_ms


def test_a_failing_stage_is_reported_and_not_raised(fakes, monkeypatch):
    def database_is_down(sql, question):
        raise ConnectionError("database unreachable")

    monkeypatch.setattr(pipeline, "validate", database_is_down)
    report = pipeline.run_query(QUESTION, CONFIG)

    assert report.path == "failed"
    assert report.error == "validation: database unreachable"


def test_a_failing_answer_still_returns_the_rows(fakes, monkeypatch):
    def llm_is_down(prompt, instruction):
        raise RuntimeError("LLM API error")

    monkeypatch.setattr(pipeline, "prompt_llm", llm_is_down)
    report = pipeline.run_query(QUESTION, CONFIG)

    assert (report.error, report.rows) == (None, ROWS)
    assert report.answer == "Here are the results I found."
