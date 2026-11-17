"""From the LLM's JSON reply to SQL: parsing the plan, filling in parameters, building SQL."""

import json

import pytest
from pydantic import ValidationError

import db
import plan as plan_module
from build_sql import build_sql
from plan import PlanError, QueryPlan, generate_plan
from resolve import resolve_parameters


def make_plan(**changes) -> QueryPlan:
    """The plan for "the MMSI of the vessel named X", with the changes applied."""
    plan = {
        "intent": "Find a vessel MMSI by vessel name",
        "select": ["mmsi"],
        "parameters": [{"name": "vessel_name", "extractor": "vessel_name_from_db", "value": "RODSAND"}],
        "filters": [{"field": "name", "operator": "eq", "parameter": "vessel_name"}],
    }
    return QueryPlan.model_validate({**plan, **changes})


def sql_for(question: str, plan: QueryPlan) -> str:
    return build_sql(resolve_parameters(question, plan))


# ---- Parsing the LLM reply ----

def test_generate_plan_parses_the_reply_even_inside_code_fences(monkeypatch):
    reply = {"corrected_question": "Show me cargo ships.", "query_plan": {
        "intent": "List cargo vessels", "filters": [{"field": "ship_type", "operator": "eq", "value": "Cargo"}]}}
    monkeypatch.setattr(plan_module, "prompt_llm", lambda prompt, instruction: f"```json\n{json.dumps(reply)}\n```")

    generated = generate_plan("show me cargo ships")

    assert generated.corrected_question == "Show me cargo ships."
    assert build_sql(generated.query_plan) == "SELECT * FROM ais_all WHERE ship_type = 'Cargo'"


@pytest.mark.parametrize("bad_plan", [
    {"filters": [{"field": "password", "operator": "eq", "value": "x"}]},   # invented field
    {"filters": [{"field": "name", "operator": "like", "value": "x"}]},     # invented operator
    {"select": ["mmsi; DROP TABLE ais_all"]},                               # not a field
    {"sql": "SELECT 1"},                                                    # invented key
])
def test_a_plan_with_anything_invented_is_rejected(bad_plan):
    with pytest.raises(ValidationError):
        QueryPlan.model_validate(bad_plan)


# ---- Filling in parameters ----

def test_a_new_plan_uses_the_value_the_llm_supplied():
    assert sql_for("anything", make_plan()) == "SELECT DISTINCT mmsi FROM ais_all WHERE name = 'RODSAND' LIMIT 1"


def test_a_number_the_llm_wrote_as_text_is_accepted():
    plan = QueryPlan.model_validate({
        "intent": "Find fast reports of one vessel",
        "parameters": [{"name": "mmsi", "extractor": "mmsi", "value": "245319000"},
                       {"name": "speed", "extractor": "number", "value": "5.5"}],
        "filters": [{"field": "mmsi", "operator": "eq", "parameter": "mmsi"},
                    {"field": "sog", "operator": "gt", "parameter": "speed"}],
    })
    assert sql_for("anything", plan) == "SELECT * FROM ais_all WHERE mmsi = 245319000 AND sog > 5.5"


def test_a_stored_template_takes_its_value_from_the_new_question():
    template = make_plan().reusable_template()
    assert template.parameters[0].value is None

    sql = sql_for("what is the mmsi of the vessel STENA GERMANICA", template)

    assert sql == "SELECT DISTINCT mmsi FROM ais_all WHERE name = 'STENA GERMANICA' LIMIT 1"
    assert template.filters[0].value is None, "the template itself must stay reusable"


def test_date_range_and_number_parameters():
    plan = QueryPlan.model_validate({
        "intent": "List fast vessels in a date range",
        "parameters": [
            {"name": "start", "extractor": "date_range_start"},
            {"name": "end", "extractor": "date_range_end"},
            {"name": "speed", "extractor": "number"},
        ],
        "filters": [
            {"field": "ts_raw", "operator": "gte", "parameter": "start"},
            {"field": "ts_raw", "operator": "lte", "parameter": "end"},
            {"field": "sog", "operator": "gt", "parameter": "speed"},
        ],
        "limit": 10,
    })
    question = "show 10 ships faster than 5 knots between 2026-09-08 and 2026-09-10 at 12:00:00"
    assert sql_for(question, plan) == (
        "SELECT * FROM ais_all WHERE ts_raw::date >= DATE '2026-09-08' "
        "AND ts_raw <= TIMESTAMP '2026-09-10 12:00:00' AND sog > 5.0 LIMIT 10"
    )
    with pytest.raises(PlanError, match="does not match the template operator"):
        sql_for("show 10 ships slower than 5 knots between 2026-09-08 and 2026-09-10", plan)


def test_a_zone_must_exist_and_match_the_question(monkeypatch):
    monkeypatch.setattr(db, "load_zone_names", lambda: {"AALBORG": ["Aalborg Havn"], "SKAGEN": []})
    plan = QueryPlan.model_validate({
        "intent": "List vessels inside a zone",
        "filters": [{"field": "zone", "operator": "eq", "value": "aalborg havn"}],
    })
    assert "z.name = 'AALBORG'" in sql_for("show ships in Aalborg", plan)
    with pytest.raises(PlanError, match="does not match the zone in the question"):
        sql_for("show ships in Skagen", plan)


@pytest.mark.parametrize("changes, message", [
    ({"intent": " "}, "non-empty intent"),
    ({"parameters": []}, "undefined query parameter"),
    ({"filters": [{"field": "name", "operator": "eq", "value": "X"}]}, "not referenced"),
    ({"filters": [{"field": "name", "operator": "eq"}]}, "exactly one"),
    ({"filters": [{"field": "sog", "operator": "eq", "parameter": "vessel_name"}]}, "cannot provide a value"),
    ({"parameters": [{"name": "vessel_name", "extractor": "mmsi", "value": 123}],
      "filters": [{"field": "mmsi", "operator": "eq", "parameter": "vessel_name"}]}, "nine-digit"),
    ({"parameters": [{"name": "vessel_name", "extractor": "number", "value": "fast"}],
      "filters": [{"field": "sog", "operator": "gt", "parameter": "vessel_name"}]}, "finite number"),
])
def test_an_inconsistent_plan_is_rejected(changes, message):
    with pytest.raises(PlanError, match=message):
        resolve_parameters("anything", make_plan(**changes))


# ---- Building SQL ----

def test_text_values_are_quoted_so_they_cannot_break_out():
    plan = QueryPlan.model_validate({"filters": [{"field": "name", "operator": "eq", "value": "O'HARA'; DROP TABLE x"}]})
    assert build_sql(plan) == "SELECT * FROM ais_all WHERE name = 'O''HARA''; DROP TABLE x'"


def test_count_order_and_limit():
    count = QueryPlan.model_validate({"count": True, "filters": [{"field": "ts_raw", "operator": "eq", "value": "2026-09-08"}]})
    assert build_sql(count) == "SELECT COUNT(*) FROM ais_all WHERE ts_raw::date = DATE '2026-09-08'"

    fastest = QueryPlan.model_validate({"select": ["name", "sog"], "order_by": {"field": "sog", "direction": "desc"}, "limit": 5})
    assert build_sql(fastest) == "SELECT name, sog FROM ais_all ORDER BY sog DESC LIMIT 5"

    assert build_sql(QueryPlan.model_validate({"all": True})) == "SELECT * FROM ais_all"


@pytest.mark.parametrize("bad_plan", [
    {},                                                                         # would return the whole table
    {"all": True, "filters": [{"field": "mmsi", "operator": "eq", "value": 219026257}]},
    {"count": True, "limit": 5},
    {"select": ["zone"], "all": True},
    {"select": ["name", "name"], "all": True},
    {"all": True, "limit": 0},
    {"filters": [{"field": "mmsi", "operator": "eq", "value": "219026257"}]},   # text where a number belongs
    {"filters": [{"field": "sog", "operator": "gt", "value": "5; DROP TABLE x"}]},
    {"filters": [{"field": "name", "operator": "gt", "value": "A"}]},           # text only supports eq and ne
    {"filters": [{"field": "ts_raw", "operator": "eq", "value": "yesterday"}]},
    {"filters": [{"field": "name", "operator": "eq", "parameter": "unresolved"}]},
])
def test_a_plan_that_makes_no_sense_as_a_query_is_rejected(bad_plan):
    with pytest.raises(PlanError):
        build_sql(QueryPlan.model_validate(bad_plan))
