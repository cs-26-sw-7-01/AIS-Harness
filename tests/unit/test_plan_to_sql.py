"""From the LLM's JSON reply to SQL: parsing the plan, checking it, filling in values, building SQL.

Filling in values from a question (resolve.py) is tested in test_resolve.py. Here the values
are passed to `to_sql` directly. Most cases are ported from the Rust tests
test_functions_return_sql.rs and test_query_template.rs.
"""

import json

import pytest
from pydantic import ValidationError

import src.sql_generation.plan as plan_module
from src.sql_generation.build_sql import build_sql
from src.sql_generation.plan import PlanError, QueryPlan, generate_plan

ZONE_SQL = (
    "ST_DWithin((CASE WHEN ais_all.latitude BETWEEN -90 AND 90 AND ais_all.longitude BETWEEN -180 AND 180 "
    "THEN ST_SetSRID(ST_MakePoint(ais_all.longitude, ais_all.latitude), 4326)::geography END), "
    "(SELECT ST_Collect(ST_SetSRID(ST_MakePoint(z.longitude, z.latitude), 4326))::geography "
    "FROM zone z WHERE z.name = {name}), 10000)"
)
UNKNOWN_NAME = "name IS NULL OR BTRIM(name) = '' OR LOWER(name) IN ('unknown', 'undefined', 'unknown value')"


def make_plan(**changes) -> QueryPlan:
    """The plan for "the MMSI of the vessel named X", with the changes applied."""
    plan = {
        "intent": "Find a vessel MMSI by vessel name",
        "select": ["mmsi"],
        "parameters": [{"name": "vessel_name", "extractor": "vessel_name_from_db", "value": "RODSAND"}],
        "filters": [{"field": "name", "operator": "eq", "parameter": "vessel_name"}],
    }
    return QueryPlan.model_validate({**plan, **changes})


def sql_for(plan_json: str) -> str:
    return build_sql(QueryPlan.model_validate_json(plan_json))


# ---- Parsing the LLM reply ----

def test_generate_plan_parses_the_reply_even_inside_code_fences(monkeypatch):
    reply = {"corrected_question": " Show me cargo ships. ", "query_plan": {
        "intent": "List cargo vessels", "filters": [{"field": "ship_type", "operator": "eq", "value": "Cargo"}]}}
    monkeypatch.setattr(plan_module, "prompt_llm", lambda prompt, instruction, **_: f"```json\n{json.dumps(reply)}\n```")

    plan, corrected_question = generate_plan("show me cargo ships")

    assert corrected_question == "Show me cargo ships."
    assert build_sql(plan) == "SELECT * FROM ais_all WHERE ship_type = 'Cargo'"


def test_generate_plan_tells_the_llm_why_the_last_attempt_failed(monkeypatch):
    instructions = []

    def fake_llm(prompt, instruction, **_):
        instructions.append(instruction)
        return json.dumps({"corrected_question": "x", "query_plan": {"intent": "i", "all": True}})

    monkeypatch.setattr(plan_module, "prompt_llm", fake_llm)
    generate_plan("q")
    generate_plan("q", ["first error", "second error"])

    assert instructions[0] == plan_module.PLAN_INSTRUCTION
    assert instructions[1] == plan_module.PLAN_INSTRUCTION + (
        "\n\nThe previous validation attempt failed with these errors. "
        "Generate a new plan that addresses them:\n- first error\n- second error"
    )


def test_the_prompt_knows_callsign_and_imo_but_not_quoted_text():
    assert "- callsign: one radio call sign" in plan_module.PLAN_INSTRUCTION
    assert "- imo: one seven-digit IMO number" in plan_module.PLAN_INSTRUCTION
    assert "quoted_text" not in plan_module.PLAN_INSTRUCTION
    assert "data_source_type" not in plan_module.PLAN_INSTRUCTION


@pytest.mark.parametrize("bad_plan", [
    {"filters": [{"field": "password", "operator": "eq", "value": "x"}]},           # invented field
    {"filters": [{"field": "data_source_type", "operator": "eq", "value": "x"}]},   # removed column
    {"filters": [{"field": "name", "operator": "like", "value": "x"}]},             # invented operator
    {"select": ["mmsi; DROP TABLE ais_all"]},                                       # not a field
    {"sql": "SELECT 1"},                                                            # invented key
    {"parameters": [{"name": "x", "extractor": "quoted_text"}]},                    # removed extractor
    {"parameters": [{"name": "x", "extractor": "remove_stop_words"}]},              # invented extractor
])
def test_a_plan_with_anything_invented_is_rejected(bad_plan):
    with pytest.raises(ValidationError):
        QueryPlan.model_validate(bad_plan)


def test_the_old_name_numeric_comparison_still_reads_as_number():
    plan = QueryPlan.model_validate({"parameters": [{"name": "speed", "extractor": "numeric_comparison"}]})
    assert plan.parameters[0].extractor == "number"


# ---- Checking a template before extraction ----

@pytest.mark.parametrize("changes, message", [
    ({"intent": " "}, "non-empty intent"),
    ({"parameters": []}, "undefined query parameter"),
    ({"filters": [{"field": "name", "operator": "eq", "value": "X"}]}, "not referenced"),
    ({"filters": [{"field": "name", "operator": "eq"}]}, "either a literal value or a parameter"),
    ({"filters": [{"field": "name", "operator": "eq", "value": "X", "parameter": "vessel_name"}]}, "both"),
    ({"filters": [{"field": "sog", "operator": "eq", "parameter": "vessel_name"}]}, "cannot provide a value"),
    ({"parameters": [{"name": "vessel_name", "extractor": "mmsi"}]}, "cannot provide a value for field 'name'"),
    ({"parameters": [{"name": "a", "extractor": "number"}, {"name": "b", "extractor": "number"}],
      "filters": [{"field": "sog", "operator": "gt", "parameter": "a"}, {"field": "sog", "operator": "lt", "parameter": "b"}]},
     "at most one 'number' parameter"),
    ({"parameters": [{"name": "c", "extractor": "callsign"}],
      "filters": [{"field": "name", "operator": "eq", "parameter": "c"}]}, "cannot provide a value"),
    ({"filters": [{"field": "name", "operator": "gt", "parameter": "vessel_name"}]}, "only supports 'eq' and 'ne'"),
    ({"select": ["zone"]}, "zone is a spatial filter"),
])
def test_an_inconsistent_template_is_rejected(changes, message):
    with pytest.raises(PlanError, match=message):
        make_plan(**changes).check()


def test_callsign_and_imo_parameters_are_accepted():
    plan = QueryPlan.model_validate({
        "intent": "Find a vessel MMSI by call sign and IMO",
        "select": ["mmsi"],
        "parameters": [{"name": "callsign", "extractor": "callsign"}, {"name": "imo", "extractor": "imo"}],
        "filters": [{"field": "callsign", "operator": "eq", "parameter": "callsign"},
                    {"field": "imo", "operator": "eq", "parameter": "imo"}],
    })
    plan.check()
    assert plan.to_sql({"callsign": "OXSA2", "imo": "9548354"}).startswith(
        "SELECT mmsi FROM ais_all WHERE callsign = 'OXSA2' AND imo = '9548354'")


def test_operators_and_literal_zones_for_the_resolver():
    plan = QueryPlan.model_validate({
        "intent": "x",
        "parameters": [{"name": "speed", "extractor": "number"}],
        "filters": [{"field": "sog", "operator": "gt", "parameter": "speed"},
                    {"field": "zone", "operator": "eq", "value": "aalborg havn"}],
    })
    assert plan.operators_for("speed") == ["gt"]
    assert plan.operators_for("other") == []
    assert plan.literal_zone_names() == ["aalborg havn"]


# ---- Filling in values ----

def test_to_sql_fills_in_values_and_leaves_the_template_reusable():
    template = make_plan().reusable_template()
    assert template.parameters[0].value is None

    sql = template.to_sql({"vessel_name": "STENA GERMANICA"})

    assert sql.startswith("SELECT mmsi FROM ais_all WHERE name = 'STENA GERMANICA' GROUP BY mmsi")
    assert template.filters[0].parameter == "vessel_name", "the template itself must stay reusable"
    with pytest.raises(PlanError, match="unresolved parameter"):
        template.to_sql({})


def test_to_sql_uses_the_canonical_spelling_of_a_fixed_zone():
    plan = QueryPlan.model_validate({"intent": "x", "filters": [{"field": "zone", "operator": "eq", "value": "aalborg havn"}]})
    sql = plan.to_sql({}, canonical_zones={"aalborg havn": "AALBORG"})
    assert sql == "SELECT * FROM ais_all WHERE " + ZONE_SQL.format(name="'AALBORG'")


def test_keeps_the_requested_limit_while_filling_in_one_number():
    plan = QueryPlan.model_validate({
        "intent": "List cargo vessels faster than a requested speed",
        "parameters": [{"name": "speed", "extractor": "number"}],
        "filters": [{"field": "ship_type", "operator": "eq", "value": "Cargo"},
                    {"field": "sog", "operator": "gt", "parameter": "speed"}],
        "limit": 10,
    })
    assert plan.to_sql({"speed": 5.0}) == "SELECT * FROM ais_all WHERE ship_type = 'Cargo' AND sog > 5.0 LIMIT 10"


# ---- Building SQL ----

@pytest.mark.parametrize("plan_json, sql", [
    ('{"filters":[{"field":"ship_type","operator":"eq","value":"Cargo"}]}',
     "SELECT * FROM ais_all WHERE ship_type = 'Cargo'"),
    ('{"select":["mmsi"],"filters":[{"field":"name","operator":"eq","value":"RODSAND"}]}',
     "SELECT mmsi FROM ais_all WHERE name = 'RODSAND'"),
    ('{"filters":[{"field":"ship_type","operator":"eq","value":"Cargo"},{"field":"sog","operator":"gte","value":15},'
     '{"field":"latitude","operator":"lt","value":59.0}]}',
     "SELECT * FROM ais_all WHERE ship_type = 'Cargo' AND sog >= 15 AND latitude < 59.0"),
    ('{"filters":[{"field":"mmsi","operator":"eq","value":219012345}]}',
     "SELECT * FROM ais_all WHERE mmsi = 219012345"),
    ('{"filters":[{"field":"ship_type","operator":"eq","value":"Fishing"}],"count":true}',
     "SELECT COUNT(*) FROM ais_all WHERE ship_type = 'Fishing'"),
    ('{"all":true}', "SELECT * FROM ais_all"),
    ('{"filters":[{"field":"name","operator":"eq","value":"Captain\'s ship"}]}',
     "SELECT * FROM ais_all WHERE name = 'Captain''s ship'"),
    ('{"filters":[{"field":"name","operator":"eq","value":"O\'HARA\'; DROP TABLE x"}]}',
     "SELECT * FROM ais_all WHERE name = 'O''HARA''; DROP TABLE x'"),
    ('{"filters":[{"field":"destination","operator":"eq","value":"Port of Aarhus"}]}',
     "SELECT * FROM ais_all WHERE destination = 'Port of Aarhus'"),
])
def test_builds_simple_queries(plan_json, sql):
    assert sql_for(plan_json) == sql


# ---- Ordering skips NULL (#15) ----

def test_ordering_skips_reports_without_a_value():
    assert sql_for('{"filters":[{"field":"sog","operator":"gt","value":12}],"order_by":{"field":"sog","direction":"desc"},"limit":5}') == \
        "SELECT * FROM ais_all WHERE sog > 12 AND sog IS NOT NULL ORDER BY sog DESC LIMIT 5"
    # Ordering without filters still needs a WHERE clause for the NULL check.
    assert sql_for('{"order_by":{"field":"sog","direction":"desc"},"limit":3}') == \
        "SELECT * FROM ais_all WHERE sog IS NOT NULL ORDER BY sog DESC LIMIT 3"


# ---- Days and minutes as [start, end) ranges (#12) ----

@pytest.mark.parametrize("operator, condition", [
    ("eq", "ts_raw >= TIMESTAMP '2026-09-08 20:00:00' AND ts_raw < TIMESTAMP '2026-09-08 20:01:00'"),
    ("ne", "(ts_raw < TIMESTAMP '2026-09-08 20:00:00' OR ts_raw >= TIMESTAMP '2026-09-08 20:01:00')"),
    ("gt", "ts_raw >= TIMESTAMP '2026-09-08 20:01:00'"),
    ("gte", "ts_raw >= TIMESTAMP '2026-09-08 20:00:00'"),
    ("lt", "ts_raw < TIMESTAMP '2026-09-08 20:00:00'"),
    ("lte", "ts_raw < TIMESTAMP '2026-09-08 20:01:00'"),
])
def test_a_minute_covers_its_sixty_seconds(operator, condition):
    sql = sql_for(f'{{"filters":[{{"field":"ts_raw","operator":"{operator}","value":"2026-09-08T20:00"}}]}}')
    assert sql == f"SELECT * FROM ais_all WHERE {condition}"


@pytest.mark.parametrize("operator, value, condition", [
    ("eq", "2026-09-08", "ts_raw >= TIMESTAMP '2026-09-08 00:00:00' AND ts_raw < TIMESTAMP '2026-09-09 00:00:00'"),
    ("ne", "2026-09-08", "(ts_raw < TIMESTAMP '2026-09-08 00:00:00' OR ts_raw >= TIMESTAMP '2026-09-09 00:00:00')"),
    ("lte", "2026-09-10", "ts_raw < TIMESTAMP '2026-09-11 00:00:00'"),
    # The last minute of a day ends at midnight of the next day.
    ("eq", "2026-09-08T23:59", "ts_raw >= TIMESTAMP '2026-09-08 23:59:00' AND ts_raw < TIMESTAMP '2026-09-09 00:00:00'"),
    # Exact seconds stay exact.
    ("gte", "2026-09-08T08:00:00", "ts_raw >= TIMESTAMP '2026-09-08 08:00:00'"),
    ("lte", "2026-09-09T12:00:00.125", "ts_raw <= TIMESTAMP '2026-09-09 12:00:00.125'"),
])
def test_days_are_ranges_and_timestamps_are_exact(operator, value, condition):
    sql = sql_for(f'{{"filters":[{{"field":"ts_raw","operator":"{operator}","value":"{value}"}}]}}')
    assert sql == f"SELECT * FROM ais_all WHERE {condition}"


# ---- Zones (#16) ----

def test_zone_filters_use_the_indexed_position_expression():
    assert sql_for('{"select":["mmsi"],"filters":[{"field":"zone","operator":"eq","value":"AALBORG"}]}') == \
        "SELECT mmsi FROM ais_all WHERE " + ZONE_SQL.format(name="'AALBORG'")
    assert sql_for('{"filters":[{"field":"zone","operator":"ne","value":"Captain\'s Bay"}]}') == \
        "SELECT * FROM ais_all WHERE NOT " + ZONE_SQL.format(name="'Captain''s Bay'")


# ---- Single-vessel lookups (#13, #14) ----

def test_a_vessel_identity_lookup_returns_its_most_common_value():
    assert sql_for('{"intent":"Find a vessel MMSI by vessel name","select":["mmsi"],'
                   '"filters":[{"field":"name","operator":"eq","value":"WISMAR"}]}') == (
        "SELECT mmsi FROM ais_all WHERE name = 'WISMAR' GROUP BY mmsi "
        "ORDER BY CASE WHEN mmsi IS NULL THEN 1 ELSE 0 END, COUNT(*) DESC, mmsi LIMIT 1"
    )
    assert sql_for('{"intent":"Find a vessel\'s name by MMSI","select":["name"],'
                   '"filters":[{"field":"mmsi","operator":"eq","value":219012345}]}') == (
        "SELECT name FROM ais_all WHERE mmsi = 219012345 GROUP BY name "
        f"ORDER BY CASE WHEN {UNKNOWN_NAME} THEN 1 ELSE 0 END, COUNT(*) DESC, name LIMIT 1"
    )


def test_a_vessel_value_ranks_placeholders_last():
    assert sql_for('{"select":["callsign","length"],"limit":1,"filters":[{"field":"imo","operator":"eq","value":"9548354"}]}') == (
        "SELECT callsign, length FROM ais_all WHERE imo = '9548354' GROUP BY callsign, length ORDER BY CASE WHEN "
        "callsign IS NULL OR BTRIM(callsign) = '' OR LOWER(callsign) IN ('unknown', 'undefined', 'unknown value') "
        "OR length IS NULL THEN 1 ELSE 0 END, COUNT(*) DESC, callsign, length LIMIT 1"
    )


@pytest.mark.parametrize("plan_json", [
    # Without a limit of one, every report is wanted.
    '{"select":["sog"],"filters":[{"field":"name","operator":"eq","value":"VENUS"}]}',
    # The plan's own ordering decides which report comes first.
    '{"select":["sog"],"limit":1,"order_by":{"field":"sog","direction":"desc"},"filters":[{"field":"name","operator":"eq","value":"VENUS"}]}',
    # Not one vessel, so there is no single vessel value.
    '{"select":["name"],"limit":1,"filters":[{"field":"ship_type","operator":"eq","value":"Cargo"}]}',
    # Plural intent: no implicit limit.
    '{"intent":"List MMSIs for vessels by vessel name","select":["mmsi"],"filters":[{"field":"name","operator":"eq","value":"WISMAR"}]}',
])
def test_lists_and_explicit_orderings_are_not_reduced_to_one_value(plan_json):
    sql = sql_for(plan_json)
    assert "GROUP BY" not in sql and "DISTINCT" not in sql


@pytest.mark.parametrize("vessel_filter", [
    '{"field":"name","operator":"eq","value":"WILSON DUNDEE"}',
    '{"field":"mmsi","operator":"eq","value":219573000}',
    '{"field":"callsign","operator":"eq","value":"OXSA2"}',
])
def test_a_vessel_at_a_minute_returns_only_its_newest_report(vessel_filter):
    sql = sql_for(f'{{"select":["sog"],"filters":[{vessel_filter},{{"field":"ts_raw","operator":"eq","value":"2026-09-08T20:00"}}]}}')
    assert sql.endswith(" ORDER BY ts_raw DESC LIMIT 1")


def test_a_name_lookup_at_an_exact_moment_is_ordered_not_grouped():
    assert sql_for('{"intent":"Find the name of a vessel by MMSI at a time","select":["name"],"filters":['
                   '{"field":"mmsi","operator":"eq","value":219573000},'
                   '{"field":"ts_raw","operator":"eq","value":"2026-09-08T20:00:58"}]}') == (
        "SELECT name FROM ais_all WHERE mmsi = 219573000 AND ts_raw = TIMESTAMP '2026-09-08 20:00:58' "
        "ORDER BY ts_raw DESC LIMIT 1"
    )


@pytest.mark.parametrize("plan_json", [
    # A whole day of one vessel is many reports, not one moment.
    '{"select":["sog"],"filters":[{"field":"name","operator":"eq","value":"VENUS"},{"field":"ts_raw","operator":"eq","value":"2026-09-08"}]}',
    # Counting the reports in a minute must count all of them.
    '{"count":true,"filters":[{"field":"name","operator":"eq","value":"VENUS"},{"field":"ts_raw","operator":"eq","value":"2026-09-08T20:00"}]}',
    # Without a vessel, every vessel's report in that minute is wanted.
    '{"select":["mmsi"],"filters":[{"field":"ts_raw","operator":"eq","value":"2026-09-08T20:00"}]}',
])
def test_whole_days_counts_and_many_vessels_keep_all_their_rows(plan_json):
    sql = sql_for(plan_json)
    assert "ORDER BY" not in sql and "LIMIT" not in sql


def test_an_explicit_ordering_wins_over_the_newest_report():
    sql = sql_for('{"select":["sog"],"order_by":{"field":"sog","direction":"asc"},"limit":3,"filters":['
                  '{"field":"name","operator":"eq","value":"VENUS"},{"field":"ts_raw","operator":"eq","value":"2026-09-08T20:00"}]}')
    assert sql.endswith(" ORDER BY sog ASC LIMIT 3")


# ---- Rejected plans ----

@pytest.mark.parametrize("bad_plan, message", [
    ({}, "explicit all=true"),                                                  # would return the whole table
    ({"all": True, "filters": [{"field": "mmsi", "operator": "eq", "value": 219026257}]}, "all=true"),
    ({"count": True, "limit": 5}, "count queries cannot include"),
    ({"select": ["zone"], "all": True}, "zone is a spatial filter"),
    ({"select": ["name", "name"], "all": True}, "more than once"),
    ({"all": True, "limit": 0}, "limit must be between"),
    ({"filters": [{"field": "mmsi", "operator": "eq", "value": "219026257"}]}, "integer value"),
    ({"filters": [{"field": "sog", "operator": "gt", "value": "5; DROP TABLE x"}]}, "numeric value"),
    ({"filters": [{"field": "ship_type", "operator": "eq", "value": 5}]}, "text value"),
    ({"filters": [{"field": "name", "operator": "gt", "value": "A"}]}, "only supports 'eq' and 'ne'"),
    ({"filters": [{"field": "zone", "operator": "gt", "value": "AALBORG"}]}, "zone only supports 'eq' and 'ne'"),
    ({"filters": [{"field": "ts_raw", "operator": "eq", "value": "yesterday"}]}, "must be a date"),
    ({"filters": [{"field": "ts_raw", "operator": "eq", "value": "08/09/2026"}]}, "must be a date"),
    ({"filters": [{"field": "name", "operator": "eq", "parameter": "unresolved"}]}, "unresolved query parameter"),
])
def test_a_plan_that_makes_no_sense_as_a_query_is_rejected(bad_plan, message):
    with pytest.raises(PlanError, match=message):
        build_sql(QueryPlan.model_validate(bad_plan))


# ---- Describing a template to Jev ----

def test_describe_for_jev():
    plan = QueryPlan.model_validate({
        "intent": "List vessels of a type faster than a speed",
        "select": ["name", "length"],
        "parameters": [{"name": "speed", "extractor": "number"}],
        "filters": [{"field": "ship_type", "operator": "eq", "value": "Cargo"},
                    {"field": "sog", "operator": "gt", "parameter": "speed"}],
        "order_by": {"field": "sog", "direction": "desc"},
        "limit": 5,
    })
    assert plan.describe_for_jev("select_only") == "Select name (vessel name), length (vessel length)"
    assert plan.describe_for_jev("full") == (
        "Select name (vessel name), length (vessel length); "
        "filters: [ship_type = (literal \"Cargo\"), sog > (Number parameter)]; "
        "count: false; all: false; order: sog DESC; limit: 5"
    )
    assert make_plan(select=[]).describe_for_jev("select_only") == "Select * (whole reports)"
    assert "name = (VesselNameFromDb parameter)" in make_plan().describe_for_jev("full")
