"""From the LLM's JSON reply to SQL: parsing the plan, checking it, filling in values, building SQL.

Filling in values from a question (resolve.py) is tested in test_resolve.py. Here the values
are passed to `to_sql` directly.
"""

import json

import pytest
from pydantic import ValidationError

import src.sql_generation.plan as plan_module
from src.sql_generation.build_sql import build_sql
from src.sql_generation.plan import QueryPlan, generate_plan
from src.sql_generation.template import TemplateError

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

@pytest.mark.parametrize("suffix", ["\nThis plan returns the requested speed.", "\n```\nExplanation."])
def test_plan_recovers_complete_json_with_trailing_prose(monkeypatch, suffix):
    reply = json.dumps({"corrected_question": "q", "query_plan": {"intent": "i", "all": True}})
    monkeypatch.setattr(plan_module, "prompt_llm", lambda *a, **k: reply + suffix)
    plan, _ = generate_plan("q")
    assert build_sql(plan) == "SELECT * FROM ais_all"


def test_malformed_json_retries_once_and_still_validates_schema(monkeypatch):
    replies = iter(['{"truncated":', json.dumps({"corrected_question": "q", "query_plan": {"invented": True}})])
    monkeypatch.setattr(plan_module, "prompt_llm", lambda *a, **k: next(replies))
    with pytest.raises(ValidationError):
        generate_plan("q")


def test_malformed_json_retry_is_bounded(monkeypatch):
    calls = []
    def malformed(*a, **k):
        calls.append(k)
        return '{"truncated":'
    monkeypatch.setattr(plan_module, "prompt_llm", malformed)
    with pytest.raises(json.JSONDecodeError):
        generate_plan("q")
    assert len(calls) == 2


def test_multiple_json_payloads_are_rejected(monkeypatch):
    reply = json.dumps({"corrected_question": "q", "query_plan": {"intent": "i", "all": True}})
    monkeypatch.setattr(plan_module, "prompt_llm", lambda *a, **k: reply + '\n{}')
    with pytest.raises(ValueError, match="single JSON object"):
        generate_plan("q")


@pytest.mark.parametrize("operator,sql_operator", [("is_null", "IS NULL"), ("is_not_null", "IS NOT NULL")])
def test_null_predicates_round_trip_as_templates(operator, sql_operator):
    plan = make_plan(source="vessels", parameters=[], select=[], count=True,
                     filters=[{"field": "imo", "operator": operator}])
    plan.check()
    stored = QueryPlan.model_validate_json(plan.reusable_template().model_dump_json())
    assert stored.to_sql({}) == f"SELECT COUNT(*) FROM vessels WHERE imo {sql_operator}"
    assert f"imo {sql_operator}" in stored.describe_for_jev()


@pytest.mark.parametrize("condition", [
    {"field": "zone", "operator": "is_null"},
    {"field": "imo", "operator": "is_null", "value": "Unknown"},
    {"field": "imo", "operator": "is_not_null", "parameter": "vessel_name"},
])
def test_invalid_null_predicates_are_rejected(condition):
    plan = make_plan(parameters=[], filters=[condition])
    with pytest.raises(TemplateError):
        plan.check()


def test_history_preserves_minute_reports_without_changing_scalar_lookup():
    plan = make_plan(parameters=[], select=["ts_raw", "sog"], filters=[
        {"field": "mmsi", "operator": "eq", "value": 219022903},
        {"field": "ts_raw", "operator": "eq", "value": "2026-09-10T12:01"},
    ])
    assert build_sql(plan).endswith("ORDER BY ts_raw DESC LIMIT 1")
    history = plan.model_copy(update={"report_history": True})
    history.check()
    sql = history.to_sql({})
    assert "LIMIT" not in sql and "GROUP BY" not in sql and "DISTINCT" not in sql
    assert "ORDER BY" not in sql
    assert "report_history: true" in history.describe_for_jev()
    assert "report_history: true" in history.reusable_template().describe_for_jev()
    history.order_by = plan_module.OrderBy(field="ts_raw", direction="asc")
    assert history.to_sql({}).endswith("ORDER BY ts_raw ASC")


@pytest.mark.parametrize("changes", [{"source": "vessels"}, {"count": True, "select": []}])
def test_history_rejects_non_report_queries(changes):
    plan = make_plan(report_history=True, **changes)
    with pytest.raises(TemplateError, match="report_history"):
        plan.check()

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
        "\n\n IMPORTANT: The previous validation attempt failed with these errors. "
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
    with pytest.raises(TemplateError, match=message):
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
    with pytest.raises(TemplateError, match="unresolved parameter"):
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


# ---- Static vessel information versus report-level data ----

def test_static_dimensions_use_the_view_without_report_aggregation():
    plan = make_plan(
        source="vessels", select=["length", "width"], limit=1,
        parameters=[{"name": "mmsi", "extractor": "mmsi"}],
        filters=[{"field": "mmsi", "operator": "eq", "parameter": "mmsi"}],
    )
    plan.check()
    assert plan.to_sql({"mmsi": 219012345}) == (
        "SELECT length, width FROM vessels WHERE mmsi = 219012345 LIMIT 1"
    )
    stored = QueryPlan.model_validate_json(plan.reusable_template().model_dump_json())
    assert stored.source == "vessels"
    assert stored.to_sql({"mmsi": 219573000}) == (
        "SELECT length, width FROM vessels WHERE mmsi = 219573000 LIMIT 1"
    )


def test_static_lists_counts_and_ordering_use_one_row_per_vessel():
    assert sql_for('{"source":"vessels","select":["mmsi","length"],'
                   '"filters":[{"field":"length","operator":"gt","value":200}],'
                   '"order_by":{"field":"length","direction":"desc"},"limit":10}') == (
        "SELECT mmsi, length FROM vessels WHERE length > 200 AND length IS NOT NULL ORDER BY length DESC LIMIT 10"
    )
    assert sql_for('{"source":"vessels","count":true,'
                   '"filters":[{"field":"ship_type","operator":"eq","value":"Cargo"}]}') == (
        "SELECT COUNT(*) FROM vessels WHERE ship_type = 'Cargo'"
    )
    assert sql_for('{"source":"vessels","all":true}') == "SELECT * FROM vessels"


@pytest.mark.parametrize("field, value", [("name", "CHRISTINE"), ("callsign", "OZCU"), ("imo", "9017769")])
def test_static_identifier_lookups_keep_every_matching_vessel(field, value):
    plan = QueryPlan.model_validate({
        "source": "vessels", "intent": "Find a vessel MMSI by vessel name", "select": ["mmsi"],
        "filters": [{"field": field, "operator": "eq", "value": value}],
    })
    sql = build_sql(plan)
    assert plan.effective_limit() is None
    assert sql == f"SELECT mmsi FROM vessels WHERE {field} = '{value}'"
    assert "limit: none;" in plan.describe_for_jev()


def test_static_name_queries_keep_requested_ordering_and_explicit_limits():
    plan = QueryPlan.model_validate({
        "source": "vessels", "select": ["size_a"],
        "filters": [{"field": "name", "operator": "eq", "value": "CHRISTINE"}],
        "order_by": {"field": "name", "direction": "asc"},
    })
    assert build_sql(plan) == (
        "SELECT size_a FROM vessels WHERE name = 'CHRISTINE' AND name IS NOT NULL ORDER BY name ASC"
    )
    limited = plan.model_copy(update={"limit": 1})
    assert build_sql(limited).endswith("ORDER BY name ASC LIMIT 1")


def test_generated_static_examples_do_not_teach_inferred_limits():
    for line in plan_module.PLAN_INSTRUCTION.splitlines():
        if line.startswith("Answer: "):
            plan = json.loads(line.removeprefix("Answer: "))["query_plan"]
            if plan.get("source") == "vessels":
                assert plan["limit"] is None


def test_static_name_lookup_preserves_a_requested_ship_type_qualifier():
    plan = QueryPlan.model_validate({
        "source": "vessels", "intent": "Find call signs for passenger vessels of a requested name",
        "select": ["callsign"], "parameters": [{"name": "vessel_name", "extractor": "vessel_name_from_db"}],
        "filters": [{"field": "name", "operator": "eq", "parameter": "vessel_name"},
                    {"field": "ship_type", "operator": "eq", "value": "Passenger"}],
    })
    plan.check()
    assert plan.to_sql({"vessel_name": "LANGELAND"}) == (
        "SELECT callsign FROM vessels WHERE name = 'LANGELAND' AND ship_type = 'Passenger'"
    )
    assert 'ship_type = (literal "Passenger")' in plan.describe_for_jev()


@pytest.mark.parametrize("field", [
    "ts_raw", "latitude", "longitude", "zone", "nav_status", "rot", "sog", "cog",
    "heading", "draught", "destination", "eta",
])
@pytest.mark.parametrize("use", ["select", "filter", "order"])
def test_the_view_rejects_report_fields_everywhere_before_sql_execution(field, use):
    plan = make_plan(source="vessels")
    if use == "select":
        plan.select = [field]
    elif use == "filter":
        # Parameterized filters must be checked before their values are extracted too.
        plan.filters[0].field = field
    else:
        plan = plan.model_copy(update={"order_by": plan_module.OrderBy(field=field, direction="desc")})
    with pytest.raises(TemplateError, match="vessels only supports static fields"):
        build_sql(plan)


def test_a_parameterized_time_filter_cannot_be_used_with_the_view():
    plan = make_plan(
        source="vessels", parameters=[{"name": "date", "extractor": "explicit_date"}],
        filters=[{"field": "ts_raw", "operator": "eq", "parameter": "date"}],
    )
    with pytest.raises(TemplateError, match="use ais_all for: ts_raw"):
        plan.check()


def test_old_templates_and_explicit_report_queries_keep_their_source():
    assert make_plan().source == "ais_all"
    assert sql_for('{"source":"ais_all","count":true,'
                   '"filters":[{"field":"ship_type","operator":"eq","value":"Cargo"}]}') == (
        "SELECT COUNT(*) FROM ais_all WHERE ship_type = 'Cargo'"
    )
    historical = sql_for('{"source":"ais_all","select":["length"],"filters":['
                         '{"field":"mmsi","operator":"eq","value":219012345},'
                         '{"field":"ts_raw","operator":"eq","value":"2026-09-08T20:00"}]}')
    assert "FROM ais_all" in historical
    assert historical.endswith("ORDER BY ts_raw DESC LIMIT 1")


def test_unknown_sources_are_rejected():
    with pytest.raises(ValidationError):
        QueryPlan.model_validate({"source": "vessels; DROP TABLE ais_all", "all": True})


def test_generate_plan_accepts_a_static_source_and_explains_it_to_jev(monkeypatch):
    reply = {"corrected_question": "Show cargo ships.", "query_plan": {
        "source": "vessels", "intent": "List cargo vessels",
        "filters": [{"field": "ship_type", "operator": "eq", "value": "Cargo"}],
    }}
    monkeypatch.setattr(plan_module, "prompt_llm", lambda *_args, **_kwargs: json.dumps(reply))
    plan, _ = generate_plan("show cargo ships")
    plan.check()
    assert build_sql(plan) == "SELECT * FROM vessels WHERE ship_type = 'Cargo'"
    assert "* (static vessel records)" in plan.describe_for_jev()
    assert "source: vessels (one row per vessel; representative static values)" in plan.describe_for_jev()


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
    with pytest.raises(TemplateError, match=message):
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
    assert plan.describe_for_jev() == (
        "Select name (vessel name), length (vessel length); "
        "filters: [ship_type = (literal \"Cargo\"), sog > (Number parameter)]; "
        "count: false; all: false; order: sog DESC; limit: 5; source: ais_all (AIS reports)"
    )
    assert make_plan(select=[]).describe_for_jev().startswith("Select * (whole reports);")
    assert "name = (VesselNameFromDb parameter)" in make_plan().describe_for_jev()
