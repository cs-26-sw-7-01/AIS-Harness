"""Aggregate semantics, safe filters, and reusing new operations with new values."""

import pytest
from pydantic import ValidationError

import src.caching.parameters as parameters
import src.core.db as db
from src.caching.resolve import resolve_parameters
from src.sql_generation.build_sql import build_sql
from src.sql_generation.plan import QueryPlan
from src.sql_generation.template import TemplateError


def plan(**changes):
    return QueryPlan.model_validate({"intent": "Test requested data", "source": "vessels", **changes})


def test_scalar_average_does_not_infer_latest_report_or_modal_value():
    p = plan(source="ais_all", aggregates=[{"function": "avg", "field": "sog"}], filters=[
        {"field": "mmsi", "operator": "eq", "value": 219705000},
        {"field": "ts_raw", "operator": "eq", "value": "2026-09-10T12:01"},
    ])
    p.check()
    assert build_sql(p) == (
        "SELECT AVG(sog) AS avg_sog FROM ais_all WHERE mmsi = 219705000 "
        "AND ts_raw >= TIMESTAMP '2026-09-10 12:01:00' AND ts_raw < TIMESTAMP '2026-09-10 12:02:00'"
    )
    assert "AVG(sog) AS avg_sog" in p.describe_for_jev()


def test_static_average_keeps_unknowns_as_null_instead_of_zero():
    p = plan(aggregates=[{"function": "avg", "field": "width"}],
             filters=[{"field": "ship_type", "operator": "eq", "value": "Tug"}])
    p.check()
    assert build_sql(p) == "SELECT AVG(width) AS avg_width FROM vessels WHERE ship_type = 'Tug'"


@pytest.mark.parametrize("direction", ["asc", "desc"])
def test_extrema_keep_ordered_single_value_path(direction):
    p = plan(source="ais_all", select=["sog"], filters=[
        {"field": "mmsi", "operator": "eq", "value": 219705000},
        {"field": "ts_raw", "operator": "eq", "value": "2026-09-10"},
    ], order_by={"field": "sog", "direction": direction}, limit=1)
    p.check()
    assert build_sql(p).endswith(f"AND sog IS NOT NULL ORDER BY sog {direction.upper()} LIMIT 1")
    assert "GROUP BY" not in build_sql(p)


@pytest.mark.parametrize("source,field", [("vessels", "ship_type"), ("ais_all", "nav_status")])
def test_group_counts_retain_unknown_group_when_sorting(source, field):
    p = plan(source=source, select=[field], count=True, group_by=[field],
             order_by={"field": field, "direction": "asc"})
    p.check()
    assert build_sql(p) == (
        f"SELECT {field}, COUNT(*) AS count FROM {source} GROUP BY {field} ORDER BY {field} ASC"
    )
    description = p.reusable_template().describe_for_jev()
    assert "COUNT(*) AS count" in description and f"group_by: {field}" in description


def test_distinct_vessel_count_does_not_count_reports_or_infer_limit():
    p = plan(source="ais_all", aggregates=[{"function": "count_distinct", "field": "mmsi"}],
             filters=[{"field": "ts_raw", "operator": "eq", "value": "2026-09-10T12:01"}])
    p.check()
    assert build_sql(p).startswith("SELECT COUNT(DISTINCT mmsi) AS count FROM ais_all WHERE ")
    assert "LIMIT" not in build_sql(p)
    assert "COUNT_DISTINCT(mmsi) AS count" in p.describe_for_jev()


def test_grouped_average_can_be_limited_without_dropping_null_groups():
    p = plan(select=["ship_type"], group_by=["ship_type"],
             aggregates=[{"function": "avg", "field": "length"}],
             order_by={"field": "ship_type", "direction": "asc"}, limit=4)
    p.check()
    assert build_sql(p) == (
        "SELECT ship_type, AVG(length) AS avg_length FROM vessels "
        "GROUP BY ship_type ORDER BY ship_type ASC LIMIT 4"
    )


@pytest.mark.parametrize("changes", [
    {"aggregates": [{"function": "avg", "field": "name"}]},
    {"aggregates": [{"function": "avg", "field": "sog"}]},  # report-only field in view
    {"aggregates": [{"function": "count_distinct", "field": "zone"}]},
    {"count": True, "aggregates": [{"function": "avg", "field": "width"}]},
    {"group_by": ["ship_type"], "select": ["ship_type"]},
    {"group_by": ["ship_type"], "select": ["name"], "count": True},
    {"group_by": ["ship_type", "ship_type"], "select": ["ship_type"], "count": True},
    {"aggregates": [{"function": "avg", "field": "width"}], "limit": 1},
    {"aggregates": [{"function": "avg", "field": "width"}], "select": ["name"]},
    {"aggregates": [{"function": "avg", "field": "width"}], "report_history": True},
    {"aggregates": [{"function": "avg", "field": "width"}], "order_by": {"field": "width", "direction": "desc"}},
    {"aggregates": [{"function": "count_distinct", "field": "name"}, {"function": "count_distinct", "field": "mmsi"}]},
])
def test_inconsistent_aggregate_plans_are_rejected(changes):
    with pytest.raises(TemplateError):
        plan(**changes).check()


def test_model_cannot_supply_arbitrary_aggregate_sql_or_alias():
    with pytest.raises(ValidationError):
        plan(aggregates=[{"function": "avg", "field": "width", "alias": "anything"}])
    with pytest.raises(ValidationError):
        plan(aggregates=[{"function": "SUM(width); DROP TABLE vessels", "field": "width"}])


@pytest.mark.parametrize("field,value", [("name", []), ("name", [None]), ("mmsi", [True]),
                                         ("width", ["20"]), ("zone", ["Kattegat"]), ("ts_raw", ["2026-09-10"])])
def test_invalid_in_values_are_rejected(field, value):
    with pytest.raises(TemplateError):
        plan(source="ais_all", filters=[{"field": field, "operator": "in", "value": value}]).check()


def test_in_values_are_quoted_as_data():
    p = plan(select=["name"], filters=[{"field": "name", "operator": "in", "value": ["O'HARA", "A = B"]}])
    p.check()
    assert build_sql(p) == "SELECT name FROM vessels WHERE name IN ('O''HARA', 'A = B')"


@pytest.fixture
def catalogs(monkeypatch):
    monkeypatch.setattr(db, "load_vessel_names", lambda: ["NERTHUS", "DEUTSCHLAND", "AAROE", "LOLLAND"])
    monkeypatch.setattr(db, "load_ship_types", lambda: ["Cargo", "Passenger", "Pilot", "Tug"])


def list_plan(extractor="vessel_names_from_db", values=None):
    field = "name" if extractor == "vessel_names_from_db" else "ship_type"
    return plan(select=["name", "length"], parameters=[{"name": "alternatives", "extractor": extractor, "value": values}],
                filters=[{"field": field, "operator": "in", "parameter": "alternatives"}])


def test_list_template_reuses_new_vessels_and_different_list_length(catalogs):
    original = list_plan(values=["NERTHUS", "DEUTSCHLAND"])
    assert "name IN ('DEUTSCHLAND', 'NERTHUS')" in resolve_parameters(
        "Compare NERTHUS and DEUTSCHLAND lengths", original, cached=False)
    stored = QueryPlan.model_validate_json(original.reusable_template().model_dump_json())
    assert stored.parameters[0].value is None
    assert "name IN ('AAROE', 'LOLLAND', 'NERTHUS')" in resolve_parameters(
        "Compare AAROE, LOLLAND and NERTHUS lengths", stored, cached=True)
    assert "list of every requested value" in stored.describe_for_jev()


def test_ship_type_alternatives_reuse_new_types(catalogs):
    original = list_plan("ship_types_from_db", ["Pilot", "Tug"])
    assert "ship_type IN ('Pilot', 'Tug')" in resolve_parameters("Pilot or Tug", original, cached=False)
    assert "ship_type IN ('Cargo', 'Passenger')" in resolve_parameters(
        "Cargo or Passenger", original.reusable_template(), cached=True)


@pytest.mark.parametrize("values", [["NERTHUS"], ["NERTHUS", "NERTHUS"], ["NERTHUS", "invented"], "NERTHUS", []])
def test_generated_list_cannot_drop_or_invent_requested_names(catalogs, values):
    with pytest.raises(TemplateError):
        resolve_parameters("Compare NERTHUS and DEUTSCHLAND", list_plan(values=values), cached=False)


def test_cached_list_without_known_values_regenerates(catalogs):
    with pytest.raises(TemplateError):
        resolve_parameters("Compare unknown ships", list_plan(), cached=True)


@pytest.mark.parametrize("extractor,operator", [("vessel_names_from_db", "eq"), ("vessel_name_from_db", "in"), ("name_fragment", "eq")])
def test_list_and_fragment_slots_cannot_use_scalar_equality(extractor, operator):
    p = plan(parameters=[{"name": "x", "extractor": extractor}],
             filters=[{"field": "name", "operator": operator, "parameter": "x"}])
    with pytest.raises(TemplateError):
        p.check()


def test_contains_template_uses_new_fragment_and_escapes_wildcards():
    p = plan(select=["name"], parameters=[{"name": "fragment", "extractor": "name_fragment", "value": "PILOT"}],
             filters=[{"field": "name", "operator": "contains", "parameter": "fragment"}])
    assert "ILIKE '%PILOT%' ESCAPE '!'" in resolve_parameters("Names containing PILOT", p, cached=False)
    assert "ILIKE '%100!%!_!!%' ESCAPE '!'" in resolve_parameters(
        'Names containing "100%_!", ignoring case', p.reusable_template(), cached=True)
    with pytest.raises(TemplateError, match="not present"):
        resolve_parameters("Names containing TUG", p, cached=False)


@pytest.mark.parametrize("question,expected", [
    ("Names contain pilot, ignoring case, ordered by MMSI", "pilot"),
    ('Names containing "SEA STAR", ordered by MMSI', "SEA STAR"),
    ("Names containing 'O\u0027HARA'", "O'HARA"),
    ("Names that contain SEA STAR ignoring case", "SEA STAR"),
])
def test_fragment_extraction(question, expected):
    assert parameters.extract_name_fragment(question) == expected


def test_unclosed_fragment_is_not_silently_truncated():
    with pytest.raises(parameters.ExtractionError):
        parameters.extract_name_fragment('Names containing "SEA STAR')
