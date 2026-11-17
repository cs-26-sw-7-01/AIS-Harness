"""Turns a resolved query plan into SQL.

The SQL is built here from a fixed set of fields and operators, never written by the LLM,
so a plan cannot smuggle in arbitrary SQL. Text values are quoted and numbers are checked.
"""

from datetime import date, datetime
from typing import Any

from plan import NUMERIC_FIELDS, OPERATORS, Filter, PlanError, QueryPlan
from resolve import is_number

MAX_LIMIT = 10_000


def build_sql(plan: QueryPlan) -> str:
    check_plan_shape(plan)
    limit = plan.effective_limit()

    if plan.count:
        sql = "SELECT COUNT(*) FROM ais_all"
    elif not plan.select:
        sql = "SELECT * FROM ais_all"
    elif plan.is_single_vessel_identity_lookup():
        sql = f"SELECT DISTINCT {', '.join(plan.select)} FROM ais_all"
    else:
        sql = f"SELECT {', '.join(plan.select)} FROM ais_all"

    if plan.filters:
        sql += " WHERE " + " AND ".join(build_condition(filter) for filter in plan.filters)
    if plan.order_by:
        sql += f" ORDER BY {plan.order_by.field} {plan.order_by.direction.upper()}"
    if limit is not None:
        sql += f" LIMIT {limit}"
    return sql


def check_plan_shape(plan: QueryPlan) -> None:
    """Rejects plans that make no sense as a query, before any SQL is written."""
    limit = plan.effective_limit()
    if plan.all and plan.filters:
        raise PlanError("all=true cannot be combined with filters")
    # Without this, a plan the LLM left empty would return the whole table.
    if not (plan.all or plan.filters or plan.order_by or limit or plan.count):
        raise PlanError("query plan needs a filter or an explicit all=true request")
    if plan.count and (plan.order_by or limit or plan.select):
        raise PlanError("count queries cannot include selected columns, order_by or limit")
    if "zone" in plan.select or (plan.order_by and plan.order_by.field == "zone"):
        raise PlanError("zone is a spatial filter and cannot be selected or used for ordering")
    if len(set(plan.select)) != len(plan.select):
        raise PlanError("a selected column appears more than once")
    if plan.limit is not None and not 1 <= plan.limit <= MAX_LIMIT:
        raise PlanError(f"limit must be between 1 and {MAX_LIMIT}")


def build_condition(filter: Filter) -> str:
    field, value = filter.field, filter.value
    operator = OPERATORS[filter.operator]
    if filter.parameter is not None:
        raise PlanError(f"unresolved query parameter '{filter.parameter}' for {field}")
    if value is None:
        raise PlanError(f"{field} filter is missing a value")

    if field == "zone":
        return zone_condition(filter.operator, value)
    if field == "ts_raw":
        return timestamp_condition(operator, value)
    if field == "mmsi":
        if not is_number(value) or value != int(value):
            raise PlanError("mmsi filters need an integer value")
        return f"mmsi {operator} {int(value)}"
    if field in NUMERIC_FIELDS:
        if not is_number(value):
            raise PlanError(f"{field} filters need a numeric value")
        return f"{field} {operator} {value}"

    # What is left are the text fields.
    if filter.operator not in ("eq", "ne"):
        raise PlanError(f"{field} only supports 'eq' and 'ne'")
    if not isinstance(value, str):
        raise PlanError(f"{field} filters need a text value")
    return f"{field} {operator} {quote(value)}"


def zone_condition(operator: str, zone_name: Any) -> str:
    """A zone is a point, so "in the zone" means a position within 10 km of that point."""
    if operator not in ("eq", "ne"):
        raise PlanError("zone only supports 'eq' and 'ne'")
    if not isinstance(zone_name, str) or not zone_name.strip():
        raise PlanError("zone filters need a non-empty text value")

    exists = (
        f"EXISTS (SELECT 1 FROM zone z WHERE z.name = {quote(zone_name.strip())} AND "
        "ST_DWithin(ais_all.geom::geography, "
        "ST_SetSRID(ST_MakePoint(z.longitude, z.latitude), 4326)::geography, 10000))"
    )
    return exists if operator == "eq" else f"NOT {exists}"


def timestamp_condition(operator: str, value: Any) -> str:
    """A date (YYYY-MM-DD) compares whole days, a timestamp compares the exact moment."""
    try:
        if len(value) == 10:
            return f"ts_raw::date {operator} DATE '{date.fromisoformat(value).isoformat()}'"
        moment = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        raise PlanError("ts_raw must be a date (YYYY-MM-DD) or timestamp (YYYY-MM-DDTHH:MM:SS)")
    return f"ts_raw {operator} TIMESTAMP '{moment.replace(tzinfo=None).isoformat(sep=' ')}'"


def quote(text: str) -> str:
    """A SQL text literal. Doubling single quotes keeps the value from ending the literal."""
    return "'" + text.replace("'", "''") + "'"
