"""Turns a resolved query plan into SQL.

The SQL is built here from a fixed set of fields and operators, never written by the LLM,
so a plan cannot smuggle in arbitrary SQL. Text values are quoted and numbers are checked.
"""

from datetime import datetime, timedelta
from typing import Any

from src.sql_generation.plan import NUMERIC_FIELDS, OPERATORS, STATIC_FIELDS, TEXT_FIELDS, Filter, PlanError, QueryPlan, parse_ts_raw

MAX_LIMIT = 10_000

# The report's position, written exactly like the expression of each daily table's GiST index
# so the database can use that index. Columns are qualified, because inside a zone subquery
# bare latitude and longitude would refer to the zone.
REPORT_POSITION = (
    "(CASE WHEN ais_all.latitude BETWEEN -90 AND 90 "
    "AND ais_all.longitude BETWEEN -180 AND 180 "
    "THEN ST_SetSRID(ST_MakePoint(ais_all.longitude, ais_all.latitude), 4326)::geography END)"
)


def build_sql(plan: QueryPlan) -> str:
    check_structure(plan)
    conditions = [build_condition(filter) for filter in plan.filters]
    # PostgreSQL sorts NULL first in descending order, so "the fastest vessel" would be a
    # report without a speed. Skipping those rows also lets the column's index serve the sort.
    if plan.order_by and not (plan.group_by or plan.aggregates):
        conditions.append(f"{plan.order_by.field} IS NOT NULL")

    columns = ", ".join(plan.select)
    if plan.aggregates or plan.group_by:
        selections = list(plan.select)
        for aggregate in plan.aggregates:
            expression = f"AVG({aggregate.field})" if aggregate.function == "avg" else f"COUNT(DISTINCT {aggregate.field})"
            selections.append(f"{expression} AS {aggregate.output_name}")
        if plan.count:
            selections.append("COUNT(*) AS count")
        sql = f"SELECT {', '.join(selections)} FROM {plan.source}"
    elif plan.count:
        sql = f"SELECT COUNT(*) FROM {plan.source}"
    elif not plan.select:
        sql = f"SELECT * FROM {plan.source}"
    else:
        sql = f"SELECT {columns} FROM {plan.source}"
    if conditions:
        sql += " WHERE " + " AND ".join(conditions)

    if plan.source == "ais_all" and plan.is_vessel_value_lookup():
        placeholders = " OR ".join(placeholder_condition(field) for field in plan.select)
        return sql + (
            f" GROUP BY {columns} ORDER BY CASE WHEN {placeholders} THEN 1 ELSE 0 END, "
            f"COUNT(*) DESC, {columns} LIMIT 1"
        )

    if plan.group_by:
        sql += " GROUP BY " + ", ".join(plan.group_by)

    order_by = plan.effective_order_by()
    if order_by:
        sql += f" ORDER BY {order_by.field} {order_by.direction.upper()}"
    limit = plan.effective_limit()
    if limit is not None:
        sql += f" LIMIT {limit}"
    return sql


def placeholder_condition(field: str) -> str:
    """How a report says it does not know a value: NULL, or for text an empty string,
    "Unknown", "Undefined" or "Unknown value", in any case."""
    if field in TEXT_FIELDS:
        return (
            f"{field} IS NULL OR BTRIM({field}) = '' OR "
            f"LOWER({field}) IN ('unknown', 'undefined', 'unknown value')"
        )
    return f"{field} IS NULL"


def check_template(plan: QueryPlan) -> None:
    """Checks a template before extraction, without needing its parameter values."""
    check_structure(plan)
    for filter in plan.filters:
        check_operator(filter)
        if filter.parameter is None:
            build_condition(filter)


def check_structure(plan: QueryPlan) -> None:
    """Rejects plans that make no sense as a query, before any SQL is written."""
    aggregate_query = bool(plan.aggregates or plan.group_by)
    if plan.count and plan.aggregates:
        raise PlanError("count=true cannot be combined with aggregate expressions")
    if len(set(plan.group_by)) != len(plan.group_by):
        raise PlanError("group_by fields cannot repeat")
    if plan.group_by and not (plan.count or plan.aggregates):
        raise PlanError("group_by requires count or aggregates")
    if aggregate_query and set(plan.select) != set(plan.group_by):
        raise PlanError("aggregate queries must select exactly their grouping fields")
    outputs = [a.output_name for a in plan.aggregates]
    if len(outputs) != len(set(outputs)):
        raise PlanError("aggregate output names cannot repeat")
    for aggregate in plan.aggregates:
        if aggregate.field == "zone":
            raise PlanError("zone is not an aggregate column")
        if aggregate.function == "avg" and aggregate.field not in NUMERIC_FIELDS:
            raise PlanError("AVG requires a numeric measurement column")
    if "zone" in plan.group_by:
        raise PlanError("zone is not a grouping column")
    if aggregate_query and plan.order_by and plan.order_by.field not in plan.group_by:
        raise PlanError("aggregate queries can only order by grouping fields")
    if plan.aggregates and not plan.group_by and plan.limit is not None:
        raise PlanError("scalar aggregates cannot include limit")
    if plan.report_history and (plan.source != "ais_all" or plan.count or aggregate_query):
        raise PlanError("report_history requires non-count AIS report rows")
    if plan.source == "vessels":
        fields = set(plan.select) | set(plan.group_by) | {a.field for a in plan.aggregates} | {filter.field for filter in plan.filters}
        if plan.order_by:
            fields.add(plan.order_by.field)
        unsupported = fields - STATIC_FIELDS
        if unsupported:
            raise PlanError(f"vessels only supports static fields; use ais_all for: {', '.join(sorted(unsupported))}")
    limit = plan.effective_limit()
    if plan.all and plan.filters:
        raise PlanError("all=true cannot be combined with filters")
    # Without this, a plan the LLM left empty would return the whole table.
    if not (plan.all or plan.filters or plan.order_by or limit is not None or plan.count or plan.aggregates):
        raise PlanError("query plan needs a filter or an explicit all=true request")
    if plan.count and not plan.group_by and (plan.order_by or limit is not None):
        raise PlanError("count queries cannot include order_by or limit")
    if plan.count and not plan.group_by and plan.select:
        raise PlanError("count queries cannot include selected columns")
    if "zone" in plan.select:
        raise PlanError("zone is a spatial filter and cannot be selected as an ais_all column")
    for field in plan.select:
        if plan.select.count(field) > 1:
            raise PlanError(f"selected column '{field}' appears more than once")
    if plan.limit is not None and not 1 <= plan.limit <= MAX_LIMIT:
        raise PlanError(f"limit must be between 1 and {MAX_LIMIT}")
    if plan.order_by and plan.order_by.field == "zone":
        raise PlanError("zone is a spatial filter and cannot be used for ordering")


def check_operator(filter: Filter) -> None:
    """Text fields and zones only support eq and ne: "a name greater than X" means nothing."""
    if filter.operator in ("is_null", "is_not_null"):
        if filter.field == "zone":
            raise PlanError("zone is not a column and cannot use null predicates")
        return
    if filter.operator == "contains":
        if filter.field not in TEXT_FIELDS:
            raise PlanError("contains requires a text column")
        return
    if filter.operator == "in":
        if filter.field in ("zone", "ts_raw"):
            raise PlanError("IN does not support zones or time periods")
        return
    numeric_or_time = filter.field in NUMERIC_FIELDS or filter.field in ("mmsi", "ts_raw")
    if not numeric_or_time and filter.operator not in ("eq", "ne"):
        raise PlanError(f"{filter.field} only supports 'eq' and 'ne'")


def build_condition(filter: Filter) -> str:
    check_operator(filter)
    field, value = filter.field, filter.value
    operator = OPERATORS[filter.operator]
    if filter.operator in ("is_null", "is_not_null"):
        if value is not None or filter.parameter is not None:
            raise PlanError("null predicates cannot contain a value or parameter")
        return f"{field} {operator}"
    if filter.parameter is not None:
        raise PlanError(f"unresolved query parameter '{filter.parameter}' for {field}")
    if value is None:
        raise PlanError(f"{field} filter is missing a value")

    if filter.operator == "in":
        if not isinstance(value, list) or not 1 <= len(value) <= 100:
            raise PlanError("IN requires a list of 1 to 100 values")
        literals = [scalar_literal(field, item) for item in value]
        return f"{field} IN ({', '.join(literals)})"
    if filter.operator == "contains":
        if not isinstance(value, str) or not value.strip() or len(value) > 128:
            raise PlanError("contains requires 1 to 128 characters of literal text")
        escaped = value.replace("!", "!!").replace("%", "!%").replace("_", "!_")
        return f"{field} ILIKE {quote('%' + escaped + '%')} ESCAPE '!'"
    if field == "zone":
        if not isinstance(value, str) or not value.strip():
            raise PlanError("zone filters need a non-empty text value")
        return zone_condition(filter.operator, value.strip())
    if field == "ts_raw":
        return timestamp_condition(filter.operator, value)
    return f"{field} {operator} {scalar_literal(field, value)}"


def scalar_literal(field: str, value: Any) -> str:
    """The same type checks and quoting for equality, comparisons and IN entries."""
    if field == "mmsi":
        if not isinstance(value, int) or isinstance(value, bool):
            raise PlanError("mmsi filters need an integer value")
        return str(value)
    if field in NUMERIC_FIELDS:
        if not is_number(value):
            raise PlanError(f"{field} filters need a numeric value")
        return str(value)

    # What is left are the text fields.
    if not isinstance(value, str):
        raise PlanError(f"{field} filters need a text value")
    return quote(value)


def zone_condition(operator: str, zone_name: str) -> str:
    """A zone is a point, so "in the zone" means a position within 10 km of that point.

    Several zones can share a name, so the reference is every point with that name. A report
    with no valid position is neither inside nor outside a zone.
    """
    within = (
        f"ST_DWithin({REPORT_POSITION}, (SELECT ST_Collect("
        "ST_SetSRID(ST_MakePoint(z.longitude, z.latitude), 4326))::geography "
        f"FROM zone z WHERE z.name = {quote(zone_name)}), 10000)"
    )
    return within if operator == "eq" else f"NOT {within}"


def timestamp_condition(operator: str, value: Any) -> str:
    """A day or minute (2026-09-08, 2026-09-08T20:00) covers a period, a timestamp is one moment."""
    if not isinstance(value, str):
        raise PlanError("ts_raw filters need a date or timestamp string")
    parsed = parse_ts_raw(value)
    if parsed is None:
        raise PlanError(
            "ts_raw must be a date (YYYY-MM-DD), minute (YYYY-MM-DDTHH:MM) or "
            "timestamp (YYYY-MM-DDTHH:MM:SS)"
        )
    kind, start = parsed
    if kind == "day":
        return period_condition(operator, start, start + timedelta(days=1))
    if kind == "minute":
        return period_condition(operator, start, start + timedelta(minutes=1))
    return f"ts_raw {OPERATORS[operator]} TIMESTAMP '{timestamp_text(start)}'"


def period_condition(operator: str, start: datetime, end: datetime) -> str:
    """A whole day or minute covers [start, end).

    Direct bounds let the database skip the daily tables outside the period; casting ts_raw
    would make it scan every day, which also runs the server out of shared memory on large
    spatial scans.
    """
    start_sql = f"TIMESTAMP '{start:%Y-%m-%d %H:%M:%S}'"
    end_sql = f"TIMESTAMP '{end:%Y-%m-%d %H:%M:%S}'"
    match operator:
        case "eq":
            return f"ts_raw >= {start_sql} AND ts_raw < {end_sql}"
        case "ne":
            return f"(ts_raw < {start_sql} OR ts_raw >= {end_sql})"
        case "gt":
            return f"ts_raw >= {end_sql}"
        case "gte":
            return f"ts_raw >= {start_sql}"
        case "lt":
            return f"ts_raw < {start_sql}"
        case "lte":
            return f"ts_raw < {end_sql}"
    raise PlanError(f"unknown operator '{operator}'")


def timestamp_text(moment: datetime) -> str:
    """2026-09-09 12:00:00, with a fraction only when there is one (.125, .125100)."""
    text = f"{moment:%Y-%m-%d %H:%M:%S}"
    if moment.microsecond % 1000 == 0 and moment.microsecond:
        text += f".{moment.microsecond // 1000:03d}"
    elif moment.microsecond:
        text += f".{moment.microsecond:06d}"
    return text


def quote(text: str) -> str:
    """A SQL text literal. Doubling single quotes keeps the value from ending the literal."""
    return "'" + text.replace("'", "''") + "'"


def is_number(value: Any) -> bool:
    # In Python True and False are also ints, but they are not numbers here.
    return isinstance(value, (int, float)) and not isinstance(value, bool)
