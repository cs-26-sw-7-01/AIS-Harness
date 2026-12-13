"""Turns a resolved query plan into SQL.

The SQL is built here from a fixed set of fields and operators, never written by the LLM,
so a plan cannot smuggle in arbitrary SQL. Text values are quoted and numbers are checked.
"""

from datetime import datetime, timedelta
from typing import Any

from src.sql_generation.plan import NUMERIC_FIELDS, OPERATORS, STATIC_FIELDS, TEXT_FIELDS, Filter, QueryPlan, parse_ts_raw
from src.sql_generation.template import TemplateError

MAX_LIMIT = 10_000

# The report's position, written exactly like the expression of each daily table's GiST index
# so the database can use that index. Columns are qualified, because inside a zone subquery
# bare latitude and longitude would refer to the zone.
REPORT_POSITION = (
    "(CASE WHEN ais_all.latitude BETWEEN -90 AND 90 "
    "AND ais_all.longitude BETWEEN -180 AND 180 "
    "THEN ST_SetSRID(ST_MakePoint(ais_all.longitude, ais_all.latitude), 4326)::geography END)"
)


def build_sql(template: QueryPlan) -> str:
    check_structure(template)
    conditions = [build_condition(filter) for filter in template.filters]
    # PostgreSQL sorts NULL first in descending order, so "the fastest vessel" would be a
    # report without a speed. Skipping those rows also lets the column's index serve the sort.
    if template.order_by and not (template.group_by or template.aggregates):
        conditions.append(f"{template.order_by.field} IS NOT NULL")

    columns = ", ".join(template.select)
    if template.aggregates or template.group_by:
        selections = list(template.select)
        for aggregate in template.aggregates:
            expression = f"AVG({aggregate.field})" if aggregate.function == "avg" else f"COUNT(DISTINCT {aggregate.field})"
            selections.append(f"{expression} AS {aggregate.output_name}")
        if template.count:
            selections.append("COUNT(*) AS count")
        sql = f"SELECT {', '.join(selections)} FROM {template.source}"
    elif template.count:
        sql = f"SELECT COUNT(*) FROM {template.source}"
    elif not template.select:
        sql = f"SELECT * FROM {template.source}"
    else:
        sql = f"SELECT {columns} FROM {template.source}"
    if conditions:
        sql += " WHERE " + " AND ".join(conditions)

    if template.source == "ais_all" and template.is_vessel_value_lookup():
        placeholders = " OR ".join(placeholder_condition(field) for field in template.select)
        return sql + (
            f" GROUP BY {columns} ORDER BY CASE WHEN {placeholders} THEN 1 ELSE 0 END, "
            f"COUNT(*) DESC, {columns} LIMIT 1"
        )

    if template.group_by:
        sql += " GROUP BY " + ", ".join(template.group_by)

    order_by = template.effective_order_by()
    if order_by:
        sql += f" ORDER BY {order_by.field} {order_by.direction.upper()}"
    limit = template.effective_limit()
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


def check_template(template: QueryPlan) -> None:
    """Checks a template before extraction, without needing its parameter values."""
    check_structure(template)
    for filter in template.filters:
        check_operator(filter)
        if filter.parameter is None:
            build_condition(filter)


def check_structure(template: QueryPlan) -> None:
    """Rejects plans that make no sense as a query, before any SQL is written."""
    aggregate_query = bool(template.aggregates or template.group_by)
    if template.count and template.aggregates:
        raise TemplateError("count=true cannot be combined with aggregate expressions")
    if len(set(template.group_by)) != len(template.group_by):
        raise TemplateError("group_by fields cannot repeat")
    if template.group_by and not (template.count or template.aggregates):
        raise TemplateError("group_by requires count or aggregates")
    if aggregate_query and set(template.select) != set(template.group_by):
        raise TemplateError("aggregate queries must select exactly their grouping fields")
    outputs = [a.output_name for a in template.aggregates]
    if len(outputs) != len(set(outputs)):
        raise TemplateError("aggregate output names cannot repeat")
    for aggregate in template.aggregates:
        if aggregate.field == "zone":
            raise TemplateError("zone is not an aggregate column")
        if aggregate.function == "avg" and aggregate.field not in NUMERIC_FIELDS:
            raise TemplateError("AVG requires a numeric measurement column")
    if "zone" in template.group_by:
        raise TemplateError("zone is not a grouping column")
    if aggregate_query and template.order_by and template.order_by.field not in template.group_by:
        raise TemplateError("aggregate queries can only order by grouping fields")
    if template.aggregates and not template.group_by and template.limit is not None:
        raise TemplateError("scalar aggregates cannot include limit")
    if template.report_history and (template.source != "ais_all" or template.count or aggregate_query):
        raise TemplateError("report_history requires non-count AIS report rows")
    if template.source == "vessels":
        fields = set(template.select) | set(template.group_by) | {a.field for a in template.aggregates} | {filter.field for filter in template.filters}
        if template.order_by:
            fields.add(template.order_by.field)
        unsupported = fields - STATIC_FIELDS
        if unsupported:
            raise TemplateError(f"vessels only supports static fields; use ais_all for: {', '.join(sorted(unsupported))}")
    limit = template.effective_limit()
    if template.all and template.filters:
        raise TemplateError("all=true cannot be combined with filters")
    # Without this, a plan the LLM left empty would return the whole table.
    if not (template.all or template.filters or template.order_by or limit is not None or template.count or template.aggregates):
        raise TemplateError("query plan needs a filter or an explicit all=true request")
    if template.count and not template.group_by and (template.order_by or limit is not None):
        raise TemplateError("count queries cannot include order_by or limit")
    if template.count and not template.group_by and template.select:
        raise TemplateError("count queries cannot include selected columns")
    if "zone" in template.select:
        raise TemplateError("zone is a spatial filter and cannot be selected as an ais_all column")
    for field in template.select:
        if template.select.count(field) > 1:
            raise TemplateError(f"selected column '{field}' appears more than once")
    if template.limit is not None and not 1 <= template.limit <= MAX_LIMIT:
        raise TemplateError(f"limit must be between 1 and {MAX_LIMIT}")
    if template.order_by and template.order_by.field == "zone":
        raise TemplateError("zone is a spatial filter and cannot be used for ordering")


def check_operator(filter: Filter) -> None:
    """Text fields and zones only support eq and ne: "a name greater than X" means nothing."""
    if filter.operator in ("is_null", "is_not_null"):
        if filter.field == "zone":
            raise TemplateError("zone is not a column and cannot use null predicates")
        return
    if filter.operator == "contains":
        if filter.field not in TEXT_FIELDS:
            raise TemplateError("contains requires a text column")
        return
    if filter.operator == "in":
        if filter.field in ("zone", "ts_raw"):
            raise TemplateError("IN does not support zones or time periods")
        return
    numeric_or_time = filter.field in NUMERIC_FIELDS or filter.field in ("mmsi", "ts_raw")
    if not numeric_or_time and filter.operator not in ("eq", "ne"):
        raise TemplateError(f"{filter.field} only supports 'eq' and 'ne'")


def build_condition(filter: Filter) -> str:
    check_operator(filter)
    field, value = filter.field, filter.value
    operator = OPERATORS[filter.operator]
    if filter.operator in ("is_null", "is_not_null"):
        if value is not None or filter.parameter is not None:
            raise TemplateError("null predicates cannot contain a value or parameter")
        return f"{field} {operator}"
    if filter.parameter is not None:
        raise TemplateError(f"unresolved query parameter '{filter.parameter}' for {field}")
    if value is None:
        raise TemplateError(f"{field} filter is missing a value")

    if filter.operator == "in":
        if not isinstance(value, list) or not 1 <= len(value) <= 100:
            raise TemplateError("IN requires a list of 1 to 100 values")
        literals = [scalar_literal(field, item) for item in value]
        return f"{field} IN ({', '.join(literals)})"
    if filter.operator == "contains":
        if not isinstance(value, str) or not value.strip() or len(value) > 128:
            raise TemplateError("contains requires 1 to 128 characters of literal text")
        escaped = value.replace("!", "!!").replace("%", "!%").replace("_", "!_")
        return f"{field} ILIKE {quote('%' + escaped + '%')} ESCAPE '!'"
    if field == "zone":
        if not isinstance(value, str) or not value.strip():
            raise TemplateError("zone filters need a non-empty text value")
        return zone_condition(filter.operator, value.strip())
    if field == "ts_raw":
        return timestamp_condition(filter.operator, value)
    return f"{field} {operator} {scalar_literal(field, value)}"


def scalar_literal(field: str, value: Any) -> str:
    """The same type checks and quoting for equality, comparisons and IN entries."""
    if field == "mmsi":
        if not isinstance(value, int) or isinstance(value, bool):
            raise TemplateError("mmsi filters need an integer value")
        return str(value)
    if field in NUMERIC_FIELDS:
        if not is_number(value):
            raise TemplateError(f"{field} filters need a numeric value")
        return str(value)

    # What is left are the text fields.
    if not isinstance(value, str):
        raise TemplateError(f"{field} filters need a text value")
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
        raise TemplateError("ts_raw filters need a date or timestamp string")
    parsed = parse_ts_raw(value)
    if parsed is None:
        raise TemplateError(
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
    raise TemplateError(f"unknown operator '{operator}'")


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
