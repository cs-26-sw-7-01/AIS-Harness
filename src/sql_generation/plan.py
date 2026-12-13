"""Query plans: the LLM describes a question as a plan instead of writing SQL itself.

A plan says which source to read and what to select, filter on and order by. Values that change from question to
question (a vessel name, a date) can be marked as parameters. A plan whose parameter values
are left open is a reusable template: a later, similar question only has to fill them in.

A plan offers the same small template interface as direct.py's DirectTemplate (check,
operators_for, literal_zone_names, to_sql, reusable_template, describe_for_jev), so
resolve.py, cache.py and pipeline.py work with either kind.

Reading order: the plan model, `generate_plan`, and at the bottom the LLM instruction.
"""

import json
from collections.abc import Sequence
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, field_validator

from src.core.llm import prompt_llm
from src.caching.parameters import parse_day, parse_minute, parse_timestamp
from src.sql_generation.template import TemplateError

import logging

logger = logging.getLogger(__name__)

TEXT_FIELDS = {
    "type_of_mobile", "nav_status", "imo", "callsign", "name", "ship_type", "cargo_type",
    "position_fixing_device", "destination", "eta",
}
NUMERIC_FIELDS = {
    "latitude", "longitude", "rot", "sog", "cog", "heading", "width", "length", "draught",
    "size_a", "size_b", "size_c", "size_d",
}
# "zone" is not a column: it is a spatial filter on a named point from the zone table.
ALL_FIELDS = TEXT_FIELDS | NUMERIC_FIELDS | {"mmsi", "ts_raw", "zone"}
# Fields that name one vessel, for the single-vessel lookups below.
VESSEL_FIELDS = {"name", "mmsi", "callsign", "imo"}
# Static columns shared by ais_all and the one-row-per-vessel materialized view.
# Voyage-dependent fields (including draught) must still come from AIS reports.
STATIC_FIELDS = {
    "mmsi", "name", "callsign", "imo", "ship_type", "type_of_mobile", "cargo_type",
    "position_fixing_device", "length", "width", "size_a", "size_b", "size_c", "size_d",
}

OPERATORS = {"eq": "=", "ne": "<>", "gt": ">", "gte": ">=", "lt": "<", "lte": "<=", "is_null": "IS NULL", "is_not_null": "IS NOT NULL", "in": "IN", "contains": "CONTAINS (case-insensitive literal text)"}

# The fields each extractor can deliver a value for.
EXTRACTOR_FIELDS = {
    "vessel_name_from_db": {"name"},
    "ship_type_from_db": {"ship_type"},
    "cargo_type_from_db": {"cargo_type"},
    "type_of_mobile_from_db": {"type_of_mobile"},
    "position_fixing_device_from_db": {"position_fixing_device"},
    "zone_name_from_db": {"zone"},
    "mmsi": {"mmsi"},
    "callsign": {"callsign"},
    "imo": {"imo"},
    "number": NUMERIC_FIELDS,
    "vessel_names_from_db": {"name"},
    "ship_types_from_db": {"ship_type"},
    "name_fragment": {"name"},
    "explicit_date": {"ts_raw"},
    "date_range_start": {"ts_raw"},
    "date_range_end": {"ts_raw"},
}

# What a column holds, so Jev can tell apart columns with similar names or meanings,
# such as length and size_a.
COLUMN_MEANING = {
    "ts_raw": "report timestamp",
    "type_of_mobile": "AIS transponder class",
    "mmsi": "MMSI",
    "latitude": "latitude",
    "longitude": "longitude",
    "nav_status": "navigational status",
    "rot": "rate of turn",
    "sog": "speed over ground",
    "cog": "course over ground",
    "heading": "heading, the direction the bow points",
    "imo": "IMO number",
    "callsign": "call sign",
    "name": "vessel name",
    "ship_type": "ship type or category",
    "cargo_type": "cargo type",
    "width": "vessel width",
    "length": "vessel length",
    "zone": "named zone",
    "position_fixing_device": "position fixing device",
    "draught": "draught",
    "destination": "reported destination",
    "eta": "estimated time of arrival",
    "size_a": "GPS antenna distance to bow",
    "size_b": "GPS antenna distance to stern",
    "size_c": "GPS antenna distance to port",
    "size_d": "GPS antenna distance to starboard",
}


def known_field(name: str) -> str:
    if name not in ALL_FIELDS:
        raise ValueError(f"unknown field '{name}'")
    return name


FieldName = Annotated[str, AfterValidator(known_field)]
Operator = Literal["eq", "ne", "gt", "gte", "lt", "lte", "is_null", "is_not_null", "in", "contains"]
# How a parameter's value is found in a new question, see parameters.py.
Extractor = Literal[
    "vessel_name_from_db", "ship_type_from_db", "cargo_type_from_db", "type_of_mobile_from_db",
    "position_fixing_device_from_db", "zone_name_from_db", "mmsi", "callsign", "imo", "number",
    "explicit_date", "date_range_start", "date_range_end",
    "vessel_names_from_db", "ship_types_from_db", "name_fragment",
]

# The LLM must not invent keys, so unknown ones are an error.
STRICT = ConfigDict(extra="forbid")


class Parameter(BaseModel):
    model_config = STRICT
    name: str
    extractor: Extractor
    # Set by the LLM for the question it was asked. Empty in a stored template.
    value: Any = None

    @field_validator("extractor", mode="before")
    @classmethod
    def old_extractor_name(cls, extractor: Any) -> Any:
        """Older templates in the shared Qdrant collection call `number` `numeric_comparison`."""
        return "number" if extractor == "numeric_comparison" else extractor


class Filter(BaseModel):
    """One condition. It holds either a literal `value` or the name of a `parameter`."""
    model_config = STRICT
    field: FieldName
    operator: Operator
    value: Any = None
    parameter: str | None = None


class OrderBy(BaseModel):
    model_config = STRICT
    field: FieldName
    direction: Literal["asc", "desc"]


class Aggregate(BaseModel):
    """Only explicitly supported aggregates; output names are fixed by the operation."""
    model_config = STRICT
    function: Literal["avg", "count_distinct"]
    field: FieldName

    @property
    def output_name(self) -> str:
        return f"avg_{self.field}" if self.function == "avg" else "count"


class QueryPlan(BaseModel):
    model_config = STRICT
    intent: str = ""
    # Old cached plans keep their report semantics when this key is absent.
    source: Literal["ais_all", "vessels"] = "ais_all"
    parameters: list[Parameter] = []
    select: list[FieldName] = []
    filters: list[Filter] = []
    order_by: OrderBy | None = None
    limit: int | None = None
    count: bool = False
    all: bool = False
    report_history: bool = False
    aggregates: list[Aggregate] = []
    group_by: list[FieldName] = []

    @field_validator("parameters", "select", "filters", "aggregates", "group_by", mode="before")
    @classmethod
    def null_as_empty_list(cls, value):
        """Some models write null for an empty list."""
        return [] if value is None else value

    # ---- The template interface (shared with direct.DirectTemplate) ----

    def check(self) -> None:
        """Rejects a template the LLM wrote inconsistently, before any value is extracted."""
        # build_sql imports this module, so it is imported here and not at the top.
        from src.sql_generation.build_sql import check_template

        if not self.intent.strip():
            raise TemplateError("query template must include a non-empty intent")

        extractors = {}
        for parameter in self.parameters:
            if not parameter.name.strip():
                raise TemplateError("query parameter names cannot be empty")
            if parameter.name in extractors:
                raise TemplateError(f"query template defines parameter '{parameter.name}' more than once")
            # With two parameters of one kind, extraction could not tell which value goes where.
            if parameter.extractor in extractors.values():
                raise TemplateError(f"query template can define at most one '{parameter.extractor}' parameter")
            extractors[parameter.name] = parameter.extractor

        used = set()
        for filter in self.filters:
            if filter.operator in ("is_null", "is_not_null"):
                if filter.value is not None or filter.parameter is not None:
                    raise TemplateError("null predicates cannot contain a value or parameter")
                continue
            if filter.value is not None and filter.parameter is not None:
                raise TemplateError(f"{filter.field} filter cannot contain both a literal value and a parameter")
            if filter.value is None and filter.parameter is None:
                raise TemplateError(f"{filter.field} filter must contain either a literal value or a parameter")
            if filter.parameter is None:
                continue
            if filter.parameter not in extractors:
                raise TemplateError(f"filter references undefined query parameter '{filter.parameter}'")
            extractor = extractors[filter.parameter]
            if filter.field not in EXTRACTOR_FIELDS[extractor]:
                raise TemplateError(f"extractor '{extractor}' cannot provide a value for field '{filter.field}'")
            is_list = extractor in ("vessel_names_from_db", "ship_types_from_db")
            if is_list != (filter.operator == "in"):
                raise TemplateError("list parameters require IN; IN parameters require a list extractor")
            if extractor == "name_fragment" and filter.operator != "contains":
                raise TemplateError("name_fragment parameters require contains")
            used.add(filter.parameter)

        for name in extractors:
            if name not in used:
                raise TemplateError(f"query parameter '{name}' is not referenced by a filter")

        check_template(self)

    def operators_for(self, name: str) -> list[str]:
        """The operators the parameter is compared with, e.g. ["gt"] for "faster than"."""
        return [filter.operator for filter in self.filters if filter.parameter == name]

    def literal_zone_names(self) -> list[str]:
        """Zone names written into the plan as fixed values. They are checked against the question."""
        return [filter.value for filter in self.filters if filter.field == "zone" and filter.parameter is None]

    def to_sql(self, values: dict[str, Any], canonical_zones: dict[str, str] | None = None) -> str:
        """The SQL with the resolved parameter values filled in.

        `canonical_zones` maps a fixed zone name to its spelling in the database
        ("aalborg havn" -> "AALBORG"), once resolve.py has checked it.
        """
        from src.sql_generation.build_sql import build_sql  # see check()

        canonical_zones = canonical_zones or {}
        template = self.model_copy(deep=True)
        for filter in template.filters:
            if filter.parameter is not None:
                if filter.parameter not in values:
                    raise TemplateError(f"unresolved parameter '{filter.parameter}'")
                filter.value = values[filter.parameter]
                filter.parameter = None
            elif filter.field == "zone" and filter.value in canonical_zones:
                filter.value = canonical_zones[filter.value]
        return build_sql(template)

    def reusable_template(self) -> "QueryPlan":
        """The plan without this question's parameter values, as it is stored in Qdrant."""
        template = self.model_copy(deep=True)
        for parameter in template.parameters:
            parameter.value = None
        return template

    def describe_for_jev(self) -> str:
        """A full description of the template for Jev."""
        columns = ", ".join(f"{field} ({COLUMN_MEANING[field]})" for field in self.select)
        aggregate_columns = [f"{a.function.upper()}({a.field}) AS {a.output_name}" for a in self.aggregates]
        if self.count and self.group_by:
            aggregate_columns.append("COUNT(*) AS count")
        if aggregate_columns:
            columns = ", ".join(([columns] if columns else []) + aggregate_columns)
        if not columns:
            columns = "* (static vessel records)" if self.source == "vessels" else "* (whole reports)"

        extractors = {parameter.name: parameter.extractor for parameter in self.parameters}
        filters = []
        for filter in self.filters:
            if filter.operator in ("is_null", "is_not_null"):
                filters.append(f"{filter.field} {OPERATORS[filter.operator]}")
                continue
            if filter.parameter is not None:
                if filter.parameter in extractors:
                    constraint = f"{camel_case(extractors[filter.parameter])} parameter"
                    if extractors[filter.parameter] in ("vessel_names_from_db", "ship_types_from_db"):
                        constraint += " (list of every requested value)"
                else:
                    constraint = "missing parameter"
            elif filter.value is not None:
                constraint = f"literal {json.dumps(filter.value, ensure_ascii=False)}"
            else:
                constraint = "missing constraint"
            filters.append(f"{filter.field} {OPERATORS[filter.operator]} ({constraint})")

        order = "none"
        if self.order_by:
            order = f"{self.order_by.field} {self.order_by.direction.upper()}"
        limit = self.effective_limit()
        history = "; report_history: true (every matching received report; preserve duplicates)" if self.report_history else ""
        grouping = f"; group_by: {', '.join(self.group_by)}" if self.group_by else ""
        return (
            f"Select {columns}; filters: [{', '.join(filters)}]; count: {str(self.count).lower()}; "
            f"all: {str(self.all).lower()}; order: {order}; limit: {'none' if limit is None else limit}; "
            f"source: {self.source} ({'one row per vessel; representative static values' if self.source == 'vessels' else 'AIS reports'}){history}{grouping}"
        )

    # ---- Single-vessel lookups ----

    def is_single_vessel_identity_lookup(self) -> bool:
        """True for "the MMSI of the vessel named X" or "the name of the vessel with MMSI X".

        A vessel has thousands of position reports, so such a lookup must return one row
        and not one row per report.
        """
        if self.aggregates or self.group_by or self.report_history or self.count or len(self.select) != 1:
            return False
        intent = self.intent.lower()
        if not any(phrase in intent for phrase in ("a vessel", "the vessel", "one vessel", "single vessel")):
            return False

        equals = {filter.field for filter in self.filters if filter.operator == "eq"}
        selected = self.select[0]
        return (selected == "mmsi" and "name" in equals) or (selected == "name" and "mmsi" in equals)

    def identifies_one_vessel(self) -> bool:
        return any(filter.operator == "eq" and filter.field in VESSEL_FIELDS for filter in self.filters)

    def is_vessel_lookup_at_a_moment(self) -> bool:
        """One vessel at a minute or timestamp, such as "the speed of WISMAR on 2026-09-08 at 20:00".

        A minute holds several reports, and the answer is the newest one.
        """
        at_a_moment = False
        for filter in self.filters:
            if filter.field == "ts_raw" and filter.operator == "eq" and isinstance(filter.value, str):
                parsed = parse_ts_raw(filter.value)
                if parsed is not None and parsed[0] != "day":
                    at_a_moment = True
        return not self.aggregates and not self.group_by and not self.report_history and not self.count and not self.all and self.identifies_one_vessel() and at_a_moment

    def is_vessel_value_lookup(self) -> bool:
        """One value of one vessel without a moment, such as "how long is WISMAR".

        A vessel sends many reports, some incomplete, and a few may disagree, so the answer is
        the most common value with placeholders such as NULL or "Unknown" ranked last. A user
        who wants the value at a certain time asks for that time instead.
        """
        return (
            not self.aggregates
            and not self.group_by
            and not self.report_history
            and not self.count
            and not self.all
            and len(self.select) > 0
            and self.order_by is None
            and self.identifies_one_vessel()
            and not self.is_vessel_lookup_at_a_moment()
            and self.effective_limit() == 1
        )

    def effective_order_by(self) -> OrderBy | None:
        if self.order_by is None and self.is_vessel_lookup_at_a_moment():
            return OrderBy(field="ts_raw", direction="desc")
        return self.order_by

    def effective_limit(self) -> int | None:
        # A name, call sign or IMO can match several vessel records. The view already
        # has one row per MMSI, so it needs no inferred single-row limit at all.
        if self.source == "vessels":
            return self.limit
        if self.limit is None and (self.is_single_vessel_identity_lookup() or self.is_vessel_lookup_at_a_moment()):
            return 1
        return self.limit


def parse_ts_raw(value: str) -> tuple[str, datetime] | None:
    """Reads a ts_raw value as ("day", start), ("minute", start) or ("timestamp", moment).

    A day or a minute stands for the whole period, so the precision is kept. None if the
    value is none of the three ISO forms. The parsing itself lives in parameters.py.
    """
    day = parse_day(value)
    if day:
        return "day", datetime(day.year, day.month, day.day)
    minute = parse_minute(value)
    if minute:
        return "minute", minute
    moment = parse_timestamp(value)
    if moment:
        return "timestamp", moment
    return None


def camel_case(extractor: str) -> str:
    """vessel_name_from_db -> VesselNameFromDb, the extractor name shown to Jev."""
    return "".join(part.capitalize() for part in extractor.split("_"))


class GeneratedPlan(BaseModel):
    model_config = STRICT
    # The question with spelling fixed. Templates are stored under this cleaner wording.
    corrected_question: str
    query_plan: QueryPlan


def generate_plan(question: str, errors: Sequence[str] = ()) -> tuple[QueryPlan, str]:
    """A new plan and the corrected question. `errors` come from a failed validation attempt."""
    instruction = PLAN_INSTRUCTION
    if errors:
        instruction += (
            "\n\n IMPORTANT: The previous validation attempt failed with these errors. "
            "Generate a new plan that addresses them:\n- " + "\n- ".join(errors)
        )
    reply = prompt_llm(question, instruction, purpose="generate_plan")
    # Decode exactly one JSON object. Prose before or after a complete object does not
    # change its meaning, but a second object does; malformed/truncated JSON gets one
    # bounded formatting retry.
    for attempt in range(2):
        try:
            content = reply[max(reply.find("{"), 0):]
            payload, end = json.JSONDecoder().raw_decode(content)
            remainder = content[end:].strip().removeprefix("```").strip()
            if not isinstance(payload, dict) or remainder.startswith(("{", "[")):
                raise ValueError("expected a single JSON object")
            generated = GeneratedPlan.model_validate(payload)
            break
        except json.JSONDecodeError:
            if attempt:
                raise
            reply = prompt_llm(question, instruction + "\nYour previous response was malformed JSON. Return one complete JSON object only.", purpose="generate_plan")

    logger.info("New query plan generated: %s", generated.query_plan)

    return generated.query_plan, generated.corrected_question.strip()


PLAN_INSTRUCTION = """
Turn a question about vessels or AIS reports into a reusable query template. Return ONLY JSON matching:
{
  "corrected_question": "the user's question with spelling and grammar corrected",
  "query_plan": {
    "intent": "short description of the requested result and filters",
    "source": "vessels" | "ais_all",
    "select": ["field_to_return", "..."],
    "parameters": [{"name": "...", "extractor": "...", "value": ...}],
    "filters": [
      {"field": "...", "operator": "...", "value": ...}
      or
      {"field": "...", "operator": "...", "parameter": "parameter_name"}
    ],
    "order_by": {"field": "...", "direction": "asc" | "desc"} | null,
    "limit": number | null,
    "count": boolean,
    "all": boolean,
    "report_history": boolean,
    "aggregates": [{"function": "avg" | "count_distinct", "field": "..."}],
    "group_by": ["field", "..."]
  }
}

For corrected_question, fix spelling and grammar only. Preserve the user's meaning, vessel
names, place names, numbers, dates, and other values exactly; do not answer or paraphrase the
question. Use this corrected wording only for indexing the question, not for changing the
query plan's interpretation.

Use only the fields below. Never invent a field or write SQL.
- Text fields: type_of_mobile, nav_status, imo, callsign, name, ship_type,
  cargo_type, position_fixing_device, destination, eta
- Spatial filter: zone (a named point from the zone table; matches AIS positions within 10 km)
- Integer field: mmsi
- Numeric fields: latitude, longitude, rot, sog, cog, heading, width, length,
  draught, size_a, size_b, size_c, size_d
- Timestamp field: ts_raw

Choose source to match the requested data:
- Use source="vessels" for static vessel information without a requested report time or
  history, including identity, dimensions, lists of vessels and counts of vessels. This
  materialized view has one row per MMSI. Each static column is its most common known value
  across reports, excluding unknown placeholders; a value never known is NULL.
  Its supported fields are mmsi, name, callsign, imo, ship_type, type_of_mobile, cargo_type,
  position_fixing_device, length, width, size_a, size_b, size_c, size_d.
- Use source="ais_all" if any requested column, filter or ordering requires ts_raw,
  latitude, longitude, zone, nav_status, rot, sog, cog, heading, draught, destination or eta.
  Also use ais_all for explicit report counts, history, time series, or values at a specific
  date/time, even if the selected columns are static. Do not remove a requested time or
  report constraint just to use vessels. Mixed static and report fields use ais_all.
- All selected, filtered and ordered fields must exist in the chosen source. An empty
  select returns every column of that source. Do not invent a join or extra source.

Supported parameter extractors:
- vessel_name_from_db: one known vessel name from vessels.name
- ship_type_from_db: one known ship type from vessels.ship_type
- cargo_type_from_db: one known cargo type from vessels.cargo_type
- type_of_mobile_from_db: one known AIS transponder class from vessels.type_of_mobile
- position_fixing_device_from_db: one known device from vessels.position_fixing_device
- zone_name_from_db: one known zone name from zone.name
- mmsi: one nine-digit MMSI explicitly labeled in the question
- callsign: one radio call sign explicitly labeled in the question, written in upper case
- imo: one seven-digit IMO number explicitly labeled in the question; the value is the seven
  digits as a string, without an "IMO" prefix
- number: one number following an explicit comparison phrase
- vessel_names_from_db: a JSON list of all requested known vessel names; use only with name IN
- ship_types_from_db: a JSON list of all requested known ship types; use only with ship_type IN
- name_fragment: literal text the user asks names to contain; use only with name contains
- explicit_date: one explicit date or timestamp in the question
- date_range_start and date_range_end: the two explicit endpoints when the question requests
  a date range; use both exactly once, in chronological order in the question

Supported operators:
- Text fields: eq, ne, in (nonempty JSON list), contains (case-insensitive literal substring)
- Any real column: is_null, is_not_null (no value or parameter; not valid for zone)
- Zone field: eq (inside the named zone), ne (outside the named zone)
- Numeric and mmsi fields: eq, ne, gt, gte, lt, lte
- ts_raw: eq, ne, gt, gte, lt, lte

For ts_raw, use YYYY-MM-DD for a whole calendar date, YYYY-MM-DDTHH:MM for a time given to
the minute (it covers that whole minute), or YYYY-MM-DDTHH:MM:SS only when the question gives
seconds. Never add seconds the question did not give: "2026-09-08 at 20:00" is
"2026-09-08T20:00", not "2026-09-08T20:00:00". For a scalar value of one vessel at a time, use ts_raw eq; the
newest report in that minute is returned, so do not set order_by or limit for it. The database stores this field as a
timestamp without time zone; the original CSV timestamp format is DD/MM/YYYY HH:MM:SS.
Use the field name ts_raw, not the original CSV heading "Timestamp".

Rules:
- Include only conditions explicitly requested by the user. Combine conditions with AND.
- Same-field alternatives use one IN filter, not separate equality filters joined by AND.
  For multiple vessel names/types, use vessel_names_from_db/ship_types_from_db parameters
  containing every requested value. Do not select an arbitrary single candidate.
- A name contains request uses contains and a name_fragment parameter, not an exact-name
  database extractor. Treat wildcard characters as literal text. Never invent SQL patterns.
- For arithmetic averages use aggregates=[{"function":"avg","field":"sog"}] (or the
  requested numeric field), with select=[] for scalar results; output key is avg_<field>.
  Average received reports for temporal data, and one row per vessel for static attributes.
  AVG ignores NULL; do not treat unknown values as zero. Never infer a latest-report limit.
- Maximum/highest and minimum/lowest numeric values are also supported: select only the
  requested field, keep all requested filters, set order_by to that field DESC for maximum
  or ASC for minimum, and limit=1, with aggregates=[] and group_by=[]. This one-result
  interpretation is allowed even without an explicit numeric result limit in the question.
  Do not reject extrema because there is no max/min function in the aggregate schema.
- For counts per category, use count=true, group_by=[category], select=[category].
  Return every group including NULL unless the user excludes it. Count output key is count.
- For distinct vessels reporting in a period, use source="ais_all", count=false,
  select=[], aggregates=[{"function":"count_distinct","field":"mmsi"}]; output key is count.
- group_by may be combined with averages/distinct counts. Select exactly the grouping fields.
  Leave aggregates=[] and group_by=[] for ordinary requests. Order grouped results only by a
  grouping field; do not invent aggregate ordering or operations outside this grammar.
- Preserve vessel-type qualifiers even alongside an identifier: "the passenger vessel X"
  requires both name=X and ship_type="Passenger"; "the cargo ship X" requires name=X and
  ship_type="Cargo". Names can be shared by vessels of different types. Return every vessel
  satisfying all requested filters, not every vessel with that name regardless of type.
- An identity question such as "which vessel has IMO ..." or "which ship has call sign ..."
  asks for the vessel name: select=["name"]. It does not ask for a whole vessel record.
  Use the identifier as a filter, not as an additional selected column unless requested.
- Set select to the database field(s) the user asks to see. Use [] for ungrouped count queries,
  requests to list vessels/reports without specifying columns, or explicit requests for every
  column.
- Write intent as a short semantic summary that distinguishes selected data from filters.
- Choose which changing values should be reusable parameters and which should remain fixed
  literals in this plan. A requested result count is always a fixed limit in this plan, not a
  parameter, so plans with different requested counts are distinct templates.
- Use at most one parameter for each extractor type in a plan. Reuse that parameter from
  multiple filters only when the same extracted value is intended for all of them. If a
  question contains several values of one extractor type and their roles cannot be represented
  by one slot, keep the extra value(s) literal in this plan.
- Every parameter must use exactly one supported extractor from the list above. Parameter
  names should describe the value, e.g. vessel_name, ship_type, mmsi, speed, or report_date.
- Use each *_from_db extractor only for its matching field; use zone_name_from_db only for
  zone, mmsi only for mmsi, callsign only for callsign, imo only for imo, number only for
  numeric comparison fields, and date extractors only for ts_raw.
- A call sign or IMO number in a filter changes from question to question: use its callsign or
  imo parameter, not a literal filter value, unless the one-parameter-per-extractor rule
  requires a literal. Keep a requested IMO value that is not seven digits (e.g. "Unknown") as a
  literal filter value.
- For nav_status, destination and eta filters, use literal values. Never require the user to put
  values in quotation marks.
- For a filter range such as "from DATE to DATE" or "between DATE and DATE", add two ts_raw
  filters and parameters using date_range_start and date_range_end respectively.
- For a request with both a result count and a numeric comparison, keep the requested count in
  "limit" and parameterize at most one comparison number.
- Only parameterize a numeric comparison value when the question has exactly one such value.
  If it has multiple comparison values, keep those filter values literal so extraction cannot
  assign the wrong number to the wrong field.
- Every declared parameter must be referenced by a filter. Comparisons must contain exactly
  one of value or parameter; is_null/is_not_null must contain neither.
- For missing or unknown static values in vessels, use is_null, never equality to "Unknown".
  For known values use is_not_null. Literal report values such as "Unknown" remain text comparisons.
- Use the SQL field names above, not display labels from the CSV.
- For ship types and database-backed categorical filters, preserve the user's requested value.
- Use a zone filter for a named place such as Aalborg or Kattegat, with a zone_name_from_db
  parameter when making the zone reusable.
- Use count=true for how many matching vessels (source="vessels") or position reports
  (source="ais_all") there are. Do not substitute report counts for vessel counts.
- Use all=true only when the user explicitly asks to see all vessels or reports without filters.
- Use order_by only when the user requests ordering. For "fastest", order by sog desc.
- Set limit only when the user requests a result limit. Limits must be from 1 to 10000.
- With source="vessels", use limit=null unless the user explicitly requests a number of
  results. A name, call sign or IMO can match multiple vessels: return every matching row,
  even when the question says "the vessel". Do not select one arbitrarily or use DISTINCT
  to hide vessels with equal attribute values. A lookup by MMSI already has at most one row.
- With source="ais_all", a singular MMSI-by-name or name-by-MMSI lookup may use limit=1.
- If the question cannot be represented with these fields and operations, return a template
  with intent "unsupported request", no parameters, empty filters, all=false, no ordering,
  no limit, and count=false.
- Determine whether the request is for one identified vessel, multiple vessels, a requested number of results, or report-level data. Do not infer an exact count from singular or plural wording alone.
- For a request for vessel attributes, include an equality filter for the requested identifier. If the user asks for static attributes such as length, width, or ship type without requesting a specific time or report history, use source="vessels" and limit=null unless a result count is explicitly requested. Return one row for every matching vessel.
- Do not use limit: 1 to narrow a query that matches multiple vessels. A requested number of vessels is not necessarily the same as a requested number of database rows.
- For a vessel's value at a specific time, use the requested ts_raw filter and do not set order_by or limit; the query builder selects the newest report in that time period.
- Set report_history=true for requests for every matching report, report history or time series,
  including within a single minute. Use source="ais_all", preserve received duplicate rows,
  and set limit=null unless explicitly requested. Preserve requested ordering. Set
  report_history=false for scalar latest-value lookups and counts. Do not narrow history to one row.
- Set limit to the requested number when the user explicitly asks for a number of results. limit applies to database rows, which may be AIS reports rather than distinct vessels; do not imply that it guarantees a requested number of distinct vessels.

Examples:
Question: "Compare the lengths of NERTHUS and DEUTSCHLAND, ordered by MMSI."
Answer: {"corrected_question":"Compare the lengths of NERTHUS and DEUTSCHLAND, ordered by MMSI.","query_plan":{"intent":"Compare lengths of requested vessels","source":"vessels","select":["name","length"],"parameters":[{"name":"names","extractor":"vessel_names_from_db","value":["NERTHUS","DEUTSCHLAND"]}],"filters":[{"field":"name","operator":"in","parameter":"names"}],"order_by":{"field":"mmsi","direction":"asc"},"limit":null}}

Question: "List every report for MMSI 219022903 on 2026-09-10 at 12:01; show ts_raw and speed, oldest first."
Answer: {"corrected_question":"List every report for MMSI 219022903 on 2026-09-10 at 12:01; show ts_raw and speed, oldest first.","query_plan":{"intent":"List every received report in a minute","source":"ais_all","report_history":true,"select":["ts_raw","sog"],"parameters":[{"name":"mmsi","extractor":"mmsi","value":219022903},{"name":"time","extractor":"explicit_date","value":"2026-09-10T12:01"}],"filters":[{"field":"mmsi","operator":"eq","parameter":"mmsi"},{"field":"ts_raw","operator":"eq","parameter":"time"}],"order_by":{"field":"ts_raw","direction":"asc"},"limit":null,"count":false,"all":false}}

Question: "How many vessels have no known IMO number?"
Answer: {"corrected_question":"How many vessels have no known IMO number?","query_plan":{"intent":"Count vessels with missing IMO","source":"vessels","select":[],"parameters":[],"filters":[{"field":"imo","operator":"is_null"}],"order_by":null,"limit":null,"count":true,"all":false}}

Question: "show me cargo ships"
Answer: {"corrected_question":"Show me cargo ships.","query_plan":{"intent":"List cargo vessels","source":"vessels","select":[],"parameters":[],"filters":[{"field":"ship_type","operator":"eq","value":"Cargo"}],"order_by":null,"limit":null,"count":false,"all":false}}

Question: "show cargo ships in Aalborg"
Answer: {"corrected_question":"Show cargo ships in Aalborg.","query_plan":{"intent":"List vessels of a requested ship type inside a requested zone","select":[],"parameters":[{"name":"ship_type","extractor":"ship_type_from_db","value":"Cargo"},{"name":"zone","extractor":"zone_name_from_db","value":"AALBORG"}],"filters":[{"field":"ship_type","operator":"eq","parameter":"ship_type"},{"field":"zone","operator":"eq","parameter":"zone"}],"order_by":null,"limit":null,"count":false,"all":false}}

Question: "show me 10 cargo ships going faster than 5 knots"
Answer: {"corrected_question":"Show me 10 cargo ships going faster than 5 knots.","query_plan":{"intent":"List vessels of a requested ship type faster than a requested speed","select":[],"parameters":[{"name":"ship_type","extractor":"ship_type_from_db","value":"Cargo"},{"name":"speed","extractor":"number","value":5}],"filters":[{"field":"ship_type","operator":"eq","parameter":"ship_type"},{"field":"sog","operator":"gt","parameter":"speed"}],"order_by":null,"limit":10,"count":false,"all":false}}

Question: "how many reports were recorded on 2026-09-08?"
Answer: {"corrected_question":"How many reports were recorded on 2026-09-08?","query_plan":{"intent":"Count reports on a requested date","select":[],"parameters":[{"name":"report_date","extractor":"explicit_date","value":"2026-09-08"}],"filters":[{"field":"ts_raw","operator":"eq","parameter":"report_date"}],"order_by":null,"limit":null,"count":true,"all":false}}

Question: "show reports between 2026-09-08 and 2026-09-10"
Answer: {"corrected_question":"Show reports between 2026-09-08 and 2026-09-10.","query_plan":{"intent":"List reports in a requested date range","select":[],"parameters":[{"name":"start_date","extractor":"date_range_start","value":"2026-09-08"},{"name":"end_date","extractor":"date_range_end","value":"2026-09-10"}],"filters":[{"field":"ts_raw","operator":"gte","parameter":"start_date"},{"field":"ts_raw","operator":"lte","parameter":"end_date"}],"order_by":null,"limit":null,"count":false,"all":false}}

Question: "show me the MMSI of the vessel named RODSAND"
Answer: {"corrected_question":"Show me the MMSI of the vessel named RODSAND.","query_plan":{"intent":"Find a vessel MMSI by vessel name","source":"vessels","select":["mmsi"],"parameters":[{"name":"vessel_name","extractor":"vessel_name_from_db","value":"RODSAND"}],"filters":[{"field":"name","operator":"eq","parameter":"vessel_name"}],"order_by":null,"limit":null,"count":false,"all":false}}

Question: "find the mmsi of the vessel with IMO 9017769"
Answer: {"corrected_question":"Find the MMSI of the vessel with IMO 9017769.","query_plan":{"intent":"Find a vessel MMSI by IMO number","source":"vessels","select":["mmsi"],"parameters":[{"name":"imo_number","extractor":"imo","value":"9017769"}],"filters":[{"field":"imo","operator":"eq","parameter":"imo_number"}],"order_by":null,"limit":null,"count":false,"all":false}}

Question: "what are the length and width of the vessel with MMSI 219012345?"
Answer: {"corrected_question":"What are the length and width of the vessel with MMSI 219012345?","query_plan":{"intent":"Find static vessel dimensions by MMSI","source":"vessels","select":["length","width"],"parameters":[{"name":"mmsi","extractor":"mmsi","value":219012345}],"filters":[{"field":"mmsi","operator":"eq","parameter":"mmsi"}],"order_by":null,"limit":null,"count":false,"all":false}}

Question: "how many cargo vessels are there?"
Answer: {"corrected_question":"How many cargo vessels are there?","query_plan":{"intent":"Count cargo vessels","source":"vessels","select":[],"parameters":[],"filters":[{"field":"ship_type","operator":"eq","value":"Cargo"}],"order_by":null,"limit":null,"count":true,"all":false}}

Question: "which vessel has IMO number 9017769?"
Answer: {"corrected_question":"Which vessel has IMO number 9017769?","query_plan":{"intent":"Find a vessel name by IMO number","source":"vessels","select":["name"],"parameters":[{"name":"imo_number","extractor":"imo","value":"9017769"}],"filters":[{"field":"imo","operator":"eq","parameter":"imo_number"}],"order_by":null,"limit":null,"count":false,"all":false}}

Question: "what was the speed over ground of WISMAR on 2026-09-08 at 20:00"
Answer: {"corrected_question":"What was the speed over ground of WISMAR on 2026-09-08 at 20:00?","query_plan":{"intent":"Find the speed over ground of a requested vessel at a requested time","select":["sog"],"parameters":[{"name":"vessel_name","extractor":"vessel_name_from_db","value":"WISMAR"},{"name":"report_time","extractor":"explicit_date","value":"2026-09-08T20:00"}],"filters":[{"field":"name","operator":"eq","parameter":"vessel_name"},{"field":"ts_raw","operator":"eq","parameter":"report_time"}],"order_by":null,"limit":null,"count":false,"all":false}}

Question: "show all reports"
Answer: {"corrected_question":"Show all reports.","query_plan":{"intent":"List all AIS reports","select":[],"parameters":[],"filters":[],"order_by":null,"limit":null,"count":false,"all":true}}
"""
