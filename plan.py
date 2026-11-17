"""Query plans: the LLM describes a question as a plan instead of writing SQL itself.

A plan says what to select, filter on and order by. Values that change from question to
question (a vessel name, a date) can be marked as parameters. A plan whose parameter values
are left open is a reusable template: a later, similar question only has to fill them in.

Reading order: the plan model, `generate_plan`, and at the bottom the LLM instruction.
"""

from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict

from llm import prompt_llm, strip_code_fences

TEXT_FIELDS = {
    "type_of_mobile", "nav_status", "imo", "callsign", "name", "ship_type", "cargo_type",
    "position_fixing_device", "destination", "eta", "data_source_type",
}
NUMERIC_FIELDS = {
    "latitude", "longitude", "rot", "sog", "cog", "heading", "width", "length", "draught",
    "size_a", "size_b", "size_c", "size_d",
}
# "zone" is not a column: it is a spatial filter on a named point from the zone table.
ALL_FIELDS = TEXT_FIELDS | NUMERIC_FIELDS | {"mmsi", "ts_raw", "zone"}

OPERATORS = {"eq": "=", "ne": "<>", "gt": ">", "gte": ">=", "lt": "<", "lte": "<="}


class PlanError(Exception):
    """The plan is inconsistent or cannot be turned into SQL."""


def known_field(name: str) -> str:
    if name not in ALL_FIELDS:
        raise ValueError(f"unknown field '{name}'")
    return name


FieldName = Annotated[str, AfterValidator(known_field)]
Operator = Literal["eq", "ne", "gt", "gte", "lt", "lte"]
# How a parameter's value is found in a new question, see parameters.py.
Extractor = Literal[
    "vessel_name_from_db", "ship_type_from_db", "zone_name_from_db", "mmsi", "number",
    "explicit_date", "date_range_start", "date_range_end", "quoted_text",
]

# The LLM must not invent keys, so unknown ones are an error.
STRICT = ConfigDict(extra="forbid")


class Parameter(BaseModel):
    model_config = STRICT
    name: str
    extractor: Extractor
    # Set by the LLM for the question it was asked. Empty in a stored template.
    value: Any = None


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


class QueryPlan(BaseModel):
    model_config = STRICT
    intent: str = ""
    parameters: list[Parameter] = []
    select: list[FieldName] = []
    filters: list[Filter] = []
    order_by: OrderBy | None = None
    limit: int | None = None
    count: bool = False
    all: bool = False

    def reusable_template(self) -> "QueryPlan":
        """The plan without this question's parameter values, as it is stored in Qdrant."""
        template = self.model_copy(deep=True)
        for parameter in template.parameters:
            parameter.value = None
        return template

    def is_single_vessel_identity_lookup(self) -> bool:
        """True for "the MMSI of the vessel named X" or "the name of the vessel with MMSI X".

        A vessel has thousands of position reports, so such a lookup must return one row
        and not one row per report.
        """
        if self.count or len(self.select) != 1:
            return False
        intent = self.intent.lower()
        if not any(phrase in intent for phrase in ("a vessel", "the vessel", "one vessel", "single vessel")):
            return False

        equals = {filter.field for filter in self.filters if filter.operator == "eq"}
        selected = self.select[0]
        return (selected == "mmsi" and "name" in equals) or (selected == "name" and "mmsi" in equals)

    def effective_limit(self) -> int | None:
        if self.limit is None and self.is_single_vessel_identity_lookup():
            return 1
        return self.limit


class GeneratedPlan(BaseModel):
    model_config = STRICT
    # The question with spelling fixed. Templates are stored under this cleaner wording.
    corrected_question: str
    query_plan: QueryPlan


def generate_plan(question: str) -> GeneratedPlan:
    reply = prompt_llm(question, PLAN_INSTRUCTION)
    return GeneratedPlan.model_validate_json(strip_code_fences(reply))


PLAN_INSTRUCTION = """Turn a question about AIS vessel reports into a reusable query template. Return ONLY JSON matching:
{
  "corrected_question": "the user's question with spelling and grammar corrected",
  "query_plan": {
    "intent": "short description of the requested result and filters",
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
    "all": boolean
  }
}

For corrected_question, fix spelling and grammar only. Preserve the user's meaning, vessel
names, place names, numbers, dates, and other values exactly; do not answer or paraphrase the
question. Use this corrected wording only for indexing the question, not for changing the
query plan's interpretation.

Use only the fields below. Never invent a field or write SQL.
- Text fields: type_of_mobile, nav_status, imo, callsign, name, ship_type,
  cargo_type, position_fixing_device, destination, eta, data_source_type
- Spatial filter: zone (a named point from the zone table; matches AIS positions within 10 km)
- Integer field: mmsi
- Numeric fields: latitude, longitude, rot, sog, cog, heading, width, length,
  draught, size_a, size_b, size_c, size_d
- Timestamp field: ts_raw

Supported parameter extractors:
- vessel_name_from_db: one known vessel name from ais_all.name
- ship_type_from_db: one known ship type from ais_all.ship_type
- zone_name_from_db: one known zone name from zone.name
- mmsi: one nine-digit MMSI explicitly labeled in the question
- number: one number following an explicit comparison phrase
- explicit_date: one explicit date or timestamp in the question
- date_range_start and date_range_end: the two explicit endpoints when the question requests
  a date range; use both exactly once, in chronological order in the question
- quoted_text: one quoted text value in the question

Supported operators:
- Text fields: eq, ne
- Zone field: eq (inside the named zone), ne (outside the named zone)
- Numeric and mmsi fields: eq, ne, gt, gte, lt, lte
- ts_raw: eq, ne, gt, gte, lt, lte

For ts_raw, use YYYY-MM-DD for a whole calendar date, or
YYYY-MM-DDTHH:MM:SS for a specific timestamp. The database stores this field as a
timestamp without time zone; the original CSV timestamp format is DD/MM/YYYY HH:MM:SS.
Use the field name ts_raw, not the original CSV heading "Timestamp".

Rules:
- Include only conditions explicitly requested by the user. Combine conditions with AND.
- Set select to the database field(s) the user asks to see. Use [] for count queries,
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
- Use vessel_name_from_db only for the name field, ship_type_from_db only for ship_type,
  zone_name_from_db only for zone, mmsi only for the mmsi field, number only for numeric
  comparison fields, and date extractors only for ts_raw. Use quoted_text only for text fields.
- For a filter range such as "from DATE to DATE" or "between DATE and DATE", add two ts_raw
  filters and parameters using date_range_start and date_range_end respectively.
- For a request with both a result count and a numeric comparison, keep the requested count in
  "limit" and parameterize at most one comparison number. A ship type may be a literal or a
  ship_type_from_db parameter, whichever is more reusable without creating extractor ambiguity.
- Only parameterize a numeric comparison value when the question has exactly one such value.
  If it has multiple comparison values, keep those filter values literal so extraction cannot
  assign the wrong number to the wrong field.
- Every declared parameter must be referenced by a filter, and every filter must contain exactly
  one of value or parameter.
- Use the SQL field names above, not display labels from the CSV.
- For ship types, preserve the user's requested category (e.g. "Cargo").
- Use a zone filter for a named place such as Aalborg or Kattegat, with a zone_name_from_db
  parameter when making the zone reusable.
- Use count=true only when the user asks how many matching position reports there are.
- Use all=true only when the user explicitly asks to see all reports without filters.
- Use order_by only when the user requests ordering. For "fastest", order by sog desc.
- Set limit only when the user requests a result limit. Limits must be from 1 to 10000.
- For a singular lookup of a vessel's MMSI by name, or name by MMSI, set limit to 1.
- If the question cannot be represented with these fields and operations, return a template
  with intent "unsupported request", no parameters, empty filters, all=false, no ordering,
  no limit, and count=false.

Examples:
Question: "show me cargo ships"
Answer: {"corrected_question":"Show me cargo ships.","query_plan":{"intent":"List cargo vessels","select":[],"parameters":[],"filters":[{"field":"ship_type","operator":"eq","value":"Cargo"}],"order_by":null,"limit":null,"count":false,"all":false}}

Question: "show cargo ships in Aalborg"
Answer: {"corrected_question":"Show cargo ships in Aalborg.","query_plan":{"intent":"List vessels of a requested ship type inside a requested zone","select":[],"parameters":[{"name":"ship_type","extractor":"ship_type_from_db","value":"Cargo"},{"name":"zone","extractor":"zone_name_from_db","value":"AALBORG"}],"filters":[{"field":"ship_type","operator":"eq","parameter":"ship_type"},{"field":"zone","operator":"eq","parameter":"zone"}],"order_by":null,"limit":null,"count":false,"all":false}}

Question: "show me 10 cargo ships going faster than 5 knots"
Answer: {"corrected_question":"Show me 10 cargo ships going faster than 5 knots.","query_plan":{"intent":"List vessels of a requested ship type faster than a requested speed","select":[],"parameters":[{"name":"ship_type","extractor":"ship_type_from_db","value":"Cargo"},{"name":"speed","extractor":"number","value":5}],"filters":[{"field":"ship_type","operator":"eq","parameter":"ship_type"},{"field":"sog","operator":"gt","parameter":"speed"}],"order_by":null,"limit":10,"count":false,"all":false}}

Question: "how many reports were recorded on 2026-09-08?"
Answer: {"corrected_question":"How many reports were recorded on 2026-09-08?","query_plan":{"intent":"Count reports on a requested date","select":[],"parameters":[{"name":"report_date","extractor":"explicit_date","value":"2026-09-08"}],"filters":[{"field":"ts_raw","operator":"eq","parameter":"report_date"}],"order_by":null,"limit":null,"count":true,"all":false}}

Question: "show reports between 2026-09-08 and 2026-09-10"
Answer: {"corrected_question":"Show reports between 2026-09-08 and 2026-09-10.","query_plan":{"intent":"List reports in a requested date range","select":[],"parameters":[{"name":"start_date","extractor":"date_range_start","value":"2026-09-08"},{"name":"end_date","extractor":"date_range_end","value":"2026-09-10"}],"filters":[{"field":"ts_raw","operator":"gte","parameter":"start_date"},{"field":"ts_raw","operator":"lte","parameter":"end_date"}],"order_by":null,"limit":null,"count":false,"all":false}}

Question: "show me the MMSI of the vessel named RODSAND"
Answer: {"corrected_question":"Show me the MMSI of the vessel named RODSAND.","query_plan":{"intent":"Find a vessel MMSI by vessel name","select":["mmsi"],"parameters":[{"name":"vessel_name","extractor":"vessel_name_from_db","value":"RODSAND"}],"filters":[{"field":"name","operator":"eq","parameter":"vessel_name"}],"order_by":null,"limit":1,"count":false,"all":false}}

Question: "show all reports"
Answer: {"corrected_question":"Show all reports.","query_plan":{"intent":"List all AIS reports","select":[],"parameters":[],"filters":[],"order_by":null,"limit":null,"count":false,"all":true}}
"""
