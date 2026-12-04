"""Direct SQL generation: the LLM writes the SQL itself instead of a query plan.

Everything around it is shared with plan.py: the same parameter extractors, the same
resolver for fresh and cached templates, the same validation loop and the same cache.
Only the template differs: SQL text with {{name}} placeholders instead of building blocks.

Because the LLM writes the SQL, it is checked before it runs: it must be one read-only
SELECT over the AIS relations (parsed with sqlglot), and a value can only enter the SQL
through a placeholder, as a correctly quoted literal.
"""

import json
from collections.abc import Sequence
from typing import Any

import sqlglot
from pydantic import BaseModel
from sqlglot import exp

from src.core.db import TABLE_METADATA
from src.core.llm import prompt_llm, strip_code_fences
from src.sql_generation.plan import STRICT, Parameter, PlanError

import logging

logger = logging.getLogger(__name__)

ALLOWED_RELATIONS = {"ais_all", "zone", "vessels"}
FORBIDDEN_FUNCTION_PREFIXES = (
    "pg_", "lo_", "dblink", "query_to_", "table_to_", "cursor_to_", "schema_to_", "database_to_",
)
FORBIDDEN_FUNCTIONS = {"set_config", "current_setting", "nextval", "setval", "currval"}

# Placeholder operators, longest first so ">=" is not read as ">".
COMPARISONS = {">=": "gte", "<=": "lte", "<>": "ne", "!=": "ne", "=": "eq", ">": "gt", "<": "lt"}
# "{{speed}} > cog" means "cog < {{speed}}".
FLIPPED = {"gt": "lt", "gte": "lte", "lt": "gt", "lte": "gte", "eq": "eq", "ne": "ne"}


class DirectTemplate(BaseModel):
    model_config = STRICT
    intent: str
    sql: str
    parameters: list[Parameter] = []

    # ---- The template interface (shared with plan.QueryPlan) ----

    def check(self) -> None:
        """Rejects an inconsistent or unsafe template, before any value is extracted."""
        if not self.intent.strip():
            raise PlanError("query template must include a non-empty intent")
        names = set()
        extractors = set()
        for parameter in self.parameters:
            if parameter.extractor in ("vessel_names_from_db", "ship_types_from_db"):
                raise PlanError("list extractors are supported only in query plans")
            if parameter.name in names:
                raise PlanError(f"query template defines parameter '{parameter.name}' more than once")
            if parameter.extractor in extractors:
                raise PlanError(f"query template can define at most one '{parameter.extractor}' parameter")
            names.add(parameter.name)
            extractors.add(parameter.extractor)

        used = placeholders(self.sql)
        for name, start, end in used:
            parameter = self.parameter(name)
            if parameter.extractor == "number" and comparison_at(self.sql, start, end) is None:
                raise PlanError(f"number parameter '{name}' must be used directly in a comparison")
        used_names = {name for name, _, _ in used}
        for parameter in self.parameters:
            if parameter.name not in used_names:
                raise PlanError(f"query parameter '{parameter.name}' is not used in the SQL")

        relations = check_read_only_select(self.substitute(self.sample_values()))
        # A fixed zone name could not be checked against the question when the template is reused.
        if "zone" in relations and "zone_name_from_db" not in extractors:
            raise PlanError("zone conditions must use a zone_name_from_db parameter")

    def operators_for(self, name: str) -> list[str]:
        """The operator beside each use of the placeholder, or "eq" where there is none."""
        operators = []
        for placeholder, start, end in placeholders(self.sql):
            if placeholder == name:
                operators.append(comparison_at(self.sql, start, end) or "eq")
        return operators

    def literal_zone_names(self) -> list[str]:
        """check() requires zone parameters, so a direct template has no fixed zone names."""
        return []

    def to_sql(self, values: dict[str, Any], canonical_zones: dict[str, str] | None = None) -> str:
        """The SQL with the resolved values filled in. `canonical_zones` is unused (see above)."""
        return self.substitute(values)

    def reusable_template(self) -> "DirectTemplate":
        """The template without this question's parameter values, as it is stored in Qdrant."""
        template = self.model_copy(deep=True)
        for parameter in template.parameters:
            parameter.value = None
        return template

    def describe_for_jev(self) -> str:
        """A full description of the template for Jev."""
        parameters = ", ".join(f"{{{{{parameter.name}}}}}: {parameter.extractor}" for parameter in self.parameters)
        return f"SQL: {self.sql}; parameters: [{parameters}]"

    # ---- Helpers ----

    def parameter(self, name: str) -> Parameter:
        for parameter in self.parameters:
            if parameter.name == name:
                return parameter
        raise PlanError(f"SQL uses undeclared parameter '{name}'")

    def substitute(self, values: dict[str, Any]) -> str:
        """Replaces every placeholder with its value as a SQL literal."""
        sql = ""
        last = 0
        for name, start, end in placeholders(self.sql):
            parameter = self.parameter(name)
            if name not in values:
                raise PlanError(f"unresolved parameter '{name}'")
            sql += self.sql[last:start] + sql_literal(parameter.extractor, values[name])
            last = end
        return sql + self.sql[last:]

    def sample_values(self) -> dict[str, Any]:
        """Stand-in values, so the SQL can be parsed before the real values are known."""
        return {parameter.name: sample_value(parameter.extractor) for parameter in self.parameters}

def placeholders(sql: str) -> list[tuple[str, int, int]]:
    """Every placeholder in the SQL as (name, start, end), where sql[start:end] is "{{name}}"."""
    found = []
    rest = 0
    while "{{" in sql[rest:]:
        start = sql.index("{{", rest)
        if "}}" not in sql[start:]:
            raise PlanError("SQL contains an unclosed {{ placeholder")
        end = sql.index("}}", start) + 2
        name = sql[start + 2:end - 2].strip()
        if not name or not all(char.isascii() and (char.isalnum() or char == "_") for char in name):
            raise PlanError(f"invalid placeholder '{sql[start:end]}'")
        # The value is quoted when it is inserted, so quotes around it would end the literal.
        if sql[:start].endswith("'") or sql[end:].startswith("'"):
            raise PlanError(f"placeholder {{{{{name}}}}} must not be quoted")
        found.append((name, start, end))
        rest = end
    if "}}" in sql[rest:]:
        raise PlanError("SQL contains an unmatched }} placeholder end")
    return found


def sql_literal(extractor: str, value: Any) -> str:
    """A number slot only takes a number, so a value can never inject SQL."""
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    if extractor in ("mmsi", "number"):
        if not is_number:
            raise PlanError(f"parameter from '{extractor}' must be a number")
        return str(value)
    if not isinstance(value, str):
        raise PlanError(f"parameter from '{extractor}' has an invalid value")
    return "'" + value.replace("'", "''") + "'"


def sample_value(extractor: str) -> Any:
    if extractor == "mmsi":
        return 100_000_000
    if extractor == "number":
        return 0
    if extractor in ("explicit_date", "date_range_start", "date_range_end"):
        return "2026-09-08"
    return "x"


def comparison_at(sql: str, start: int, end: int) -> str | None:
    """The comparison a placeholder takes part in, as `column <op> {{value}}`."""
    before = sql[:start].rstrip()
    for symbol, operator in COMPARISONS.items():
        if before.endswith(symbol):
            return operator
    after = sql[end:].lstrip()
    for symbol, operator in COMPARISONS.items():
        if after.startswith(symbol):
            return FLIPPED[operator]
    return None


def check_read_only_select(sql: str) -> set[str]:
    """Checks that the SQL is one read-only SELECT over the AIS relations.

    Returns the relations it reads. Raises PlanError otherwise.
    """
    try:
        statements = sqlglot.parse(sql, read="postgres")
    except sqlglot.errors.SqlglotError as error:
        raise PlanError(f"SQL does not parse: {error}")
    if len(statements) != 1:
        raise PlanError("SQL must be exactly one statement")
    statement = statements[0]
    if not isinstance(statement, exp.Query):
        raise PlanError("only a single SELECT query is allowed")
    if statement.find(exp.Insert, exp.Update, exp.Delete, exp.Merge):
        raise PlanError("data-modifying queries are not allowed")
    if statement.find(exp.Lock):
        raise PlanError("locking clauses are not allowed")
    if statement.find(exp.Into):
        raise PlanError("SELECT INTO is not allowed")

    ctes = {cte.alias.lower() for cte in statement.find_all(exp.CTE)}
    relations = set()
    for table in statement.find_all(exp.Table):
        name = table.name.lower()
        schema = table.db.lower()
        if not schema and not table.catalog and name in ctes:
            continue
        # A table function such as generate_series(...) has no plain name, so it is refused too.
        plain_name = isinstance(table.this, exp.Identifier) and not table.catalog
        if not plain_name or schema not in ("", "public") or name not in ALLOWED_RELATIONS:
            raise PlanError(f"relation '{table.sql(dialect='postgres')}' is not allowed")
        relations.add(name)

    for function in statement.find_all(exp.Func):
        # Functions sqlglot does not know are Anonymous and keep their own name.
        name = function.name if isinstance(function, exp.Anonymous) else function.sql_name()
        name = name.lower()
        if name in FORBIDDEN_FUNCTIONS or name.startswith(FORBIDDEN_FUNCTION_PREFIXES):
            raise PlanError(f"function '{name}' is not allowed")

    if "ais_all" not in relations and "vessels" not in relations:
        raise PlanError("SQL must read from ais_all or vessels")
    return relations


class GeneratedSql(BaseModel):
    model_config = STRICT
    # The question with spelling fixed. Templates are stored under this cleaner wording.
    corrected_question: str
    query_template: DirectTemplate


def generate_sql(question: str, errors: Sequence[str] = ()) -> tuple[DirectTemplate, str]:
    """A new SQL template and the corrected question. `errors` come from a failed validation attempt."""
    instruction = INSTRUCTION
    if errors:
        instruction += (
            "\n\nThe previous validation attempt failed with these errors. "
            "Generate a new query template that addresses them:\n- " + "\n- ".join(errors)
        )
    reply = prompt_llm(question, instruction, purpose="generate_sql")
    for attempt in range(2):
        content = strip_code_fences(reply)
        try:
            payload = json.loads(content)
        except json.JSONDecodeError:
            if attempt:
                GeneratedSql.model_validate_json(content)
                raise
            reply = prompt_llm(
                question,
                instruction + "\nYour previous response was malformed JSON. Return one complete JSON object only.",
                purpose="generate_sql",
            )
            continue
        generated = GeneratedSql.model_validate(payload)
        break

    logger.info("New generated template: %s", generated.query_template)
    
    return generated.query_template, generated.corrected_question.strip()


# Only the output contract and the question conventions shared with plan.py are fixed here.
# How the SQL is written is left to the LLM, since that is what direct mode measures.
RULES = """
Write a PostgreSQL query that answers a question about AIS vessel reports, as a reusable
template. Return ONLY JSON matching:
{
  "corrected_question": "the user's question with spelling and grammar corrected",
  "query_template": {
    "intent": "short description of the requested result and filters",
    "sql": "one read-only PostgreSQL query with {{parameter_name}} placeholders",
    "parameters": [{"name": "...", "extractor": "...", "value": ...}]
  }
}

For corrected_question, fix spelling and grammar only. Preserve the user's meaning, vessel
names, place names, numbers, dates, and other values exactly; do not answer or paraphrase the
question.

The query must be a single read-only SELECT (CTEs are fine) over the relations described in the
database schema below.

Interpreting the question:
- Apply only the conditions the user explicitly asks for.
- Preserve vessel-type qualifiers alongside names or identifiers. "The passenger vessel X"
  requires name=X AND ship_type='Passenger'; "the cargo ship X" also needs ship_type='Cargo'.
  Names can be shared by vessels of different types; keep every requested constraint.
- "Which vessel has IMO ..." or "which ship has call sign ..." asks for the vessel name,
  not every column. Select name and filter on the requested identifier.
- Use vessels for static vessel attributes, vessel lists and vessel counts without report
  time/history constraints. It contains one representative static record per MMSI and
  normalizes unknown static text values to NULL. Use ais_all for positions, speed, dates,
  voyage fields (including draught, destination and ETA), report counts/history and mixed
  static/report queries. Do not remove requested report constraints to use vessels.
- Return the fields the user asks for; when the user asks to list reports without naming fields,
  return whole reports, and when the user asks how many reports match, return the count.
- Order results only when the user asks for an ordering; "fastest" means highest sog first.
- For queries over vessels, limit results only when the user explicitly asks for a number
  of results. Names, call signs and IMO numbers can match multiple MMSIs: return every
  matching vessel, even for singular wording. Do not use LIMIT 1 or DISTINCT to hide matches.
- For queries over ais_all, use a requested result limit, or one row for a singular lookup
  of one vessel's representative value.
- A question about one vessel at a time given to the minute means the newest report within
  that minute.
- A named place such as Aalborg or Kattegat is a zone; "in" or "near" it means within the zone's
  distance described in the schema, and "outside" means not within it.
- If the question cannot be answered from these relations, return intent "unsupported request",
  no parameters and a query that returns no rows.

Parameters: values that come from the question are placeholders, so the template can be reused
for similar questions with other values. Supported extractors:
- vessel_name_from_db: one known vessel name (vessels.name)
- ship_type_from_db: one known ship type (vessels.ship_type)
- cargo_type_from_db: one known cargo type (vessels.cargo_type)
- type_of_mobile_from_db: one known AIS transponder class (vessels.type_of_mobile)
- position_fixing_device_from_db: one known device (vessels.position_fixing_device)
- zone_name_from_db: one known zone name (zone.name)
- mmsi: one nine-digit MMSI explicitly labeled in the question
- callsign: one radio call sign explicitly labeled in the question, written in upper case
- imo: one seven-digit IMO number explicitly labeled in the question; the value is the seven
  digits as a string, without an "IMO" prefix
- number: one number following an explicit comparison phrase, compared with a column
- explicit_date: one explicit date or timestamp in the question
- date_range_start and date_range_end: the two explicit endpoints of a requested date range

Placeholder rules:
- Write each placeholder as {{parameter_name}} without quotes; the value is inserted as a
  correctly quoted SQL literal (dates as text, so cast them if needed). Never use a placeholder
  for an identifier, operator, keyword or LIMIT.
- Every declared parameter must appear in the SQL, and every placeholder must be declared.
- Use at most one parameter per extractor; keep any extra values of that kind as SQL literals.
- Use the matching *_from_db extractor for name, ship_type, cargo_type, type_of_mobile,
  position_fixing_device and zone values. These values must match the database catalog.
- A number parameter must be compared directly with a column (=, <>, >, >=, <, <=).
- A place must always be a zone_name_from_db parameter, never a fixed literal.
- Set "value" to the value from this question. Dates use YYYY-MM-DD for a whole date,
  YYYY-MM-DDTHH:MM for a time given to the minute, or YYYY-MM-DDTHH:MM:SS only when the
  question gives seconds.

Example of the output format:
Question: "show me the MMSI of the vessel named RODSAND"
Answer: {"corrected_question":"Show me the MMSI of the vessel named RODSAND.","query_template":{"intent":"Find a vessel MMSI by vessel name","sql":"SELECT mmsi FROM ais_all WHERE name = {{vessel_name}} LIMIT 1","parameters":[{"name":"vessel_name","extractor":"vessel_name_from_db","value":"RODSAND"}]}}
"""

INSTRUCTION = f"{RULES}\nDatabase schema:\n{TABLE_METADATA}"
