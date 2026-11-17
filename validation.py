"""LLM validation of newly generated SQL.

One attempt has four steps:
  1. decompose   the question is split into structured parts, to strip noise from it
  2. check SQL   an LLM compares the SQL with the question and may correct it
  3. run         the SQL runs against the database
  4. semantics   an LLM judges whether the returned rows actually answer the question

If step 4 says no, the whole attempt runs again with the failure added to step 1's prompt.
"""

import json
from datetime import datetime

from pydantic import BaseModel

from db import TABLE_METADATA, query_db
from llm import prompt_llm, strip_code_fences

MAX_RETRIES = 3
# The rows are pasted into a prompt, and a wrong query can return a huge result.
MAX_DATA_CHARS = 20_000


class ValidationError(Exception):
    pass


class TimePeriod(BaseModel):
    start: datetime | None = None
    end: datetime | None = None


class DecomposedQuestion(BaseModel):
    ship_name: str | None = None
    ship_type: str | None = None
    sog: float | None = None  # speed over ground in knots
    cog: float | None = None  # course over ground in degrees, 0-360
    area: str | None = None
    timeperiod: TimePeriod | None = None
    context: str  # what the user wants to know, e.g. "heading"
    constraints: str | None = None


class CheckedSql(BaseModel):
    validated_sql: str
    reasoning: str
    error: str | None = None


class SemanticsVerdict(BaseModel):
    nli_label: str  # "entailment", "contradiction" or "neutral"
    reasoning: str


def validate(sql: str, question: str) -> tuple[str, list[dict], int]:
    """Returns the validated SQL, its rows, and how many retries were needed."""
    errors = []
    for retry in range(MAX_RETRIES + 1):
        decomposed = decompose_question(question, errors).model_dump_json(indent=2)

        checked = check_sql(question, decomposed, sql)
        if checked.error:
            raise ValidationError(checked.error)

        rows = query_db(checked.validated_sql)

        label = check_semantics(question, decomposed, checked.validated_sql, rows)
        if label == "entailment":
            return checked.validated_sql, rows, retry
        errors.append(f"Semantic validation failed: {label}")

    raise ValidationError("validation failed after max retries")


def decompose_question(question: str, errors: list[str]) -> DecomposedQuestion:
    instruction = DECOMPOSE_INSTRUCTION
    if errors:
        # Feed errors from previous attempts back in, so a retry can take them into account.
        instruction += (
            "\nA previous attempt failed with the following errors. "
            "Correct the output accordingly:\n- " + "\n- ".join(errors) + "\n"
        )
    reply = prompt_llm(question, instruction)
    return DecomposedQuestion.model_validate_json(strip_code_fences(reply))


def check_sql(question: str, decomposed: str, sql: str) -> CheckedSql:
    instruction = CHECK_SQL_INSTRUCTION.format(
        user_input=question, structured_user_input=decomposed, sql_query=sql, table_metadata=TABLE_METADATA
    )
    reply = prompt_llm(question, instruction)
    checked = CheckedSql.model_validate_json(strip_code_fences(reply))

    # One line, so an unchanged query compares equal to the one that was sent in.
    lines = [line.strip() for line in checked.validated_sql.splitlines()]
    checked.validated_sql = " ".join(line for line in lines if line)
    if not checked.validated_sql:
        raise ValidationError("SQL validation response contained an empty validated_sql")
    return checked


def check_semantics(question: str, decomposed: str, sql: str, rows: list[dict]) -> str:
    """Natural language inference: do the question (premise) and the result (hypothesis) agree?"""
    instruction = SEMANTICS_INSTRUCTION.format(
        user_input=question, structured_user_input=decomposed, table_metadata=TABLE_METADATA,
        sql_data=json.dumps(rows)[:MAX_DATA_CHARS], sql_query=sql,
    )
    reply = prompt_llm(question, instruction)
    label = SemanticsVerdict.model_validate_json(strip_code_fences(reply)).nli_label
    if label not in ("entailment", "contradiction", "neutral"):
        raise ValidationError(f"unknown nli_label '{label}'")
    return label


# ---- The LLM instructions ----

DECOMPOSE_INSTRUCTION = """Decompose the free-text user input into structured parts for a ship-tracking query.

Fields:
- ship_name: name or identifier of a specific ship, or null if not mentioned
- ship_type: type of vessel, e.g. cargo ship, military ship, fishing boat, or null
- sog: speed over ground in knots as a number, or null
- cog: course over ground in degrees (0-360) as a number, or null.
  For a compass direction use its central degree (e.g. southwest = 225)
- area: geographic area the user refers to, kept as the user phrased it, or null
- timeperiod: start and end as ISO 8601 UTC timestamps.
  A date range without times means start = 00:00:00Z of the first day
  and end = 23:59:59Z of the last day.
  Use null for start or end if not given, or null for the whole object
  if no time is mentioned.
- context: what the user wants to know, e.g. "heading", "speed", "list of ships"
- constraints: any other filters the user sets, or null

Rules:
- Never guess. If something is not stated, use null.
- All fields must be present in the JSON object.
- ship_name, ship_type, area, context and constraints must be JSON strings
  or null where permitted. Never return objects or arrays for these fields.
- context must always be a JSON string. Use an empty string only if the
  user's intent cannot be described.
- sog and cog must be JSON numbers or null, never strings.
- timeperiod must be an object with start and end, or null.
- start and end must be ISO 8601 UTC timestamp strings or null.
- If the user uses a comparison (e.g. "faster than 15 knots"), put the
  number in sog and write the comparison as plain text in constraints,
  e.g. "sog greater than 15".
- Do not invent comparisons, filters, dates, or vessel details.
- Respond with exactly one valid JSON object.
- Do not include Markdown fences, explanations, or text outside the JSON.

Output format:
{
  "ship_name": null,
  "ship_type": null,
  "sog": null,
  "cog": null,
  "area": null,
  "timeperiod": null,
  "context": "list of ships",
  "constraints": null
}
"""

# In the two templates below, {name} is filled in and {{ }} is a literal brace.
CHECK_SQL_INSTRUCTION = """Your job is to determine whether the user_input AND the structured_user_input
correspond to the generated SQL query.

The raw user_input:
{user_input}

The structured_user_input:
{structured_user_input}

The SQL query to validate:
{sql_query}

Database metadata describing the semantics of the columns:
{table_metadata}

Rules:
- If the query correctly answers the request, return it unchanged in "validated_sql"
  and set "error" to null.
- If the query is wrong but can be fixed, return the corrected query in "validated_sql",
  and describe what you changed in "reasoning". Set "error" to null.
- If the query cannot be fixed, return the original query in "validated_sql"
  and explain why in "error".
- "validated_sql" must be a non-empty SQL string on a single line, also when the query
  is returned unchanged. Join the lines of a multi-line query with single spaces.
- "reasoning" must always be a plain JSON string.
- "error" must be either a plain JSON string or null.
- All three keys are required.

Return exactly one JSON object with this structure:
{{
    "validated_sql": "SELECT ...",
    "reasoning": "Short explanation.",
    "error": null
}}

Do not include Markdown, code fences, or text outside the JSON object.
"""

SEMANTICS_INSTRUCTION = """The premise is split into different sections.

Your job is to determine whether the hypothesis semantically matches
the premise using the rules of natural language inference.

The premise is the ground truth and consists of:

- user_input: the user's original request.
{user_input}

- structured_user_input: the structured interpretation of the user's request.
{structured_user_input}

- table_metadata: metadata describing the database columns.
{table_metadata}

The hypothesis consists of:

- sql_data: the actual data returned by the database.
{sql_data}

- sql_query: the SQL query used to retrieve the data.
{sql_query}

Determine whether the premise entails, contradicts, or is neutral
toward the hypothesis.

Return exactly one JSON object with this structure:

{{
    "nli_label": "entailment",
    "reasoning": "A short explanation."
}}

Rules:
- nli_label must be exactly one of "entailment", "contradiction", or "neutral".
- reasoning must be a plain JSON string.
- Both fields are required.
- Do not return objects, arrays, or null for either field.
- Do not include Markdown, code fences, or text outside the JSON object.
"""
