"""LLM validation of newly generated SQL.

One attempt has four steps:
  1. decompose   the question is split into structured parts, to strip noise from it
  2. check SQL   an LLM checks that the SQL answers the question (it may not rewrite it)
  3. run         the SQL runs against the database
  4. semantics   an LLM judges whether the returned rows actually answer the question

If any step fails, its error is collected and the plan (or direct SQL) is generated again
with all errors so far, through the `regenerate` callback from pipeline.py. That keeps this
file free of plan code. After MAX_RETRIES retries it gives up.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from pydantic import BaseModel

from src.core.db import TABLE_METADATA, query_db
from src.core.llm import prompt_llm, strip_code_fences

import logging

logger = logging.getLogger(__name__)

MAX_RETRIES = 1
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
    nli_label: Literal["entailment", "contradiction", "neutral"]
    reasoning: str


@dataclass
class ValidationResult:
    sql: str
    rows: list[dict]
    retries: int
    # The template and corrected question of the attempt that produced `sql`. After a retry
    # that is the regenerated template, and that one is what gets stored in the cache.
    template: object
    corrected_question: str
    errors: list[str]


def validate(
    sql: str,
    question: str,
    template: object,
    corrected_question: str,
    regenerate: Callable[[list[str]], tuple[str, object, str]],
) -> ValidationResult:
    """Validates the SQL, regenerating it after each failed attempt.

    `regenerate(errors)` generates a new template with the errors so far and returns
    (sql, template, corrected_question).
    """
    errors: list[str] = []
    retries = 0
    while True:
        attempt = retries + 1
        logger.info("Validation attempt %d", attempt)
        try:
            rows = validate_attempt(sql, question, errors)
            logger.info("Validation succeeded on attempt %d (retries=%d)", attempt, retries)
            return ValidationResult(sql, rows, retries, template, corrected_question, errors)
        except Exception as error:
            # Every failure counts: an LLM error, a bad reply, a database error or a verdict.
            logger.warning("Validation attempt %d failed: %s", attempt, error)
            errors.append(str(error))
            retries += 1

        # Go back to generation. A failed regeneration also counts as a retry.
        while True:
            if retries > MAX_RETRIES:
                logger.error("Validation failed after %d retries", retries)
                raise ValidationError("validation failed after max retries: " + "; ".join(errors))
            try:
                sql, template, corrected_question = regenerate(list(errors))
                logger.info("New sql generated from validate: %s | template: %s", sql, template)
                break
            except Exception as error:
                logger.error("Validation retry %d failed generating new SQL: %s", retries, error)
                errors.append(f"plan regeneration failed: {error}")
                retries += 1


def validate_attempt(sql: str, question: str, errors: list[str]) -> list[dict]:
    """One attempt. Returns the rows, or raises with the reason the attempt failed."""
    decomposed = decompose_question(question, errors).model_dump_json(indent=2)

    problem = check_sql(question, decomposed, sql)
    if problem is not None:
        raise ValidationError(problem)

    rows = query_db(sql)

    verdict = check_semantics(question, decomposed, sql, rows)
    if verdict.nli_label != "entailment":
        logger.error("NLI label: %s", verdict.nli_label)
        # The reasoning tells the next generation what was wrong.
        raise ValidationError(f"semantic validation failed: {verdict.nli_label.capitalize()}: {verdict.reasoning}")
    return rows


def decompose_question(question: str, errors: list[str]) -> DecomposedQuestion:
    instruction = DECOMPOSE_INSTRUCTION
    logger.info("Decomposing user question")
    if errors:
        # Feed errors from previous attempts back in, so a retry can take them into account.
        instruction += (
            "\nA previous attempt failed with the following errors. "
            "Correct the output accordingly:\n- " + "\n- ".join(errors) + "\n"
        )
    reply = prompt_llm(question, instruction, purpose="decompose_question")
    return DecomposedQuestion.model_validate_json(strip_code_fences(reply))


def check_sql(question: str, decomposed: str, sql: str) -> str | None:
    """Returns what is wrong with the SQL, or None if it answers the question.

    The validator may only judge the SQL. If it returns different SQL anyway, that counts as
    an error: the SQL must come from the template, or the stored template would not match it.
    """
    logger.info("Checking SQL")
    instruction = CHECK_SQL_INSTRUCTION.format(
        user_input=question, structured_user_input=decomposed, sql_query=sql, table_metadata=TABLE_METADATA
    )
    reply = prompt_llm(question, instruction, purpose="validate_sql")
    checked = CheckedSql.model_validate_json(strip_code_fences(reply))

    validated_sql = one_line(checked.validated_sql)
    if not validated_sql:
        logger.error("SQL does not answer question correctly")
        raise ValidationError("SQL validation response contained an empty validated_sql")
    if checked.error is None and validated_sql != one_line(sql):
        return f"SQL validator attempted to rewrite the query: {checked.reasoning}"
    return checked.error


def one_line(sql: str) -> str:
    """The SQL on one line, so a query returned unchanged compares equal to the one sent in."""
    lines = [line.strip() for line in sql.splitlines()]
    return " ".join(line for line in lines if line)


def check_semantics(question: str, decomposed: str, sql: str, rows: list[dict]) -> SemanticsVerdict:
    """Natural language inference: do the question (premise) and the result (hypothesis) agree?"""
    instruction = SEMANTICS_INSTRUCTION.format(
        user_input=question, structured_user_input=decomposed, table_metadata=TABLE_METADATA,
        sql_data=json.dumps(rows, default=str)[:MAX_DATA_CHARS], sql_query=sql,
    )
    reply = prompt_llm(question, instruction, purpose="validate_semantics")
    return SemanticsVerdict.model_validate_json(strip_code_fences(reply))


# ---- The LLM instructions ----

DECOMPOSE_INSTRUCTION = """
Decompose the free-text user input into structured parts for a ship-tracking query.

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
CHECK_SQL_INSTRUCTION = """
Your job is to determine whether the user_input AND the structured_user_input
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
- If the query correctly answers the request, return the original query unchanged in
  "validated_sql" and set "error" to null.
- Determine whether the request is for one specific vessel or for a set of vessels. Check that the SQL's scope matches that intent: it must not use a row limit or other restriction that would exclude requested vessels, and it must not broaden a request for one specific vessel into an unrelated set.
- Do not assume that a query returns multiple rows just because it has no LIMIT, or that it returns one vessel per row. SQL structure alone cannot establish the actual result count.
- If the request is ambiguous about the number of vessels, do not treat singular/plural wording alone as an exact count requirement.
- If the query is wrong or cannot answer the request, return the original query unchanged
  in "validated_sql", set "error" to a concise description of the problem, and explain it
  in "reasoning". Do not rewrite, repair, or suggest replacement SQL.
- "validated_sql" must be the exact SQL query supplied above, represented on one line.
- "reasoning" must always be a plain JSON string.
- "error" must be either a plain JSON string or null.
- All three keys are required.

Return exactly one JSON object with this structure:
{{
    "validated_sql": "{sql_query}",
    "reasoning": "Short explanation.",
    "error": null
}}

Do not include Markdown, code fences, or text outside the JSON object.
"""

SEMANTICS_INSTRUCTION = """
The premise is split into different sections.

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
- Determine whether the user requests one vessel or multiple vessels. Compare that request with the returned rows: flag results that contain too many vessels for a single-vessel request, or that are improperly limited when the user requests multiple vessels. Do not treat singular/plural wording alone as an exact row-count requirement when the question's intent is ambiguous.
- reasoning must be a plain JSON string.
- Both fields are required.
- Do not return objects, arrays, or null for either field.
- Do not include Markdown, code fences, or text outside the JSON object.
"""
