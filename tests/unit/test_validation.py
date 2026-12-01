"""The validation loop, with the LLM, the database and plan regeneration replaced by fakes."""

import json

import pytest

import src.validation.validation as validation

SQL = "SELECT callsign FROM ais_all WHERE name = 'KAISA'"
NEW_SQL = "SELECT callsign FROM ais_all WHERE name = 'KAISA' LIMIT 1"
ROWS = [{"callsign": "V2RG8"}]


def fake_llm(monkeypatch, labels: list[str], checked_sql: str | None = None, error: str | None = None) -> list[str]:
    """Answers the three validation prompts. `labels` are the semantics verdicts, one per attempt.

    The SQL check returns `checked_sql` (by default the SQL it was given) and `error`.
    Returns the list of instructions the fake LLM was given, for the test to inspect.
    """
    instructions = []

    def prompt_llm(prompt: str, instruction: str, **_) -> str:
        instructions.append(instruction)
        if "Decompose the free-text" in instruction:
            return json.dumps({"ship_name": "KAISA", "context": "call sign"})
        if "validated_sql" in instruction:
            sql = instruction.split("The SQL query to validate:\n")[1].split("\n")[0]
            return json.dumps({"validated_sql": checked_sql or sql, "reasoning": "looks off", "error": error})
        return json.dumps({"nli_label": labels.pop(0), "reasoning": "the rows are about another vessel"})

    monkeypatch.setattr(validation, "prompt_llm", prompt_llm)
    monkeypatch.setattr(validation, "query_db", lambda sql, *args, **kwargs: ROWS)
    return instructions


class FakeRegenerate:
    """Stands in for pipeline.py's callback. Records the errors it was given."""

    def __init__(self, failures: int = 0):
        self.calls: list[list[str]] = []
        self.failures = failures

    def __call__(self, errors: list[str]) -> tuple[str, object, str]:
        self.calls.append(errors)
        if len(self.calls) <= self.failures:
            raise RuntimeError("the LLM returned invalid JSON")
        return NEW_SQL, f"template {len(self.calls)}", f"corrected {len(self.calls)}"


def run(regenerate=None) -> validation.ValidationResult:
    return validation.validate(SQL, "call sign of KAISA", "template 0", "corrected 0", regenerate or FakeRegenerate())


def test_sql_that_passes_is_returned_with_its_rows_and_template(monkeypatch):
    fake_llm(monkeypatch, ["entailment"])
    regenerate = FakeRegenerate()

    assert run(regenerate) == validation.ValidationResult(SQL, ROWS, 0, "template 0", "corrected 0", [])
    assert regenerate.calls == []


def test_a_failed_semantics_check_regenerates_with_the_reasoning(monkeypatch):
    instructions = fake_llm(monkeypatch, ["contradiction", "entailment"])
    regenerate = FakeRegenerate()

    result = run(regenerate)

    error = "semantic validation failed: Contradiction: the rows are about another vessel"
    assert result == validation.ValidationResult(NEW_SQL, ROWS, 1, "template 1", "corrected 1", [error])
    assert regenerate.calls == [[error]]
    # The second attempt validates the new SQL and tells decompose why the first one failed.
    assert error in instructions[3]
    assert NEW_SQL in instructions[4]


def test_the_validator_may_not_rewrite_the_sql(monkeypatch):
    fake_llm(monkeypatch, ["entailment"], checked_sql="SELECT DISTINCT callsign FROM ais_all")
    regenerate = FakeRegenerate()

    with pytest.raises(validation.ValidationError, match="max retries"):
        run(regenerate)
    assert regenerate.calls[0] == ["SQL validator attempted to rewrite the query: looks off"]


def test_an_unchanged_query_on_several_lines_counts_as_unchanged(monkeypatch):
    fake_llm(monkeypatch, ["entailment"], checked_sql="SELECT callsign\n  FROM ais_all\n  WHERE name = 'KAISA'")
    assert run().sql == SQL


def test_a_validator_error_goes_back_to_generation(monkeypatch):
    fake_llm(monkeypatch, ["entailment"] * 4, error="the table has no such column")
    regenerate = FakeRegenerate()

    with pytest.raises(validation.ValidationError) as raised:
        run(regenerate)

    assert len(regenerate.calls) == 3
    assert str(raised.value) == "validation failed after max retries: " + "; ".join(["the table has no such column"] * 4)


def test_a_database_error_counts_as_a_failed_attempt(monkeypatch):
    fake_llm(monkeypatch, ["entailment"])
    sqls = []

    def query_db(sql, *args, **kwargs):
        sqls.append(sql)
        if sql == SQL:
            raise RuntimeError("column does not exist")
        return ROWS

    monkeypatch.setattr(validation, "query_db", query_db)
    result = run()

    assert sqls == [SQL, NEW_SQL]
    assert result.retries == 1 and result.sql == NEW_SQL


def test_a_failed_regeneration_counts_as_a_retry(monkeypatch):
    fake_llm(monkeypatch, ["neutral", "entailment"])
    regenerate = FakeRegenerate(failures=1)

    result = run(regenerate)

    assert result.retries == 2
    assert result.template == "template 2"
    assert regenerate.calls[1][-1] == "plan regeneration failed: the LLM returned invalid JSON"


def test_validation_gives_up_after_the_maximum_number_of_retries(monkeypatch):
    fake_llm(monkeypatch, ["neutral"] * 4)
    regenerate = FakeRegenerate()

    with pytest.raises(validation.ValidationError, match="validation failed after max retries: semantic validation failed: Neutral"):
        run(regenerate)
    assert len(regenerate.calls) == validation.MAX_RETRIES


def test_the_sql_check_prompt_forbids_rewriting():
    assert "Do not rewrite, repair, or suggest replacement SQL." in validation.CHECK_SQL_INSTRUCTION
    assert "may correct" not in validation.CHECK_SQL_INSTRUCTION
