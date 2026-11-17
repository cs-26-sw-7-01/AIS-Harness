"""The validation loop, with the LLM and the database replaced by fakes."""

import json

import pytest

import validation

SQL = "SELECT callsign FROM ais_all WHERE name = 'KAISA'"
ROWS = [{"callsign": "V2RG8"}]


def fake_llm(monkeypatch, checked_sql: str, labels: list[str], error: str | None = None) -> list[str]:
    """Answers the three validation prompts. `labels` are the semantics verdicts, one per attempt.

    Returns the list of instructions the fake LLM was given, for the test to inspect.
    """
    instructions = []

    def prompt_llm(prompt: str, instruction: str) -> str:
        instructions.append(instruction)
        if instruction.startswith("Decompose"):
            return json.dumps({"ship_name": "KAISA", "context": "call sign"})
        if "validated_sql" in instruction:
            return json.dumps({"validated_sql": checked_sql, "reasoning": "ok", "error": error})
        return json.dumps({"nli_label": labels.pop(0), "reasoning": "because"})

    monkeypatch.setattr(validation, "prompt_llm", prompt_llm)
    monkeypatch.setattr(validation, "query_db", lambda sql: ROWS)
    return instructions


def test_sql_that_passes_is_returned_with_its_rows(monkeypatch):
    fake_llm(monkeypatch, SQL, ["entailment"])
    assert validation.validate(SQL, "call sign of KAISA") == (SQL, ROWS, 0)


def test_the_llm_may_correct_the_sql_and_it_is_joined_to_one_line(monkeypatch):
    fake_llm(monkeypatch, "SELECT DISTINCT callsign\n  FROM ais_all\n  WHERE name = 'KAISA'", ["entailment"])
    sql, _, _ = validation.validate(SQL, "call sign of KAISA")
    assert sql == "SELECT DISTINCT callsign FROM ais_all WHERE name = 'KAISA'"


def test_a_failed_semantics_check_retries_and_tells_the_next_attempt_why(monkeypatch):
    instructions = fake_llm(monkeypatch, SQL, ["contradiction", "entailment"])

    assert validation.validate(SQL, "call sign of KAISA") == (SQL, ROWS, 1)
    second_decompose = instructions[3]
    assert "Semantic validation failed: contradiction" in second_decompose


def test_validation_gives_up_after_the_maximum_number_of_retries(monkeypatch):
    fake_llm(monkeypatch, SQL, ["neutral"] * 4)
    with pytest.raises(validation.ValidationError, match="max retries"):
        validation.validate(SQL, "call sign of KAISA")


def test_sql_the_llm_cannot_fix_fails(monkeypatch):
    fake_llm(monkeypatch, SQL, [], error="the table has no such column")
    with pytest.raises(validation.ValidationError, match="no such column"):
        validation.validate(SQL, "call sign of KAISA")
