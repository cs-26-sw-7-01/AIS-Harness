"""Direct SQL templates. The LLM is a fake."""

import json

import pytest
from pydantic import ValidationError

import src.sql_generation.direct as direct
from src.sql_generation.direct import DirectTemplate, check_read_only_select
from src.sql_generation.plan import PlanError


def template(sql: str, parameters: list | None = None) -> DirectTemplate:
    return DirectTemplate.model_validate({"intent": "test intent", "sql": sql, "parameters": parameters or []})


def test_generate_sql_parses_the_reply_and_the_template_passes_its_check(monkeypatch):
    reply = {"corrected_question": "Show me 10 cargo ships.", "query_template": {
        "intent": "List ships of a type",
        "sql": "SELECT * FROM ais_all WHERE ship_type = {{ship_type}} LIMIT 10",
        "parameters": [{"name": "ship_type", "extractor": "ship_type_from_db", "value": "Cargo"}]}}
    instructions = []

    def fake_llm(prompt, instruction, **_):
        instructions.append(instruction)
        return f"```json\n{json.dumps(reply)}\n```"

    monkeypatch.setattr(direct, "prompt_llm", fake_llm)
    generated, corrected_question = direct.generate_sql("show me 10 cargo ships")
    direct.generate_sql("show me 10 cargo ships", ["bad"])

    assert corrected_question == "Show me 10 cargo ships."
    assert len(generated.parameters) == 1
    generated.check()
    assert instructions[0] == direct.INSTRUCTION
    assert "\nDatabase schema:\n" in direct.INSTRUCTION
    assert instructions[1].endswith("Generate a new query template that addresses them:\n- bad")


def test_generate_sql_retries_once_for_malformed_json(monkeypatch):
    reply = {
        "corrected_question": "Show cargo ships.",
        "query_template": {"intent": "List cargo ships", "sql": "SELECT * FROM ais_all", "parameters": []},
    }
    instructions = []
    responses = iter(["The question asks for cargo ships.\n" + json.dumps(reply), json.dumps(reply)])

    def fake_llm(prompt, instruction, **kwargs):
        instructions.append((instruction, kwargs["purpose"]))
        return next(responses)

    monkeypatch.setattr(direct, "prompt_llm", fake_llm)
    generated, corrected_question = direct.generate_sql("show cargo ships")

    assert generated.sql == "SELECT * FROM ais_all"
    assert corrected_question == "Show cargo ships."
    assert len(instructions) == 2
    assert instructions[0] == (direct.INSTRUCTION, "generate_sql")
    assert instructions[1][0].startswith(direct.INSTRUCTION)
    assert "previous response was malformed JSON" in instructions[1][0]
    assert instructions[1][1] == "generate_sql"


def test_generate_sql_does_not_retry_schema_validation_failures(monkeypatch):
    calls = []

    def fake_llm(prompt, instruction, **kwargs):
        calls.append(kwargs["purpose"])
        return '{"corrected_question":"x"}'

    monkeypatch.setattr(direct, "prompt_llm", fake_llm)
    with pytest.raises(ValidationError):
        direct.generate_sql("question")

    assert calls == ["generate_sql"]


def test_generate_sql_stops_after_one_malformed_json_retry(monkeypatch):
    calls = []

    def fake_llm(prompt, instruction, **kwargs):
        calls.append(kwargs["purpose"])
        return "not JSON"

    monkeypatch.setattr(direct, "prompt_llm", fake_llm)
    with pytest.raises(ValidationError):
        direct.generate_sql("question")

    assert calls == ["generate_sql", "generate_sql"]


def test_unknown_keys_in_the_reply_are_rejected():
    with pytest.raises(ValidationError):
        direct.GeneratedSql.model_validate_json(
            '{"corrected_question":"x","query_template":{"intent":"i","sql":"SELECT 1 FROM ais_all","corrected_question":"x"}}'
        )


def test_substitutes_typed_and_escaped_literals():
    sql_template = template(
        "SELECT * FROM ais_all WHERE name = {{vessel}} AND sog > {{speed}} AND mmsi = {{id}}",
        [{"name": "vessel", "extractor": "vessel_name_from_db"},
         {"name": "speed", "extractor": "number"},
         {"name": "id", "extractor": "mmsi"}],
    )
    assert sql_template.to_sql({"vessel": "O'BRIEN", "speed": 12.5, "id": 219012345}) == \
        "SELECT * FROM ais_all WHERE name = 'O''BRIEN' AND sog > 12.5 AND mmsi = 219012345"
    # A number slot never accepts text, so a value can not inject SQL.
    with pytest.raises(PlanError):
        sql_template.to_sql({"vessel": "x", "speed": "1; DROP TABLE ais_all", "id": 1})
    with pytest.raises(PlanError, match="unresolved parameter"):
        sql_template.to_sql({"vessel": "x"})


@pytest.mark.parametrize("sql", [
    "SELECT COUNT(*) FROM ais_all",
    "SELECT v.name FROM public.vessels v",
    "WITH recent AS (SELECT * FROM ais_all) SELECT mmsi FROM recent",
    "SELECT * FROM ais_all WHERE EXISTS (SELECT 1 FROM zone z WHERE z.name = 'x')",
])
def test_read_only_check_accepts_selects_over_known_tables(sql):
    check_read_only_select(sql)


@pytest.mark.parametrize("sql", [
    "DELETE FROM ais_all",
    "UPDATE ais_all SET sog = 0",
    "DROP TABLE ais_all",
    "SELECT 1 FROM ais_all; DELETE FROM ais_all",
    "SELECT * INTO copy FROM ais_all",
    "SELECT * FROM ais_all FOR UPDATE",
    "SELECT pg_sleep(10) FROM ais_all",
    "SELECT current_setting('x') FROM ais_all",
    "SELECT * FROM pg_catalog.pg_user",
    "SELECT * FROM users",
    "SELECT * FROM other.ais_all",
    "SELECT * FROM generate_series(1, 3)",
    "SELECT 1",
    "WITH gone AS (DELETE FROM ais_all RETURNING *) SELECT * FROM gone",
    "not sql",
])
def test_read_only_check_rejects_writes_and_unsafe_sql(sql):
    with pytest.raises(PlanError):
        check_read_only_select(sql)


@pytest.mark.parametrize("sql, parameters, message", [
    ("SELECT * FROM ais_all WHERE name = {{vessel}}", [], "undeclared"),
    ("SELECT * FROM ais_all", [{"name": "vessel", "extractor": "vessel_name_from_db"}], "not used"),
    ("SELECT * FROM ais_all WHERE name = '{{vessel}}'", [{"name": "vessel", "extractor": "vessel_name_from_db"}], "quoted"),
    ("SELECT * FROM ais_all WHERE name = {{vessel", [{"name": "vessel", "extractor": "vessel_name_from_db"}], "unclosed"),
    ("SELECT * FROM ais_all WHERE name = {{a b}}", [], "invalid placeholder"),
    ("SELECT * FROM ais_all LIMIT {{n}}", [{"name": "n", "extractor": "number"}], "comparison"),
    ("SELECT * FROM ais_all WHERE name = {{a}} OR name = {{b}}",
     [{"name": "a", "extractor": "vessel_name_from_db"}, {"name": "b", "extractor": "vessel_name_from_db"}], "at most one"),
    ("SELECT * FROM ais_all WHERE EXISTS (SELECT 1 FROM zone z WHERE z.name = 'AALBORG')", [], "zone_name_from_db"),
    ("DELETE FROM ais_all WHERE name = {{vessel}}", [{"name": "vessel", "extractor": "vessel_name_from_db"}], "only a single SELECT"),
])
def test_check_rejects_inconsistent_templates(sql, parameters, message):
    with pytest.raises(PlanError, match=message):
        template(sql, parameters).check()


def test_a_zone_parameter_is_accepted():
    template(
        "SELECT * FROM ais_all a WHERE EXISTS (SELECT 1 FROM zone z WHERE z.name = {{zone}})",
        [{"name": "zone", "extractor": "zone_name_from_db"}],
    ).check()


def test_reports_comparison_operators_from_either_side():
    sql_template = template(
        "SELECT * FROM ais_all WHERE sog > {{speed}} OR {{speed}} > cog OR name = {{vessel}} OR name IN ({{vessel}})",
        [{"name": "speed", "extractor": "number"}, {"name": "vessel", "extractor": "vessel_name_from_db"}],
    )
    assert sql_template.operators_for("speed") == ["gt", "lt"]
    assert sql_template.operators_for("vessel") == ["eq", "eq"]
    assert sql_template.literal_zone_names() == []


def test_reusable_template_drops_values_and_describes_selection():
    sql_template = template(
        "SELECT name, mmsi FROM ais_all WHERE name = {{vessel}}",
        [{"name": "vessel", "extractor": "vessel_name_from_db", "value": "RODSAND"}],
    )
    reusable = sql_template.reusable_template()
    assert reusable.parameters[0].value is None
    assert "RODSAND" not in reusable.model_dump_json()
    assert sql_template.parameters[0].value == "RODSAND"
    assert reusable.describe_for_jev() == \
        "SQL: SELECT name, mmsi FROM ais_all WHERE name = {{vessel}}; parameters: [{{vessel}}: vessel_name_from_db]"
