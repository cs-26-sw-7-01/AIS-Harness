"""The two paid APIs, with the HTTP call replaced by a fake."""

import json

import httpx
import pytest

import src.core.jev as jev
import src.core.llm as llm
from benchmark.report import QueryReport, current_report


class FakeHttp:
    """Stands in for the httpx client: remembers the request and returns a canned response."""

    def __init__(self, status: int, body: dict):
        self.response = httpx.Response(status, json=body)
        self.request = {}

    def post(self, url, **request):
        self.request = {"url": url, **request}
        return self.response


# ---- LLM ----

def test_llm_settings_default_to_groq_and_its_model(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "")
    monkeypatch.setenv("LLM_MODEL", "  ")
    monkeypatch.setenv("LLM_API_KEY", "key")
    assert llm.llm_settings() == ("https://api.groq.com/openai/v1/chat/completions", "openai/gpt-oss-20b", "key")


def test_llm_settings_reject_an_unknown_provider_and_a_missing_key(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    with pytest.raises(ValueError, match="LLM_API_KEY"):
        llm.llm_settings()
    monkeypatch.setenv("LLM_PROVIDER", "ollama")  # runs locally, needs no key
    assert llm.llm_settings()[2] == ""
    monkeypatch.setenv("LLM_PROVIDER", "skynet")
    with pytest.raises(ValueError, match="Unknown LLM_PROVIDER"):
        llm.llm_settings()


def test_claude_is_called_through_its_openai_compatible_endpoint(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "Claude")
    monkeypatch.setenv("LLM_MODEL", "")
    monkeypatch.setenv("LLM_API_KEY", "key")
    assert llm.llm_settings() == ("https://api.anthropic.com/v1/chat/completions", "claude-sonnet-5-5", "key")


def test_prompt_llm_sends_the_instruction_as_system_message(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_MODEL", "some-model")
    monkeypatch.setenv("LLM_API_KEY", "key")
    fake = FakeHttp(200, {"choices": [{"message": {"role": "assistant", "content": "hello"}}]})
    monkeypatch.setattr(llm, "http", fake)

    assert llm.prompt_llm("question", "instruction") == "hello"
    assert fake.request["json"] == {"model": "some-model", "messages": [
        {"role": "system", "content": "instruction"}, {"role": "user", "content": "question"}]}
    assert fake.request["headers"] == {"Authorization": "Bearer key"}
    assert fake.request["timeout"] == 120

    llm.prompt_llm("question", timeout=20)
    assert fake.request["timeout"] == 20


def test_every_llm_call_is_recorded_in_the_current_report(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_API_KEY", "key")
    reply = {"choices": [{"message": {"role": "assistant", "content": "hello"}}],
             "usage": {"prompt_tokens": 12, "completion_tokens": 3}}
    report = QueryReport(question="q")
    token = current_report.set(report)
    try:
        with report.stage("plan_generation"):
            monkeypatch.setattr(llm, "http", FakeHttp(200, reply))
            llm.prompt_llm("question", purpose="generate_plan")
            monkeypatch.setattr(llm, "http", FakeHttp(500, {}))
            with pytest.raises(RuntimeError):
                llm.prompt_llm("question", purpose="generate_plan")
    finally:
        current_report.reset(token)

    succeeded, failed = report.llm_calls
    assert succeeded == {"purpose": "generate_plan", "stage": "plan_generation", "ms": succeeded["ms"],
                         "ok": True, "input_tokens": 12, "output_tokens": 3}
    assert (failed["ok"], failed["input_tokens"]) == (False, None)

    # Outside a pipeline run there is no report, and recording does nothing.
    monkeypatch.setattr(llm, "http", FakeHttp(200, reply))
    assert llm.prompt_llm("question") == "hello"
    assert len(report.llm_calls) == 2


def test_prompt_llm_rejects_a_reply_without_choices(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_API_KEY", "key")
    monkeypatch.setattr(llm, "http", FakeHttp(200, {"choices": []}))
    with pytest.raises(RuntimeError, match="no choices"):
        llm.prompt_llm("question")


def test_prompt_llm_raises_on_an_api_error(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_API_KEY", "key")
    monkeypatch.setattr(llm, "http", FakeHttp(429, {"error": "rate limited"}))
    with pytest.raises(RuntimeError, match="429"):
        llm.prompt_llm("question")


def test_extract_json():
    assert llm.extract_json('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert llm.extract_json(' {"a": 1} ') == '{"a": 1}'
    # Claude sometimes writes its reasoning before the object.
    assert llm.extract_json('The user asks for one value.\n{"a": 1}') == '{"a": 1}'
    # ... or repeats the object after it.
    assert llm.extract_json('{"a": 1}\n{"a": 1}') == '{"a": 1}'
    # ... or leaves a trailing comma.
    assert json.loads(llm.extract_json('{"a": "x, y",\n}')) == {"a": "x, y"}


# ---- Jev ----

CANDIDATES = {"template_0": "Intent: find an MMSI.", "template_1": "Intent: find a call sign."}


def jev_answers(choice: str, confidence: float = 0.9, probabilities: dict | None = None) -> dict:
    answer = {"type": "choice", "choice": choice, "confidence": confidence,
              "probabilities": {choice: 0.8} if probabilities is None else probabilities}
    return {"model": "jev-1", "answers": {"query_template": answer},
            "usage": {"input_tokens": 100, "output_tokens": 2}}


def test_jev_returns_its_choice_with_confidence_and_usage(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "key")
    fake = FakeHttp(200, jev_answers("template_1"))
    monkeypatch.setattr(jev, "http", fake)

    selection = jev.select_candidate("call sign of KAISA", CANDIDATES, timeout_secs=5)

    assert selection == jev.JevSelection(choice="template_1", confidence=0.9, choice_probability=0.8,
                                         model="jev-1", input_tokens=100, output_tokens=2)
    question = fake.request["json"]["questions"]["query_template"]
    assert set(question["criteria"]) == {"template_0", "template_1", "none"}
    assert question["instructions"] == jev.INSTRUCTIONS
    assert fake.request["json"]["state"] == "call sign of KAISA"
    assert fake.request["timeout"] == 5


def test_jev_choosing_none_means_no_template(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "key")
    monkeypatch.setattr(jev, "http", FakeHttp(200, jev_answers("none")))
    selection = jev.select_candidate("question", CANDIDATES, timeout_secs=5)
    assert (selection.choice, selection.confidence) == (None, 0.9)


def test_the_jev_instruction_explains_the_column_and_literal_rules():
    assert jev.INSTRUCTIONS.startswith("Choose the best matching query template only if")
    assert "vessel length is not a GPS antenna distance" in jev.INSTRUCTIONS
    assert "Literal filter values are fixed" in jev.INSTRUCTIONS


@pytest.mark.parametrize("body, message", [
    (jev_answers("template_99"), "unknown query template"),
    (jev_answers("template_1", confidence=1.5), "confidence outside the range"),
    (jev_answers("template_1", confidence=float("nan")), "confidence outside the range"),
    (jev_answers("template_1", probabilities={"none": 0.2}), "did not return a probability"),
    (jev_answers("template_1", probabilities={"template_1": -0.1}), "choice probability outside"),
    ({"answers": {}}, "did not include the query_template answer"),
    ({"answers": {"query_template": {"type": "text"}}}, "expected 'choice'"),
])
def test_a_malformed_jev_answer_is_an_error(monkeypatch, body, message):
    monkeypatch.setenv("TYPESAFE_API_KEY", "key")
    fake = FakeHttp(200, {})
    fake.response = httpx.Response(200, text=json.dumps(body))  # json.dumps keeps NaN, httpx's json= does not
    monkeypatch.setattr(jev, "http", fake)
    with pytest.raises(RuntimeError, match=message):
        jev.select_candidate("question", CANDIDATES, timeout_secs=5)


def test_jev_errors(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "key")
    monkeypatch.setattr(jev, "http", FakeHttp(500, {}))
    with pytest.raises(RuntimeError, match="500"):
        jev.select_candidate("question", CANDIDATES, timeout_secs=5)

    monkeypatch.setenv("TYPESAFE_API_KEY", "")
    with pytest.raises(ValueError, match="TYPESAFE_API_KEY"):
        jev.select_candidate("question", CANDIDATES, timeout_secs=5)


@pytest.mark.parametrize("candidates, message", [
    ({}, "At least one"),
    ({f"template_{number}": "Intent: x." for number in range(255)}, "At most 254"),
    ({"none": "Intent: x."}, "cannot be 'none'"),
    ({" ": "Intent: x."}, "must be non-empty"),
    ({"template_0": "  "}, "must include a description"),
])
def test_bad_candidates_are_rejected_before_jev_is_called(monkeypatch, candidates, message):
    monkeypatch.setenv("TYPESAFE_API_KEY", "key")
    monkeypatch.setattr(jev, "http", None)  # any HTTP call would crash
    with pytest.raises(ValueError, match=message):
        jev.select_candidate("question", candidates, timeout_secs=5)
