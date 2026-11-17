"""The two paid APIs, with the HTTP call replaced by a fake."""

import httpx
import pytest

import jev
import llm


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


def test_prompt_llm_raises_on_an_api_error(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_API_KEY", "key")
    monkeypatch.setattr(llm, "http", FakeHttp(429, {"error": "rate limited"}))
    with pytest.raises(RuntimeError, match="429"):
        llm.prompt_llm("question")


def test_strip_code_fences():
    assert llm.strip_code_fences('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert llm.strip_code_fences(' {"a": 1} ') == '{"a": 1}'


# ---- Jev ----

CANDIDATES = {"template_0": "Intent: find an MMSI.", "template_1": "Intent: find a call sign."}


def jev_answers(choice: str) -> dict:
    return {"answers": {"query_template": {"type": "choice", "choice": choice, "confidence": 0.9}}}


def test_jev_returns_the_chosen_template_and_offers_none_as_a_choice(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "key")
    fake = FakeHttp(200, jev_answers("template_1"))
    monkeypatch.setattr(jev, "http", fake)

    assert jev.select_candidate("call sign of KAISA", CANDIDATES, timeout_secs=5) == "template_1"
    criteria = fake.request["json"]["questions"]["query_template"]["criteria"]
    assert set(criteria) == {"template_0", "template_1", "none"}
    assert fake.request["json"]["state"] == "call sign of KAISA"


def test_jev_choosing_none_means_no_template(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "key")
    monkeypatch.setattr(jev, "http", FakeHttp(200, jev_answers("none")))
    assert jev.select_candidate("question", CANDIDATES, timeout_secs=5) is None


def test_jev_errors(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "key")
    monkeypatch.setattr(jev, "http", FakeHttp(200, jev_answers("template_99")))
    with pytest.raises(RuntimeError, match="unknown query template"):
        jev.select_candidate("question", CANDIDATES, timeout_secs=5)

    monkeypatch.setattr(jev, "http", FakeHttp(500, {}))
    with pytest.raises(RuntimeError, match="500"):
        jev.select_candidate("question", CANDIDATES, timeout_secs=5)

    monkeypatch.setenv("TYPESAFE_API_KEY", "")
    with pytest.raises(ValueError, match="TYPESAFE_API_KEY"):
        jev.select_candidate("question", CANDIDATES, timeout_secs=5)
