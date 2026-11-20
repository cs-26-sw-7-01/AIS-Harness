"""The LLM fallback: request size, reply shape and the evidence checks on every answer."""

import json
import re
from pathlib import Path

import httpx
import pytest
from pydantic import BaseModel

import src.caching.fill_missing as fill_missing
from src.caching.fill_missing import Unresolved
from src.sql_generation.plan import PlanError

RUST_SOURCE = Path("/home/user/rust-ref/crates/q2sql/src/llm/extract_parameters.rs")


class SmallTemplate(BaseModel):
    intent: str = "Find a vessel"
    operator: str = "eq"

    def operators_for(self, name: str) -> list[str]:
        return [self.operator]


def ask(question: str, slots: list[Unresolved], reply, monkeypatch, template=None) -> dict:
    """Runs fill_missing with `reply` (a dict, raw text or an exception) as the LLM's answer."""
    calls = []

    def prompt_llm(prompt, instruction=None, *, purpose="", timeout=120):
        calls.append({"prompt": prompt, "instruction": instruction, "purpose": purpose, "timeout": timeout})
        if isinstance(reply, Exception):
            raise reply
        return json.dumps(reply) if isinstance(reply, dict) else reply

    monkeypatch.setattr(fill_missing, "prompt_llm", prompt_llm)
    try:
        return fill_missing.fill_missing(question, template or SmallTemplate(), {}, slots)
    finally:
        ask.calls = calls


def answer(value, evidence, operator=None) -> dict:
    return {"compatible": True, "parameters": {"slot": {"value": value, "evidence": evidence, "operator": operator}}}


def slot(extractor: str, candidates=()) -> list[Unresolved]:
    return [Unresolved("slot", extractor, list(candidates))]


def test_instruction_is_copied_word_for_word_from_rust():
    if not RUST_SOURCE.exists():
        pytest.skip("Rust reference not available")
    rust = re.search(r'const INSTRUCTION: &str = r#"(.*?)"#;', RUST_SOURCE.read_text(), re.S).group(1)
    assert fill_missing.INSTRUCTION == rust


def test_one_call_with_the_purpose_timeout_and_compact_json(monkeypatch):
    values = ask("ships near Kattegat", slot("zone_name_from_db", ["Kattegat", "Aalborg"]),
                 answer("Kattegat", "Kattegat"), monkeypatch)
    assert values == {"slot": "Kattegat"}
    [call] = ask.calls
    assert call["purpose"] == "extract_parameters"
    assert call["timeout"] == 20
    assert call["instruction"] == fill_missing.INSTRUCTION
    assert json.loads(call["prompt"]) == {
        "question": "ships near Kattegat",
        "template": {"intent": "Find a vessel", "operator": "eq"},
        "resolved": {},
        "unresolved": [{"name": "slot", "extractor": "zone_name_from_db", "candidates": ["Kattegat", "Aalborg"]}],
    }
    assert ", " not in call["prompt"]   # compact, like Rust's serde_json


def test_oversized_request_is_refused_before_calling_the_llm(monkeypatch):
    with pytest.raises(PlanError, match="size limit"):
        ask("x", slot("number"), answer(1, "1"), monkeypatch, SmallTemplate(intent="x" * 16_000))
    assert ask.calls == []


@pytest.mark.parametrize("reply", [
    RuntimeError("provider unavailable"),
    httpx.ReadTimeout("too slow"),
    "not JSON",
    {"compatible": False, "parameters": {}},
    {"compatible": "true", "parameters": {"slot": {"value": "Kattegat", "evidence": "Kattegat"}}},
    {"compatible": True, "parameters": {}},                                                  # missing slot
    {"compatible": True, "parameters": {"slot": {"value": "Kattegat", "evidence": "Kattegat"},
                                        "other": {"value": 1, "evidence": "1"}}},            # extra slot
    {"compatible": True, "parameters": {"slot": {"value": "Kattegat", "evidence": "Kattegat"}}, "limit": 10},
    {"compatible": True, "parameters": {"slot": {"value": "Kattegat", "evidence": "Kattegat", "note": "x"}}},
    {"compatible": True, "parameters": {"slot": {"value": "Kattegat"}}},                     # no evidence
    answer("Copenhagen", "Kattegat"),    # not a candidate
    answer("Kattegat", "Copenhagen"),    # evidence not in the question
    answer("Kattegat", " "),             # empty evidence
    answer(123, "Kattegat"),             # wrong type
])
def test_failed_or_ungrounded_replies_become_plan_errors(monkeypatch, reply):
    with pytest.raises(PlanError):
        ask("ships near Kattegat", slot("zone_name_from_db", ["Kattegat", "Aalborg"]), reply, monkeypatch)
    assert len(ask.calls) == 1


def test_code_fences_around_the_reply_are_allowed(monkeypatch):
    reply = "```json\n" + json.dumps(answer("Kattegat", "Kattegat")) + "\n```"
    assert ask("near Kattegat", slot("zone_name_from_db", ["Kattegat"]), reply, monkeypatch) == {"slot": "Kattegat"}


@pytest.mark.parametrize("extractor, question, value, evidence, operator, expected", [
    # Numbers: the evidence is the number, and the template's operator is kept.
    ("number", "show reports with SOG 12,5", 12.5, "12,5", "eq", 12.5),
    ("number", "SOG 12,5", 12.5, "12,5", "gt", None),
    ("number", "SOG 12,5", 20.0, "12,5", "eq", None),
    ("number", "SOG 12,5", 12.5, "SOG 12,5", "eq", None),
    # MMSI: the evidence is the identifier itself.
    ("mmsi", "find vessel 219012345", 219012345, "219012345", None, 219012345),
    ("mmsi", "find vessel 219012345", 219012346, "219012345", None, None),
    # Call sign and IMO: the evidence normalises to the value.
    ("callsign", "which ship has call sign sldw", "SLDW", "sldw", None, "SLDW"),
    ("callsign", "which ship has call sign sldw", "OWXY2", "sldw", None, None),
    ("callsign", "which ship has call sign OU 1234", "OU 1234", "OU 1234", None, "OU 1234"),
    ("imo", "which vessel is registered as 9548354", "9548354", "9548354", None, "9548354"),
    ("imo", "which vessel is registered as 9548354", "9548355", "9548354", None, None),
    # Dates: a written date is kept exactly; a spelled-out one needs its year.
    ("explicit_date", "reports on September 8, 2026", "2026-09-08", "September 8, 2026", None, "2026-09-08"),
    ("explicit_date", "reports on yesterday", "2026-09-08", "yesterday", None, None),
    ("explicit_date", "reports on 2026-02-30", "2026-09-08", "2026-02-30", None, None),
    ("explicit_date", "reports on 2026-09-09", "2026-09-08", "2026-09-09", None, None),
    ("explicit_date", "at 2026-09-08 25:00", "2026-09-08", "2026-09-08 25:00", None, None),
    ("explicit_date", "from 2026-09-08 to 2026-09-09", "2026-09-08", "2026-09-08 to 2026-09-09", None, None),
    ("date_range_end", "until September 30, 2026", "2026-02-30", "September 30, 2026", None, None),
])
def test_evidence_checks(monkeypatch, extractor, question, value, evidence, operator, expected):
    template = SmallTemplate()   # every template slot here uses "eq"
    reply = answer(value, evidence, operator)
    if expected is None:
        with pytest.raises(PlanError):
            ask(question, slot(extractor), reply, monkeypatch, template)
    else:
        assert ask(question, slot(extractor), reply, monkeypatch, template) == {"slot": expected}
