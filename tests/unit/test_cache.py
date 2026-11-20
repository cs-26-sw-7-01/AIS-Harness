"""Choosing and storing a template, with Qdrant, Jev and the template classes replaced by fakes."""

import dataclasses
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, ConfigDict

import src.caching.cache as cache
from src.core.config import load_config
from src.core.jev import JevSelection
from benchmark.report import QueryReport

CONFIG = load_config().pipeline


class FakePlan(BaseModel):
    """Has what the cache uses of a template: intent, the reusable copy and the Jev description."""
    model_config = ConfigDict(extra="forbid")
    intent: str = ""
    select: list[str] = []
    value: str | None = None  # stands for a value the LLM filled in for one question

    def reusable_template(self):
        return self.model_copy(update={"value": None})

    def describe_for_jev(self, detail: str) -> str:
        return f"Select {', '.join(self.select)} ({detail})"


class FakeDirect(FakePlan):
    sql: str


MMSI = {"intent": "Find a vessel MMSI by vessel name", "select": ["mmsi"]}
CARGO = {"intent": "List cargo vessels", "select": ["name"]}
DIRECT = {"intent": "Count vessels", "sql": "SELECT COUNT(*) FROM ais_all"}


@pytest.fixture(autouse=True)
def fake_template_classes(monkeypatch):
    monkeypatch.setattr(cache, "QueryPlan", FakePlan)
    monkeypatch.setattr(cache, "DirectTemplate", FakeDirect)


def fake_qdrant(monkeypatch, templates: list) -> None:
    points = [SimpleNamespace(score=0.9 - index / 10, payload={"query_template": template})
              for index, template in enumerate(templates)]
    client = SimpleNamespace(query_points=lambda *arguments, **options: SimpleNamespace(points=points))
    monkeypatch.setattr(cache, "qdrant", lambda: client)


def fake_jev(monkeypatch, choice: str | None, confidence: float = 0.95) -> dict:
    """Jev answers with `choice`. Returns the candidates it was shown."""
    seen = {}

    def select_candidate(question, candidates, timeout_secs):
        seen.update(candidates)
        return JevSelection(choice, confidence, choice_probability=0.9, input_tokens=50, output_tokens=1)

    monkeypatch.setattr(cache.jev, "select_candidate", select_candidate)
    return seen


def test_jev_sees_each_usable_template_once_and_its_choice_is_returned(monkeypatch):
    same_template_with_a_value = {**MMSI, "value": "STENA GERMANICA"}
    fake_qdrant(monkeypatch, [MMSI, same_template_with_a_value, {"not": "a template"}, {"intent": " "}, CARGO])
    seen = fake_jev(monkeypatch, "template_4")
    report = QueryReport(question="show cargo ships")

    template = cache.select_cached_template(report.question, [0.1], CONFIG, report)

    assert template == FakePlan(**CARGO)
    assert list(seen) == ["template_0", "template_4"]
    assert seen["template_0"] == ("Intent: Find a vessel MMSI by vessel name. "
                                  "Query shape and parameter slots: Select mmsi (full).")
    assert (report.qdrant_candidates, report.qdrant_hit, report.top_similarity) == (5, True, 0.9)
    assert report.jev_candidates == 2
    assert report.jev == {"selected": True, "confidence": 0.95, "choice_probability": 0.9,
                          "below_min_confidence": False, "input_tokens": 50, "output_tokens": 1}


def test_a_selection_below_the_minimum_confidence_is_not_reused(monkeypatch):
    fake_qdrant(monkeypatch, [CARGO])
    fake_jev(monkeypatch, "template_0", confidence=0.6)
    report = QueryReport(question="q")

    assert cache.select_cached_template("q", [0.1], CONFIG, report) is None
    assert (report.jev["selected"], report.jev["below_min_confidence"]) == (True, True)

    # With the gate switched off (0), the same selection is reused.
    no_gate = dataclasses.replace(CONFIG, jev_min_confidence=0.0)
    assert cache.select_cached_template("q", [0.1], no_gate, QueryReport(question="q")) is not None


def test_no_template_when_qdrant_finds_nothing_or_jev_says_none(monkeypatch):
    fake_jev(monkeypatch, None)

    fake_qdrant(monkeypatch, [])
    report = QueryReport(question="q")
    assert cache.select_cached_template("q", [0.1], CONFIG, report) is None
    assert "jev" not in report.stage_ms, "Jev is paid, so it is not called without candidates"
    assert (report.qdrant_hit, report.top_similarity, report.jev) == (False, None, None)

    fake_qdrant(monkeypatch, [CARGO])
    report = QueryReport(question="q")
    assert cache.select_cached_template("q", [0.1], CONFIG, report) is None
    assert report.jev["selected"] is False


def test_the_cache_only_reads_templates_of_the_configured_kind(monkeypatch):
    fake_qdrant(monkeypatch, [CARGO, DIRECT])
    direct_mode = dataclasses.replace(CONFIG, sql_generation="direct")

    seen = fake_jev(monkeypatch, "template_1")
    assert cache.select_cached_template("q", [0.1], direct_mode, QueryReport(question="q")) == FakeDirect(**DIRECT)
    assert list(seen) == ["template_1"]

    seen = fake_jev(monkeypatch, "template_0")
    assert cache.select_cached_template("q", [0.1], CONFIG, QueryReport(question="q")) == FakePlan(**CARGO)
    assert list(seen) == ["template_0"]


def test_a_template_is_stored_without_its_values_under_the_corrected_question(monkeypatch):
    upserts = []
    client = SimpleNamespace(upsert=lambda collection, points, wait: upserts.append((collection, points[0])))
    monkeypatch.setattr(cache, "qdrant", lambda: client)
    monkeypatch.setattr(cache, "embed", lambda text: [0.5, 0.5])
    report = QueryReport(question="mmsi of stena germanica")
    template = FakePlan(**MMSI, value="STENA GERMANICA")

    cache.store_template(report.question, "What is the MMSI of Stena Germanica?", [0.1, 0.2], template, CONFIG, report)

    collection, point = upserts[0]
    assert collection == CONFIG.qdrant_collection
    assert point.vector == [0.5, 0.5], "the corrected question is embedded again"
    assert point.payload == {"question": "What is the MMSI of Stena Germanica?", "intent": MMSI["intent"],
                             "query_template": MMSI}
    assert list(report.stage_ms) == ["store_embed", "store_insert"]
