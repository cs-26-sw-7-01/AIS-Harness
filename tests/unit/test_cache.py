"""Choosing and storing a template, with Qdrant, Jev and the template classes replaced by fakes."""

import dataclasses
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, ConfigDict

import src.caching.cache as cache
from src.core.config import load_config
from benchmark.report import QueryReport

CONFIG = load_config().pipeline


class FakePlan(BaseModel):
    """Has what the cache uses of a template."""
    model_config = ConfigDict(extra="forbid")
    intent: str = ""
    select: list[str] = []
    value: str | None = None  # stands for a value the LLM filled in for one question

    def reusable_template(self):
        return self.model_copy(update={"value": None})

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


def test_cached_templates_are_deduplicated_and_only_usable_templates_are_returned(monkeypatch):
    same_template_with_a_value = {**MMSI, "value": "STENA GERMANICA"}
    fake_qdrant(monkeypatch, [MMSI, same_template_with_a_value, {"not": "a template"}, {"intent": " "}, CARGO])
    report = QueryReport(question="show cargo ships")

    templates = cache.find_cached_templates(report.question, [0.1], CONFIG, report)

    assert templates == {"template_0": FakePlan(**MMSI), "template_4": FakePlan(**CARGO)}
    assert (report.qdrant_candidates, report.qdrant_hit, report.qdrant_top_similarity) == (5, True, 0.9)


def test_no_templates_are_returned_when_qdrant_finds_nothing_or_templates_are_unusable(monkeypatch):
    fake_qdrant(monkeypatch, [])
    report = QueryReport(question="q")
    assert cache.find_cached_templates("q", [0.1], CONFIG, report) == {}
    assert (report.qdrant_hit, report.qdrant_top_similarity) == (False, None)

    fake_qdrant(monkeypatch, [{"intent": " "}])
    report = QueryReport(question="q")
    assert cache.find_cached_templates("q", [0.1], CONFIG, report) == {}


def test_the_cache_only_reads_templates_of_the_configured_kind(monkeypatch):
    fake_qdrant(monkeypatch, [CARGO, DIRECT])
    direct_mode = dataclasses.replace(CONFIG, sql_generation="direct")

    templates = cache.find_cached_templates("q", [0.1], direct_mode, QueryReport(question="q"))
    assert templates == {"template_1": FakeDirect(**DIRECT)}

    templates = cache.find_cached_templates("q", [0.1], CONFIG, QueryReport(question="q"))
    assert templates == {"template_0": FakePlan(**CARGO)}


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
