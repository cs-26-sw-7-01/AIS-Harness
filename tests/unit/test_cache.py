"""Choosing a stored template, with Qdrant and Jev replaced by fakes."""

from types import SimpleNamespace

import cache
from config import load_config
from plan import QueryPlan
from report import QueryReport

CONFIG = load_config().pipeline
MMSI_BY_NAME = {
    "intent": "Find a vessel MMSI by vessel name",
    "select": ["mmsi"],
    "parameters": [{"name": "vessel_name", "extractor": "vessel_name_from_db"}],
    "filters": [{"field": "name", "operator": "eq", "parameter": "vessel_name"}],
}
CARGO = {"intent": "List cargo vessels", "filters": [{"field": "ship_type", "operator": "eq", "value": "Cargo"}], "limit": 5}


def fake_qdrant(monkeypatch, templates: list) -> None:
    points = [SimpleNamespace(score=0.9 - index / 10, payload={"query_template": template})
              for index, template in enumerate(templates)]
    client = SimpleNamespace(query_points=lambda *arguments, **options: SimpleNamespace(points=points))
    monkeypatch.setattr(cache, "qdrant", lambda: client)


def test_jev_sees_each_usable_template_once_and_its_choice_is_returned(monkeypatch):
    fake_qdrant(monkeypatch, [MMSI_BY_NAME, MMSI_BY_NAME, {"not": "a template"}, CARGO])
    seen = {}

    def select_candidate(question, candidates, timeout_secs):
        seen.update(candidates)
        return "template_3"

    monkeypatch.setattr(cache.jev, "select_candidate", select_candidate)
    report = QueryReport(question="show 5 cargo ships")

    template = cache.select_cached_template(report.question, [0.1], CONFIG, report)

    assert template == QueryPlan.model_validate(CARGO)
    assert list(seen) == ["template_0", "template_3"]
    assert seen["template_0"] == "Intent: Find a vessel MMSI by vessel name. Query shape and parameter slots: Select mmsi."
    assert (report.top_similarity, report.jev_candidates) == (0.9, 2)


def test_no_template_when_qdrant_finds_nothing_or_jev_says_none(monkeypatch):
    monkeypatch.setattr(cache.jev, "select_candidate", lambda *arguments: None)

    fake_qdrant(monkeypatch, [])
    report = QueryReport(question="q")
    assert cache.select_cached_template("q", [0.1], CONFIG, report) is None
    assert "jev" not in report.stage_ms, "Jev is paid, so it is not called without candidates"

    fake_qdrant(monkeypatch, [CARGO])
    assert cache.select_cached_template("q", [0.1], CONFIG, QueryReport(question="q")) is None


def test_the_full_description_lists_filters_and_parameter_slots():
    full = cache.describe_template(QueryPlan.model_validate(MMSI_BY_NAME), "full")
    assert full == ("Select mmsi; filters: [name = (vessel_name_from_db parameter)]; "
                    "count: False; all: False; order: none; limit: 1")
    assert cache.describe_template(QueryPlan.model_validate(CARGO), "select_only") == "Select *"
