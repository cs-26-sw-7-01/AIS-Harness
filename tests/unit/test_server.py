"""The HTTP endpoint, with the pipeline and Qdrant replaced by fakes."""

import pytest
from fastapi.testclient import TestClient

import server
from benchmark.report import QueryReport


@pytest.mark.parametrize(
    ("path", "origin"),
    [("cache_reuse", "cached"), ("generated", "generated"), ("cache_fallback", "cached")],
)
def test_query_endpoint_returns_rows_answer_and_origin(monkeypatch, path, origin):
    report = QueryReport(
        question="q",
        path=path,
        rows=[{"mmsi": 1}],
        answer="Found 1 matching result: MMSI: 1.",
    )
    monkeypatch.setattr(server, "run_query", lambda prompt, config: report)

    response = TestClient(server.app).post("/query", json={"prompt": "what is the mmsi"})

    assert response.status_code == 200
    assert response.json() == {
        "vessels": [{"mmsi": 1}],
        "answer": "Found 1 matching result: MMSI: 1.",
        "origin": origin,
    }


def test_query_endpoint_reports_a_pipeline_error_as_500(monkeypatch):
    report = QueryReport(question="q", error="db_query: database unreachable")
    monkeypatch.setattr(server, "run_query", lambda prompt, config: report)

    response = TestClient(server.app).post("/query", json={"prompt": "what is the mmsi"})

    assert response.status_code == 500
    assert response.json() == {"detail": "db_query: database unreachable"}


def test_query_endpoint_rejects_a_request_without_prompt():
    assert TestClient(server.app).post("/query", json={"question": "wrong key"}).status_code == 422


def test_the_qdrant_collection_is_made_sure_of_at_startup(monkeypatch):
    ensured = []
    monkeypatch.setattr(server, "ensure_collection", ensured.append)

    with TestClient(server.app):  # entering the client runs the startup code
        pass

    assert ensured == [server.config.pipeline.qdrant_collection]


def test_headers_say_how_the_answer_was_made(monkeypatch):
    report = QueryReport(question="q", path="cache_reuse", rows=[], answer="No results.")
    report.stage_ms = {"jev": 210.0, "db_query": 35.0}
    report.total_ms = 300.0
    report.llm_calls = [{"input_tokens": 100, "output_tokens": 20}, {"input_tokens": 5, "output_tokens": None}]
    report.jev = {"input_tokens": 900, "output_tokens": 3}
    report.db_queries = [{"ms": 35.0, "wait_ms": 12.4}, {"ms": 1.0}]
    monkeypatch.setattr(server, "run_query", lambda prompt, config: report)

    response = TestClient(server.app).post("/query", json={"prompt": "what is the mmsi"})

    assert response.headers["X-Answer-Path"] == "cache_reuse"
    assert response.headers["X-LLM-Calls"] == "2"
    assert response.headers["X-LLM-Tokens"] == "125"
    assert response.headers["X-Jev-Calls"] == "1"
    assert response.headers["X-Jev-Tokens"] == "903"
    assert response.headers["X-DB-Wait-Ms"] == "12"
    assert response.headers["Server-Timing"] == "jev;dur=210, db_query;dur=35, total;dur=300"
