"""The HTTP endpoint, with the pipeline and Qdrant replaced by fakes."""

from fastapi.testclient import TestClient

import server
from benchmark.report import QueryReport


def test_query_endpoint_returns_rows_and_answer(monkeypatch):
    report = QueryReport(question="q", rows=[{"mmsi": 1}], answer="Found 1 matching result: MMSI: 1.")
    monkeypatch.setattr(server, "run_query", lambda prompt, config: report)

    response = TestClient(server.app).post("/query", json={"prompt": "what is the mmsi"})

    assert response.status_code == 200
    assert response.json() == {"vessels": [{"mmsi": 1}], "answer": "Found 1 matching result: MMSI: 1."}
    assert "server-timing" not in response.headers


def test_query_endpoint_returns_opt_in_pipeline_timings(monkeypatch):
    report = QueryReport(
        question="q", path="cache_reuse", rows=[{"mmsi": 1}], answer="Found 1.",
        stage_ms={"embed_question": 12.3, "jev": 45.6}, total_ms=67.8,
    )
    monkeypatch.setattr(server, "run_query", lambda prompt, config: report)

    response = TestClient(server.app).post(
        "/query", json={"prompt": "what is the mmsi"},
        headers={"X-Collect-Timings": "true"},
    )

    assert response.status_code == 200
    assert response.json() == {"vessels": [{"mmsi": 1}], "answer": "Found 1."}
    assert response.headers["server-timing"] == "total;dur=67.8, embed_question;dur=12.3, jev;dur=45.6"
    assert response.headers["x-query-path"] == "cache_reuse"


def test_query_endpoint_reports_a_pipeline_error_as_500(monkeypatch):
    report = QueryReport(
        question="q", path="failed", error="db_query: database unreachable", last_stage="db_query",
        stage_ms={"db_query": 30.0}, total_ms=31.0,
    )
    monkeypatch.setattr(server, "run_query", lambda prompt, config: report)

    response = TestClient(server.app).post(
        "/query", json={"prompt": "what is the mmsi"},
        headers={"X-Collect-Timings": "true"},
    )

    assert response.status_code == 500
    assert response.json() == {"detail": "db_query: database unreachable"}
    assert response.headers["server-timing"] == "total;dur=31.0, db_query;dur=30.0"
    assert response.headers["x-query-path"] == "failed"


def test_query_endpoint_rejects_a_request_without_prompt():
    assert TestClient(server.app).post("/query", json={"question": "wrong key"}).status_code == 422


def test_the_qdrant_collection_is_made_sure_of_at_startup(monkeypatch):
    ensured = []
    monkeypatch.setattr(server, "ensure_collection", ensured.append)

    with TestClient(server.app):  # entering the client runs the startup code
        pass

    assert ensured == [server.config.pipeline.qdrant_collection]
