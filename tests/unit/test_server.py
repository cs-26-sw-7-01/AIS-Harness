"""The HTTP endpoint, with the pipeline and Qdrant replaced by fakes."""

import pytest
from fastapi.testclient import TestClient

import server
from benchmark.report import QueryReport


@pytest.mark.parametrize(
    ("path", "origin"),
    [("cache_reuse", "cached"), ("generated", "generated"), ("cache_fallback", "generated")],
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
