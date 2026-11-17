"""The HTTP endpoint and the benchmark's scoring, with the pipeline replaced by a fake."""

from fastapi.testclient import TestClient

import benchmark
import server
from report import QueryReport


def test_query_endpoint_returns_rows_and_answer(monkeypatch):
    report = QueryReport(question="q", rows=[{"mmsi": 1}], answer="The MMSI is 1.")
    monkeypatch.setattr(server, "run_query", lambda prompt, config: report)

    response = TestClient(server.app).post("/query", json={"prompt": "what is the mmsi"})

    assert response.status_code == 200
    assert response.json() == {"vessels": [{"mmsi": 1}], "answer": "The MMSI is 1."}


def test_query_endpoint_reports_a_pipeline_error_as_500(monkeypatch):
    report = QueryReport(question="q", error="db_query: database unreachable")
    monkeypatch.setattr(server, "run_query", lambda prompt, config: report)

    response = TestClient(server.app).post("/query", json={"prompt": "what is the mmsi"})

    assert response.status_code == 500
    assert response.json() == {"detail": "db_query: database unreachable"}


def test_query_endpoint_rejects_a_request_without_prompt():
    assert TestClient(server.app).post("/query", json={"question": "wrong key"}).status_code == 422


def test_golden_set_is_complete():
    golden = benchmark.load_golden_set()
    assert len(golden) == 100
    assert len(benchmark.load_golden_set(limit=3)) == 3
    assert all(set(question) == {"id", "question", "expected_data"} for question in golden)


def test_a_run_scores_each_question_against_its_expected_rows(monkeypatch):
    reports = {
        "right": QueryReport(question="right", path="generated", rows=[{"mmsi": 1}], total_ms=100),
        "wrong": QueryReport(question="wrong", path="cache_reuse", rows=[{"mmsi": 2}, {"mmsi": 2}], total_ms=200),
        "broken": QueryReport(question="broken", path="failed", error="jev: timeout", total_ms=300),
    }
    monkeypatch.setattr(benchmark, "ensure_collection", lambda name, erase: None)
    monkeypatch.setattr(benchmark, "run_query", lambda question, config: reports[question])
    questions = [{"id": f"q{n}", "question": name, "expected_data": [{"mmsi": n}]}
                 for n, name in enumerate(reports, start=1)]

    results = benchmark.run_golden_set(questions, config=server.config.pipeline)

    assert [result["passed"] for result in results] == [True, False, False]
    scores = benchmark.summarize(results)
    assert scores["questions"] == 3
    assert round(scores["accuracy"], 3) == round(scores["error_rate"], 3) == round(scores["reuse_rate"], 3) == 0.333
    assert scores["mean_ms"] == 200
