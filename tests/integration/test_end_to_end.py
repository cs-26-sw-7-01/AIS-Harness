"""One real run of everything. The LLM and Jev are paid, so only three golden questions are used."""

import pytest
from fastapi.testclient import TestClient

import benchmark

pytestmark = pytest.mark.integration


def test_pipeline_answers_three_golden_questions(test_pipeline_config):
    # q001 and q004 both ask for an MMSI by vessel name, so the second can reuse the first's template.
    golden = benchmark.load_golden_set()
    questions = [golden[0], golden[3], golden[9]]

    results = benchmark.run_golden_set(questions, test_pipeline_config)

    assert [result["error"] for result in results] == [None, None, None]
    assert all(result["path"] in ("generated", "cache_reuse", "cache_fallback") for result in results)
    assert all(result["row_count"] > 0 and result["answer"] for result in results)
    assert results[0]["path"] == "generated", "the collection starts empty, so nothing can be reused"
    assert results[0]["template_stored"]
    # An LLM is involved, so not every answer is guaranteed to be right. Most should be.
    assert sum(result["passed"] for result in results) >= 2


def test_query_endpoint_answers_a_real_request():
    import server

    with TestClient(server.app) as client:  # `with` runs the startup that creates the collection
        response = client.post("/query", json={"prompt": "what is the vessel with mmsi 245319000 called"})

    assert response.status_code == 200, response.text
    body = response.json()
    assert {"name": "WADDENSTROOM"} in body["vessels"]
    assert "WADDENSTROOM" in body["answer"].upper()


def test_query_endpoint_rejects_a_bad_request():
    import server

    assert TestClient(server.app).post("/query", json={}).status_code == 422
