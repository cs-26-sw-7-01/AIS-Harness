"""One real run of everything: database, Qdrant, the embedding service, the LLM and Jev.

The LLM and Jev are paid, so only three golden questions and one HTTP request are used.
Run with `pytest tests/integration` once .env is filled in.
"""

import dataclasses
import json

import pytest
from fastapi.testclient import TestClient

import benchmark.main as main
import benchmark.scoring as scoring

pytestmark = pytest.mark.integration

# q001 and q004 both ask for an MMSI by vessel name, so the second can reuse the first's
# template. q010 goes the other way: a name by MMSI.
GOLDEN_IDS = ["q001", "q004", "q010"]


def golden_questions(ids: list[str]) -> list[dict]:
    return [question for question in scoring.golden_set() if question["id"] in ids]


def test_benchmark_run_answers_three_golden_questions(test_pipeline_config, tmp_path):
    questions = golden_questions(GOLDEN_IDS)
    provenance = main.collect_provenance()

    # Confidence gating may correctly choose generation rather than historical reuse.
    # Check answer data here; cache-route mechanics are covered by deterministic unit tests.
    main.run_once(tmp_path, "full", test_pipeline_config, 1, questions, len(questions), provenance, check_origin=False)

    run_file = json.loads((tmp_path / "full/run-01/run-01.json").read_text())
    run, records = run_file["run"], run_file["questions"]
    assert run["complete"] and run["qdrant_points_before"] == 0
    assert [record["outcome"]["error"] for record in records] == [None, None, None]
    assert all(record["outcome"]["rows"] > 0 and record["answer"] for record in records)
    assert records[0]["outcome"]["path"] == "generated", "the collection starts empty, so nothing can be reused"
    assert records[0]["origin"] == "generated"
    assert all(record["origin"] in {"generated", "cached"} for record in records)
    assert [record["expected_origin"] for record in records] == [golden["expected_origin"] for golden in questions]
    assert records[0]["cache"]["template_stored"]
    assert run["qdrant_points_after"] >= 1
    # Every LLM call and database query is traced.
    assert records[0]["llm"]["calls"] >= 1 and records[0]["db"]["queries"] >= 1
    assert run_file["summary"]["correct"] == len(questions)
    # The secrets from .env never end up in a results file.
    assert "api_key" not in json.dumps(run_file).lower()


def test_query_endpoint_answers_a_golden_question(test_pipeline_config, monkeypatch):
    import server

    # Same server, but its templates go to the test collection.
    monkeypatch.setattr(server, "config", dataclasses.replace(server.config, pipeline=test_pipeline_config))
    golden = golden_questions(["q010"])[0]

    with TestClient(server.app) as client:  # `with` runs the startup that creates the collection
        response = client.post("/query", json={"prompt": golden["question"]})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["vessels"] == golden["expected_data"]
    assert body["origin"] == golden["expected_origin"]
    assert "WADDENSTROOM" in body["answer"].upper()


def test_query_endpoint_rejects_a_bad_request():
    import server

    assert TestClient(server.app).post("/query", json={}).status_code == 422
