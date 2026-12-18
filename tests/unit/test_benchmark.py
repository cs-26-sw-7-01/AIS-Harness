"""The benchmark with the pipeline, Qdrant and git replaced by fakes: run order, what a
run file keeps about a question, and the layout of results/<time>/ that analysis/ reads."""

import dataclasses
import json
import sys
from pathlib import Path

import pytest

import benchmark.main as main
from src.core.config import Ablation, load_config
from benchmark.report import QueryReport

PIPELINE = load_config().pipeline
GOLDEN = {
    "id": "q001",
    "question": "what is the mmsi of X",
    "expected_data": [{"mmsi": 1}],
    "expected_origin": "generated",
}
PROVENANCE = {
    "git": {"commit": "abc123", "dirty": False},
    "golden_file": "golden_sample.json",
    "golden_sha256": main.scoring.golden_sha256(),
    "llm": {"provider": "groq", "api_url": "https://llm.example", "model": "some-model"},
    "jev_model": "jev-latest",
}


def answered_report(rows: list[dict], path: str = "generated") -> QueryReport:
    """A report as the pipeline returns it for a generated question that went through Jev."""
    return QueryReport(
        question=GOLDEN["question"], path=path, sql="SELECT mmsi FROM vessels", rows=rows, answer="Found 1.",
        last_stage="answer", qdrant_candidates=2, qdrant_top_similarity=0.9, qdrant_hit=True, jev_candidates=1,
        jev={"selected": False, "confidence": 0.4, "choice_probability": 0.5, "below_min_confidence": False,
             "input_tokens": 100, "output_tokens": 1},
        template_stored=True, validation_retries=1,
        stage_ms={"plan_generation": 40.0, "validation": 50.0},
        spans=[{"stage": "plan_generation", "ms": 40.0}, {"stage": "validation", "ms": 50.0}],
        llm_calls=[
            {"purpose": "generate_plan", "stage": "plan_generation", "ms": 39.0, "ok": True,
             "input_tokens": 1000, "output_tokens": 50},
            {"purpose": "validate_sql", "stage": "validation", "ms": 20.0, "ok": True,
             "input_tokens": None, "output_tokens": None},
        ],
        db_queries=[{"purpose": "query", "stage": "validation", "ms": 12.5, "ok": True, "rows": len(rows)}],
        total_ms=100.0,
    )


def failed_report() -> QueryReport:
    return QueryReport(
        question=GOLDEN["question"], path="failed", error="jev: timeout", last_stage="jev",
        stage_ms={"jev": 30.0}, spans=[{"stage": "jev", "ms": 30.0}], total_ms=31.0,
    )


# ---- Run order ----

def test_run_order_gives_every_ablation_one_run_per_round_and_rotates():
    assert main.run_order({"full": 3, "no_validation": 3}) == [
        ["full", "no_validation"], ["no_validation", "full"], ["full", "no_validation"],
    ]


def test_run_order_stops_running_an_ablation_once_its_repeats_are_done():
    assert main.run_order({"full": 2, "no_validation": 4}) == [
        ["full", "no_validation"], ["no_validation", "full"], ["no_validation"], ["no_validation"],
    ]
    assert main.run_order({}) == []


# ---- What a run file keeps about one question ----

def test_a_correct_answer_is_recorded_with_its_score_time_calls_and_rows():
    record = main.question_record(1, GOLDEN, PIPELINE, "2026-11-19T10:00:00+01:00", answered_report([{"mmsi": 1}]))

    assert list(record) == ["index", "id", "question", "started_at", "outcome", "time", "llm", "db", "cache",
                            "validation", "sql", "answer", "origin", "expected_origin", "data"]
    assert record["outcome"] == {
        "status": "ok", "path": "generated", "passed": True, "correct": True,
        "rows": 1, "expected_rows": 1, "failed_stage": None, "error": None,
    }
    assert record["time"]["total_ms"] == 100.0
    assert record["time"]["unaccounted_ms"] == 10.0
    assert record["time"]["stages"] == {"plan_generation": 40.0, "validation": 50.0}
    assert [span["stage"] for span in record["time"]["spans"]] == ["plan_generation", "validation"]
    # Token counts are summed over the calls that reported them.
    assert (record["llm"]["calls"], record["llm"]["total_ms"]) == (2, 59.0)
    assert (record["llm"]["input_tokens"], record["llm"]["output_tokens"]) == (1000, 50)
    assert record["llm"]["detail"][0]["purpose"] == "generate_plan"
    assert (record["db"]["queries"], record["db"]["total_ms"]) == (1, 12.5)
    assert record["cache"]["qdrant_hit"] and not record["cache"]["jev_hit"]
    assert record["cache"]["jev"]["confidence"] == 0.4
    assert record["validation"] == {"enabled": PIPELINE.validate, "retries": 1, "errors": []}
    assert record["data"]["rows"] == [{"mmsi": 1}]
    assert (record["origin"], record["expected_origin"]) == ("generated", "generated")
    assert main.status(record) == "correct"


def test_a_wrong_answer_is_ok_but_does_not_pass():
    record = main.question_record(1, GOLDEN, PIPELINE, "now", answered_report([{"mmsi": 2}], path="cache_reuse"))

    assert (record["outcome"]["status"], record["outcome"]["path"]) == ("ok", "cache_reuse")
    assert record["outcome"]["passed"] is False and record["outcome"]["correct"] is False
    assert main.status(record) == "wrong"


def test_a_correct_row_with_an_unexpected_origin_does_not_pass():
    golden = {**GOLDEN, "expected_origin": "generated"}
    report = answered_report([{"mmsi": 1}], path="cache_reuse")
    unchecked = main.question_record(1, golden, PIPELINE, "now", report)
    checked = main.question_record(
        1, golden, PIPELINE, "now", report, check_origin=True,
    )

    assert unchecked["outcome"]["passed"] is True
    assert checked["data"]["rows"] == [{"mmsi": 1}]
    assert checked["origin"] == "cached"
    assert checked["outcome"]["passed"] is False


def test_unknown_expected_origin_is_recorded_but_not_compared():
    golden = {**GOLDEN, "expected_origin": None}
    report = answered_report([{"mmsi": 1}], path="cache_reuse")
    record = main.question_record(1, golden, PIPELINE, "now", report, check_origin=True)

    assert (record["origin"], record["expected_origin"]) == ("cached", None)
    assert record["outcome"]["passed"] is True


def test_a_failed_question_records_the_stage_and_error_and_no_data():
    record = main.question_record(1, GOLDEN, PIPELINE, "now", failed_report())

    assert record["outcome"] == {
        "status": "error", "path": "failed", "passed": False, "correct": None,
        "rows": None, "expected_rows": 1, "failed_stage": "jev", "error": "jev: timeout",
    }
    assert (record["sql"], record["answer"], record["data"]) == (None, None, None)
    assert record["origin"] is None
    assert (record["llm"]["input_tokens"], record["llm"]["output_tokens"]) == (None, None)
    assert main.status(record) == "error in jev"


def test_the_summary_counts_questions_and_adds_jev_tokens_to_the_llm_tokens():
    summary = main.empty_summary()
    assert summary["all_tokens"] is None  # stays None when no provider reported tokens

    for report in (answered_report([{"mmsi": 1}]), answered_report([{"mmsi": 2}]), failed_report()):
        main.add_to_summary(summary, main.question_record(1, GOLDEN, PIPELINE, "now", report))

    assert summary == {
        "questions": 3, "succeeded": 2, "failed": 1, "correct": 1,
        "qdrant_hits": 2, "jev_hits": 0, "templates_stored": 2, "llm_calls": 4,
        # Per answered question: 1000 + 50 from the LLM and 100 + 1 from Jev.
        "input_tokens": 2200, "output_tokens": 102, "all_tokens": 2302,
        "validation_retries": 2, "paths": {"generated": 2, "failed": 1},
    }


# ---- Provenance ----

def test_provenance_names_the_code_golden_set_and_models_but_no_secrets(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "Groq")
    monkeypatch.setenv("LLM_MODEL", "")
    monkeypatch.setenv("LLM_API_KEY", "very-secret-key")
    monkeypatch.setenv("JEV_MODEL", " jev-latest ")
    monkeypatch.setattr(main, "git", lambda *arguments: "abc123" if arguments[0] == "rev-parse" else "")

    provenance = main.collect_provenance()

    assert list(provenance) == ["git", "golden_file", "golden_sha256", "llm", "jev_model"]
    assert provenance["git"] == {"commit": "abc123", "dirty": False}
    assert provenance["golden_file"] == "golden_sample.json"
    assert provenance["llm"]["provider"] == "groq" and provenance["llm"]["model"]
    assert provenance["jev_model"] == "jev-latest"
    assert "very-secret-key" not in json.dumps(provenance)


def test_provenance_survives_missing_git_and_incomplete_llm_settings(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.delenv("JEV_MODEL", raising=False)
    monkeypatch.setattr(main, "git", lambda *arguments: None)

    provenance = main.collect_provenance()

    assert provenance["git"] == {"commit": None, "dirty": None}
    assert provenance["llm"] is None and provenance["jev_model"] is None


# ---- The results directory ----

@pytest.fixture
def fakes(monkeypatch, tmp_path):
    """No Qdrant, no git, results in a temporary directory, and three golden questions.

    The fake pipeline answers the first question right, the second wrong, and fails on the third.
    """
    questions = [{"id": f"q{number}", "question": f"question {number}", "expected_data": [{"mmsi": 1}],
                  "expected_origin": "generated"}
                 for number in (1, 2, 3)]
    reports = {
        "question 1": lambda: answered_report([{"mmsi": 1}]),
        "question 2": lambda: answered_report([{"mmsi": 2}], path="cache_reuse"),
        "question 3": failed_report,
    }
    erased = []
    monkeypatch.setattr(main, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(main, "ensure_collection", lambda name, erase: erased.append((name, erase)))
    monkeypatch.setattr(main, "qdrant_points", lambda collection: 0)
    monkeypatch.setattr(main, "collect_provenance", lambda: PROVENANCE)
    monkeypatch.setattr(main.scoring, "golden_set", lambda limit=None: questions[:limit])
    monkeypatch.setattr(main, "run_query", lambda question, config: reports[question]())
    return erased


def two_ablations() -> dict[str, Ablation]:
    no_validation = dataclasses.replace(PIPELINE, validate=False)
    return {
        "full": Ablation(repeats=2, pipeline=PIPELINE, origin=True),
        "no_validation": Ablation(repeats=1, pipeline=no_validation),
    }


def test_a_matrix_writes_the_manifest_and_one_run_file_per_run(fakes, tmp_path):
    matrix_dir = main.run_matrix(two_ablations(), reference="full", question_limit=None)

    assert matrix_dir.parent == tmp_path / "results"
    files = sorted(path.relative_to(matrix_dir).as_posix() for path in matrix_dir.rglob("*") if path.is_file())
    assert files == ["full/run-01/run-01.json", "full/run-02/run-02.json", "manifest.json",
                     "no_validation/run-01/run-01.json"]
    # Every run starts from an emptied collection.
    assert fakes == [(PIPELINE.qdrant_collection, True)] * 3

    manifest = json.loads((matrix_dir / "manifest.json").read_text())
    assert manifest["complete"] is True and manifest["finished_at"]
    assert manifest["repeats"] == {"full": 2, "no_validation": 1}
    assert manifest["reference"] == "full"
    assert (manifest["questions"], manifest["question_limit"]) == (3, None)
    assert manifest["order"] == [["full", "no_validation"], ["full"]]
    assert manifest["git"] == PROVENANCE["git"] and manifest["llm"] == PROVENANCE["llm"]
    assert manifest["ablations"]["full"] == {**dataclasses.asdict(PIPELINE), "origin": True}
    assert manifest["ablations"]["no_validation"] == {
        **dataclasses.asdict(PIPELINE), "validate": False, "origin": False,
    }
    assert "arguments" not in manifest

    run_file = json.loads((matrix_dir / "full/run-02/run-02.json").read_text())
    assert list(run_file) == ["run", "summary", "questions"]
    run = run_file["run"]
    assert (run["ablation"], run["run"], run["complete"]) == ("full", 2, True)
    assert (run["qdrant_points_before"], run["qdrant_points_after"]) == (0, 0)
    assert run["config"] == {**dataclasses.asdict(PIPELINE), "origin": True}
    assert run["golden_sha256"] == PROVENANCE["golden_sha256"] and run["isolation"] == main.ISOLATION
    assert [question["id"] for question in run_file["questions"]] == ["q1", "q2", "q3"]
    assert [question["outcome"]["passed"] for question in run_file["questions"]] == [True, False, False]
    assert [question["origin"] for question in run_file["questions"]] == ["generated", "cached", None]
    assert run_file["summary"]["paths"] == {"generated": 1, "cache_reuse": 1, "failed": 1}


def test_the_question_limit_is_recorded(fakes):
    matrix_dir = main.run_matrix({"full": Ablation(repeats=1, pipeline=PIPELINE)}, "full", question_limit=2)

    manifest = json.loads((matrix_dir / "manifest.json").read_text())
    run_file = json.loads((matrix_dir / "full/run-01/run-01.json").read_text())
    assert (manifest["questions"], manifest["question_limit"]) == (2, 2)
    assert run_file["run"]["question_limit"] == 2 and len(run_file["questions"]) == 2


def test_the_run_file_is_saved_after_every_question(fakes, monkeypatch, tmp_path):
    seen = []

    def run_query(question, config):
        # What is on disk while this question runs: the earlier questions, in an incomplete run.
        path = tmp_path / "matrix/full/run-01/run-01.json"
        if path.exists():
            on_disk = json.loads(path.read_text())
            seen.append((len(on_disk["questions"]), on_disk["run"]["complete"]))
        return answered_report([{"mmsi": 1}])

    monkeypatch.setattr(main, "run_query", run_query)
    golden = main.scoring.golden_set()

    main.run_once(tmp_path / "matrix", "full", PIPELINE, 1, golden, None, PROVENANCE)

    assert seen == [(1, False), (2, False)]
    assert not list(tmp_path.rglob("*.tmp")), "the temporary file is renamed, not left behind"


def test_the_analysis_scripts_read_the_results_unchanged(fakes):
    pytest.importorskip("scipy")
    sys.path.insert(0, str(Path(main.__file__).parent / "analysis"))
    import mean_runs
    import results
    import summarize

    matrix_dir = main.run_matrix(two_ablations(), reference="no_validation", question_limit=None)

    run_files, warnings = results.load_runs(matrix_dir)
    assert {name: len(runs) for name, runs in run_files.items()} == {"full": 2, "no_validation": 1}
    assert warnings == []

    manifest, summary = summarize.build(matrix_dir)
    assert summary["reference"] == "no_validation"  # taken from the manifest
    assert summary["warnings"] == []
    assert [row["name"] for row in summary["ablations"]] == ["no_validation", "full"]
    assert summary["ablations"][0]["accuracy_mean"] == pytest.approx(1 / 3)
    assert summary["ablations"][0]["error_rate"] == pytest.approx(1 / 3)
    assert "Benchmark matrix" in summarize.render(matrix_dir, manifest, summary)

    ablations, _ = mean_runs.summarize(matrix_dir)
    assert ablations["full"]["runs"] == 2
    assert ablations["full"]["mean"]["tokens_per_question"]["mean"] == pytest.approx(2302 / 3)
