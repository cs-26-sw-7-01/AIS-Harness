"""Runs the golden set through the pipeline and prints the scores.

    python benchmark.py

Which ablations run, and on how many questions, is set under [benchmark] in config.toml.
A question passes when the returned rows are exactly its `expected_data`.

WARNING: the Qdrant collection is emptied before every run, so that runs cannot reuse
each other's templates.
"""

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv

from cache import ensure_collection
from config import PipelineConfig, load_config
from pipeline import run_query

GOLDEN_FILE = Path(__file__).parent / "golden_sample.json"
RESULTS_DIR = Path(__file__).parent / "results"


def load_golden_set(limit: int | None = None) -> list[dict]:
    """The golden questions: [{"id": ..., "question": ..., "expected_data": [...]}, ...]."""
    return json.loads(GOLDEN_FILE.read_text())[:limit]


def run_golden_set(questions: list[dict], config: PipelineConfig) -> list[dict]:
    """One run: an empty template cache, then every question in file order."""
    ensure_collection(config.qdrant_collection, erase=True)

    results = []
    for number, golden in enumerate(questions, start=1):
        report = run_query(golden["question"], config)
        passed = report.error is None and report.rows == golden["expected_data"]
        results.append({
            "id": golden["id"],
            "question": golden["question"],
            "passed": passed,
            "path": report.path,
            "error": report.error,
            "sql": report.sql,
            "answer": report.answer,
            "row_count": len(report.rows),
            "validation_retries": report.validation_retries,
            "template_stored": report.template_stored,
            "total_ms": report.total_ms,
            "stage_ms": report.stage_ms,
        })
        status = "correct" if passed else "error" if report.error else "wrong"
        print(f"[{number:>3}/{len(questions)}] {golden['id']} {report.total_ms:>8.0f} ms  {report.path:<14} {status}")
    return results


def summarize(results: list[dict]) -> dict:
    """The scores of one or more runs of the same ablation."""
    return {
        "questions": len(results),
        "accuracy": mean(result["passed"] for result in results),
        "error_rate": mean(result["error"] is not None for result in results),
        "reuse_rate": mean(result["path"] == "cache_reuse" for result in results),
        "mean_ms": mean(result["total_ms"] for result in results),
    }


def main() -> None:
    load_dotenv()
    config = load_config()
    questions = load_golden_set(config.benchmark.limit)

    output = {"started_at": datetime.now().isoformat(timespec="seconds"), "ablations": {}}
    for name in config.benchmark.ablations:
        ablation = config.ablations[name]
        runs = []
        for run in range(1, ablation.repeats + 1):
            print(f"\n=== {name}, run {run} of {ablation.repeats} ===")
            runs.append(run_golden_set(questions, ablation.pipeline))
        every_result = [result for run in runs for result in run]
        output["ablations"][name] = {
            "config": asdict(ablation.pipeline),
            "scores": summarize(every_result),
            "runs": runs,
        }

    print(f"\n{'ablation':<20} {'accuracy':>9} {'errors':>8} {'reuse':>8} {'mean ms':>9}")
    for name, ablation in output["ablations"].items():
        scores = ablation["scores"]
        print(f"{name:<20} {scores['accuracy']:>9.1%} {scores['error_rate']:>8.1%} "
              f"{scores['reuse_rate']:>8.1%} {scores['mean_ms']:>9.0f}")

    RESULTS_DIR.mkdir(exist_ok=True)
    results_file = RESULTS_DIR / f"{output['started_at'].replace(':', '-')}.json"
    results_file.write_text(json.dumps(output, indent=2))
    print(f"\nDetails in {results_file}")


if __name__ == "__main__":
    main()
