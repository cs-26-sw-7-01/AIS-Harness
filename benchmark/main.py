"""Runs ablations of the pipeline on the golden set and writes the results to results/<time>/.

    python benchmark.py

Which ablations run, and on how many questions, is set under [benchmark] in config.toml.
The statistics and charts are separate scripts in analysis/, which only read the result files:

    results/<time>/manifest.json                    what was run
    results/<time>/<ablation>/run-NN/run-NN.json    one run of one ablation

WARNING: the Qdrant collection is emptied before every run, so that runs cannot reuse
each other's templates.
"""

import json
import os
import subprocess
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from . import scoring
from .report import QueryReport
from src.caching.cache import ensure_collection, qdrant
from src.core.config import Ablation, PipelineConfig, load_config
from src.core.llm import llm_settings
from src.pipeline import run_query

REPO_DIR = Path(__file__).parent
RESULTS_DIR = REPO_DIR / "results"

# How runs are kept from affecting each other. Written into the result files.
ISOLATION = "The Qdrant collection is deleted and recreated empty before every (ablation, run)."


# ---- One invocation: every ablation, every run, and manifest.json ----

def run_matrix(ablations: dict[str, Ablation], reference: str, question_limit: int | None) -> Path:
    """Runs every ablation `repeats` times and returns the results directory."""
    golden_set = scoring.golden_set(question_limit)
    repeats = {name: ablation.repeats for name, ablation in ablations.items()}
    order = run_order(repeats)

    started = now()
    matrix_dir = RESULTS_DIR / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    matrix_dir.mkdir(parents=True)  # fails if it already exists, so results are never overwritten

    provenance = collect_provenance()
    manifest = {
        "started_at": started,
        "finished_at": None,
        # False while the matrix is still going, or if it was interrupted.
        "complete": False,
        "repeats": repeats,
        # The ablation analysis/summarize.py compares the others against.
        "reference": reference,
        "questions": len(golden_set),
        "question_limit": question_limit,
        "isolation": ISOLATION,
        "order": order,
        **provenance,
        # Each ablation's pipeline settings and benchmark-only origin scoring switch.
        "ablations": {name: ablation_config(ablation) for name, ablation in ablations.items()},
    }
    save(matrix_dir / "manifest.json", manifest)

    for round_number, names in enumerate(order, start=1):
        for name in names:
            print(f"\n=== {name}, run {round_number} of {repeats[name]} ===")
            run_once(
                matrix_dir, name, ablations[name].pipeline, round_number, golden_set,
                question_limit, provenance, ablations[name].origin,
            )

    manifest["finished_at"] = now()
    manifest["complete"] = True
    save(matrix_dir / "manifest.json", manifest)

    print(f"\nResults in {matrix_dir}")
    print(f"Analyse with: python analysis/summarize.py {matrix_dir}")
    return matrix_dir


def run_order(repeats: dict[str, int]) -> list[list[str]]:
    """The ablation names to run, round by round. `repeats` is {ablation name: number of runs}.

    Round N runs every ablation that has at least N repeats, so each ablation gets its next
    run only after the others had theirs. The order rotates, so no ablation always goes first
    (cold database) or all in one stretch of time.
    """
    names = list(repeats)
    order = []
    for round_index in range(max(repeats.values(), default=0)):
        shift = round_index % len(names)
        rotated = names[shift:] + names[:shift]
        order.append([name for name in rotated if repeats[name] > round_index])
    return order


# ---- One run of one ablation ----

def run_once(
    matrix_dir: Path, name: str, config: PipelineConfig, run: int,
    golden_set: list[dict], question_limit: int | None, provenance: dict, check_origin: bool = False,
) -> dict:
    """An empty Qdrant collection, then the golden questions in file order.

    The run file is saved after every question, so a crash loses at most one question.
    """
    # One directory per run, which is what analysis/plot_run.py takes.
    run_name = f"run-{run:02}"
    run_dir = matrix_dir / name / run_name
    run_dir.mkdir(parents=True)
    result_path = run_dir / f"{run_name}.json"

    # Templates stored by earlier runs must not be reused here, see ISOLATION.
    ensure_collection(config.qdrant_collection, erase=True)

    run_file = {
        "run": {
            "ablation": name,
            "run": run,
            "started_at": now(),
            "finished_at": None,
            # False while the run is still going, or if it crashed.
            "complete": False,
            "question_limit": question_limit,
            **provenance,
            "config": {**asdict(config), "origin": check_origin},
            "isolation": ISOLATION,
            "total_ms": 0.0,
            "qdrant_points_before": qdrant_points(config.qdrant_collection),
            "qdrant_points_after": None,
        },
        "summary": empty_summary(),
        "questions": [],
    }

    started = time.perf_counter()
    print(f"Running {len(golden_set)} golden questions, writing to {result_path}")
    for index, golden in enumerate(golden_set, start=1):
        started_at = now()
        report = run_query(golden["question"], config)
        record = question_record(index, golden, config, started_at, report, check_origin)
        print(f"[{index:>3}/{len(golden_set)}] {golden['id']} {record['time']['total_ms']:>9.0f} ms  "
              f"{record['outcome']['path']:<14} {status(record)}")

        add_to_summary(run_file["summary"], record)
        run_file["questions"].append(record)
        run_file["run"]["total_ms"] = round_ms((time.perf_counter() - started) * 1000)
        save(result_path, run_file)

    run_file["run"]["qdrant_points_after"] = qdrant_points(config.qdrant_collection)
    run_file["run"]["finished_at"] = now()
    run_file["run"]["complete"] = True
    save(result_path, run_file)

    counts = run_file["summary"]
    print(f"Done in {run_file['run']['total_ms'] / 1000:.1f} s: "
          f"{counts['correct']}/{counts['questions']} correct, {counts['failed']} failed.")
    return run_file


def qdrant_points(collection: str) -> int:
    """How many templates the collection holds. 0 before a run, as proof that it started empty."""
    return qdrant().count(collection, exact=True).count


def empty_summary() -> dict:
    """Plain counts for one run. The statistics are in analysis/."""
    return {
        "questions": 0,
        "succeeded": 0,
        "failed": 0,
        "correct": 0,
        "qdrant_hits": 0,
        "jev_hits": 0,
        "templates_stored": 0,
        "llm_calls": 0,
        # Token counts stay None when the provider never reported any.
        "input_tokens": None,
        "output_tokens": None,
        "all_tokens": None,
        "validation_retries": 0,
        "paths": {},
    }


def add_to_summary(summary: dict, record: dict) -> None:
    outcome, cache = record["outcome"], record["cache"]
    ok = outcome["status"] == "ok"
    summary["questions"] += 1
    summary["succeeded"] += ok
    summary["failed"] += not ok
    summary["correct"] += outcome["passed"]
    summary["qdrant_hits"] += cache["qdrant_hit"]
    summary["jev_hits"] += cache["jev_hit"]
    summary["templates_stored"] += cache["template_stored"]
    summary["llm_calls"] += record["llm"]["calls"]
    summary["validation_retries"] += record["validation"]["retries"]
    summary["paths"][outcome["path"]] = summary["paths"].get(outcome["path"], 0) + 1

    # Jev is not a chat-completion call, so its tokens are reported separately and added here.
    jev = cache["jev"] or {}
    for tokens in (record["llm"], jev):
        input_tokens, output_tokens = tokens.get("input_tokens"), tokens.get("output_tokens")
        if input_tokens is not None:
            summary["input_tokens"] = (summary["input_tokens"] or 0) + input_tokens
        if output_tokens is not None:
            summary["output_tokens"] = (summary["output_tokens"] or 0) + output_tokens
        if input_tokens is not None and output_tokens is not None:
            summary["all_tokens"] = (summary["all_tokens"] or 0) + input_tokens + output_tokens


# ---- What a run file keeps about one question ----

def question_record(
    index: int, golden: dict, config: PipelineConfig, started_at: str, report: QueryReport,
    check_origin: bool = False,
) -> dict:
    """Outcome and score, where the time went, the LLM calls and database queries, the cache
    decisions, and the rows that came back (so the result can be scored again later).
    """
    expected = golden["expected_data"]
    expected_origin = golden["expected_origin"]
    failed = report.error is not None
    data = None if failed else scoring.stored_rows(report.rows)
    origin = None if failed else report.origin
    passed = scoring.passes(expected, data, expected_origin if check_origin else None, origin)

    outcome = {
        "status": "error" if failed else "ok",
        # "cache_reuse", "cache_fallback", "generated" or "failed".
        "path": "failed" if failed else report.path,
        # A question that failed with an error does not pass.
        "passed": passed,
        # Returned rows, stored for rescoring. None when the question failed.
        "correct": None if failed else passed,
        "rows": None if failed else data["row_count"],
        "expected_rows": len(expected),
        # An error ends the pipeline, so the failing stage is the last one that ran.
        "failed_stage": (report.last_stage or None) if failed else None,
        "error": report.error,
    }

    staged_ms = sum(report.stage_ms.values())
    time_breakdown = {
        "total_ms": report.total_ms,
        # Time not inside any stage: glue code, parsing, building the Jev candidates.
        "unaccounted_ms": round_ms(max(report.total_ms - staged_ms, 0.0)),
        # Total time per stage. A stage that ran twice is summed.
        "stages": {stage: round_ms(ms) for stage, ms in sorted(report.stage_ms.items())},
        # Every stage in the order it ran.
        "spans": report.spans,
    }

    return {
        "index": index,
        "id": golden["id"],
        "question": golden["question"],
        "started_at": started_at,
        "outcome": outcome,
        "time": time_breakdown,
        "llm": {
            "calls": len(report.llm_calls),
            "total_ms": round_ms(sum(call["ms"] for call in report.llm_calls)),
            "input_tokens": sum_tokens(report.llm_calls, "input_tokens"),
            "output_tokens": sum_tokens(report.llm_calls, "output_tokens"),
            "detail": report.llm_calls,
        },
        "db": {
            "queries": len(report.db_queries),
            "total_ms": round_ms(sum(query["ms"] for query in report.db_queries)),
            "detail": report.db_queries,
        },
        # What happened in the query cache (Qdrant + Jev).
        "cache": {
            "qdrant_candidates": report.qdrant_candidates,
            "top_similarity": report.top_similarity,
            "jev_candidates": report.jev_candidates,
            "qdrant_hit": report.qdrant_hit,
            "jev": report.jev,
            "jev_hit": report.jev_hit,
            "template_stored": report.template_stored,
            "template_not_stored_reason": report.template_not_stored_reason,
        },
        "validation": {"enabled": config.validate, "retries": 0 if failed else report.validation_retries, "errors": report.validation_errors},
        "sql": None if failed else report.sql,
        "answer": None if failed else report.answer,
        "origin": origin,
        "expected_origin": expected_origin,
        "data": data,
    }


def status(record: dict) -> str:
    """"correct", "wrong" or "error in <stage>", for the progress line."""
    outcome = record["outcome"]
    if outcome["correct"] is None:
        return f"error in {outcome['failed_stage'] or 'unknown stage'}"
    return "correct" if outcome["correct"] else "wrong"


def sum_tokens(calls: list[dict], key: str) -> int | None:
    """Sums token counts, or None if the provider never reported any."""
    known = [call[key] for call in calls if call.get(key) is not None]
    return sum(known) if known else None


def round_ms(ms: float) -> float:
    return round(ms, 3)


def ablation_config(ablation: Ablation) -> dict:
    """The settings stored in a result manifest, including benchmark-only options."""
    return {**asdict(ablation.pipeline), "origin": ablation.origin}


# ---- Provenance: what a result depends on besides the ablation's own settings ----

def collect_provenance() -> dict:
    """Stored in the manifest and in every run file.

    Identifiers only: API keys and the service addresses from .env are never written.
    """
    # results/ is in .gitignore, so writing or keeping results does not make the code look changed.
    changes = git("status", "--porcelain")
    return {
        "git": {
            "commit": git("rev-parse", "HEAD"),
            # Uncommitted changes, untracked files included.
            "dirty": None if changes is None else changes != "",
        },
        "golden_file": scoring.GOLDEN_FILE.name,
        "golden_sha256": scoring.golden_sha256(),
        "llm": llm_info(),
        "jev_model": os.getenv("JEV_MODEL", "").strip() or None,
    }


def llm_info() -> dict | None:
    """Which LLM answered. None when the LLM settings in .env are incomplete."""
    try:
        api_url, model, _api_key = llm_settings()
    except ValueError:
        return None
    return {
        # LLM_PROVIDER as set in the environment. None means the default provider.
        "provider": os.getenv("LLM_PROVIDER", "").strip().lower() or None,
        "api_url": api_url,
        "model": model,
    }


def git(*arguments: str) -> str | None:
    """The output of a git command in this repository, or None if it could not run."""
    try:
        result = subprocess.run(["git", "-C", str(REPO_DIR), *arguments], capture_output=True, text=True)
    except OSError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


# ---- Helpers ----

def now() -> str:
    """Local time with its UTC offset, such as 2026-11-19T14:30:00.123456+01:00."""
    return datetime.now().astimezone().isoformat()


def save(path: Path, value: dict) -> None:
    """Writes `value` as pretty JSON. Goes through a temporary file, so a results file is never half-written."""
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    for attempt in range(8):
        try:
            os.replace(temporary, path)
            return
        except PermissionError as error:
            if attempt == 7:
                raise PermissionError(
                    f"Could not replace benchmark result '{path}' after 8 attempts. "
                    "Close programs that may be holding the file open and retry."
                ) from error
            time.sleep(min(0.1 * (2 ** attempt), 1.0))


def main() -> None:
    load_dotenv()
    config = load_config()
    names = config.benchmark.ablations
    ablations = {name: config.ablations[name] for name in names}
    reference = config.benchmark.reference or names[0]
    run_matrix(ablations, reference, config.benchmark.limit)


if __name__ == "__main__":
    main()
