"""The mean of every ablation's runs in one benchmark matrix. Pass the matrix directory:

    python analysis/mean_runs.py results/<time>
    python analysis/mean_runs.py <time>          # a directory name under results/

Set how many runs an ablation gets with `repeats = 10` in its [ablations.<name>] table in
config.toml.

For each run it computes a few numbers from the run file, then for each ablation the mean,
the standard deviation (n - 1) and the lowest and highest value over its runs. Incomplete runs
are left out. Writes runs_mean.txt and runs_mean.json into the matrix directory.

summarize.py gives the same mean accuracy, plus confidence intervals and the comparison with
the reference.
"""

import json
import statistics
import sys

import results

# (key, label, how it is shown)
METRICS = [
    ("accuracy", "accuracy", "percent"),
    ("error_rate", "errors", "percent"),
    ("unanswerable_rate", "unanswerable", "percent"),
    ("cache_reuse_rate", "reuse", "percent"),
    ("latency_mean_ms", "mean ms", "number"),
    ("latency_median_ms", "median ms", "number"),
    ("llm_calls_per_question", "LLM calls/q", "decimal"),
    ("tokens_per_question", "tokens/q", "number"),
    ("run_seconds", "run s", "number"),
]


def share(questions, test):
    return sum(1 for q in questions if test(q)) / len(questions)


def run_metrics(data):
    """The numbers for one complete run."""
    questions = data["questions"]
    latencies = [q["time"]["total_ms"] for q in questions]
    all_tokens = data["summary"].get("all_tokens")
    return {
        "accuracy": share(questions, lambda q: q["outcome"]["passed"]),
        "error_rate": share(questions, lambda q: q["outcome"]["status"] == "error"),
        "unanswerable_rate": share(questions, lambda q: q["outcome"]["path"] == "unanswerable"),
        "cache_reuse_rate": share(questions, lambda q: q["outcome"]["path"] == "cache_reuse"),
        "latency_mean_ms": statistics.fmean(latencies),
        "latency_median_ms": statistics.median(latencies),
        "llm_calls_per_question": statistics.fmean(q["llm"]["calls"] for q in questions),
        # None when the LLM provider did not report token counts.
        "tokens_per_question": all_tokens / len(questions) if all_tokens is not None else None,
        "run_seconds": data["run"]["total_ms"] / 1000,
    }


def describe(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return {
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else None,
        "min": min(values),
        "max": max(values),
    }


def summarize(matrix_dir):
    run_files, warnings = results.load_runs(matrix_dir)
    if not run_files:
        sys.exit(f"no complete runs (<ablation>/run-NN/run-NN.json) in {matrix_dir}")
    ablations = {}
    for name, runs in run_files.items():
        per_run = [{"run": f"run-{data['run']['run']:02}", **run_metrics(data)} for data in runs]
        ablations[name] = {
            "runs": len(per_run),
            "mean": {key: describe(run[key] for run in per_run) for key, _, _ in METRICS},
            "per_run": per_run,
        }
    return ablations, warnings


def show(value, kind):
    if value is None:
        return "-"
    if kind == "percent":
        return f"{value * 100:.1f}%"
    if kind == "decimal":
        return f"{value:.2f}"
    return f"{value:,.0f}"


def table(rows):
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in rows]
    lines.insert(1, "  ".join("-" * width for width in widths))
    return "\n".join(lines)


def report(matrix_dir, ablations, warnings):
    header = ["ablation", "runs"] + [label for _, label, _ in METRICS]
    means = [header]
    spread = [header]
    for name, ablation in ablations.items():
        stats = ablation["mean"]
        means.append([name, str(ablation["runs"])] + [
            show(stats[key] and stats[key]["mean"], kind) for key, _, kind in METRICS])
        spread.append([name, str(ablation["runs"])] + [
            show(stats[key] and stats[key]["std"], kind) for key, _, kind in METRICS])

    parts = [f"Mean over runs: {matrix_dir}", "", table(means), "",
             "Standard deviation over runs (- with a single run):", "", table(spread)]
    if warnings:
        parts += ["", "Warnings:", *(f"  {warning}" for warning in warnings)]
    for name, ablation in ablations.items():
        parts += ["", f"{name}, per run:", ""]
        rows = [["run"] + [label for _, label, _ in METRICS]]
        rows += [[run["run"]] + [show(run[key], kind) for key, _, kind in METRICS] for run in ablation["per_run"]]
        parts.append(table(rows))
    return "\n".join(parts) + "\n"


def main():
    if len(sys.argv) != 2 or sys.argv[1] in ("-h", "--help"):
        sys.exit(__doc__)
    matrix_dir = results.find_matrix(sys.argv[1])
    ablations, warnings = summarize(matrix_dir)
    text = report(matrix_dir, ablations, warnings)
    (matrix_dir / "runs_mean.json").write_text(json.dumps(ablations, indent=2) + "\n", encoding="utf-8")
    (matrix_dir / "runs_mean.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"Written to {matrix_dir / 'runs_mean.txt'} and runs_mean.json")


if __name__ == "__main__":
    main()
