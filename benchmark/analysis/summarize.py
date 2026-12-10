"""Compares the ablations of one benchmark matrix. Pass the matrix directory:

    python analysis/summarize.py results/<time>
    python analysis/summarize.py <time> --reference no_validation

Writes summary.txt and summary.json into the matrix directory. Per ablation: mean accuracy with
a 95% interval over runs, the difference from the reference with a paired bootstrap, errors,
cache reuse, latency and calls per question; then accuracy per question category.

Pass/fail is taken from the run files, as the benchmark scored it during the run. Running this
again on the same files always gives the same summary.
"""

import argparse
import json
from datetime import datetime

import results
import stats
from categories import BREAKDOWNS


# ---- Scoring each question once ----

def scored(question):
    """The numbers the summary needs from one question in a run file."""
    return {
        "passed": question["outcome"]["passed"],
        "error": question["outcome"]["status"] == "error",
        "unanswerable": question["outcome"]["path"] == "unanswerable",
        "reused": question["outcome"]["path"] == "cache_reuse",
        "ms": question["time"]["total_ms"],
        "llm_calls": question["llm"]["calls"],
        "jev_called": "jev" in question["time"]["stages"],
    }


def by_question(run_file):
    """One run as {question id: scored question}."""
    return {question["id"]: scored(question) for question in run_file["questions"]}


# ---- Comparing ablations ----

def pass_rates(runs):
    """Per question, the share of runs it passed in. `runs` is a list of by_question() dicts."""
    counts = {}
    for run in runs:
        for question_id, question in run.items():
            passed, total = counts.get(question_id, (0, 0))
            counts[question_id] = (passed + question["passed"], total + 1)
    return {question_id: passed / total for question_id, (passed, total) in counts.items()}


def summarize(name, config, runs, reference_runs=None):
    """One ablation's row in the summary. `reference_runs` is None for the reference itself."""
    questions = [question for run in runs for question in run.values()]

    def share(key):
        return stats.mean([float(question[key]) for question in questions])

    accuracy_per_run = [stats.mean([float(q["passed"]) for q in run.values()]) for run in runs]
    latencies = [question["ms"] for question in questions]

    vs_reference = None
    if reference_runs is not None:
        own, theirs = pass_rates(runs), pass_rates(reference_runs)
        differences = [rate - theirs[question_id] for question_id, rate in own.items() if question_id in theirs]
        if differences:
            vs_reference = stats.paired_bootstrap(differences)

    return {
        "name": name,
        "config": config,
        "runs": len(runs),
        "questions": max((len(run) for run in runs), default=0),
        "accuracy_per_run": accuracy_per_run,
        "accuracy_mean": stats.mean(accuracy_per_run),
        "accuracy_ci95": stats.t_interval(accuracy_per_run),
        "error_rate": share("error"),
        "unanswerable_rate": share("unanswerable"),
        "cache_reuse_rate": share("reused"),
        "latency_mean_ms": stats.mean(latencies),
        "latency_median_ms": stats.median(latencies),
        "llm_calls_per_question": stats.mean([float(question["llm_calls"]) for question in questions]),
        "jev_calls_per_question": share("jev_called"),
        "vs_reference": vs_reference,
    }


def compare(ablations, configs, reference):
    """The reference first, then the others by name, each compared with the reference."""
    rows = [summarize(reference, configs[reference], ablations[reference])]
    for name in sorted(ablations):
        if name != reference:
            rows.append(summarize(name, configs[name], ablations[name], ablations[reference]))
    return rows


def breakdowns(golden, ablations):
    """Accuracy per question category, for each way of categorising."""
    rates = {name: pass_rates(runs) for name, runs in ablations.items()}
    tables = []
    for by, categorize in BREAKDOWNS:
        ids_by_category = {}
        for question in golden:
            # Leave out questions that were not run, as with --limit.
            if any(question["id"] in ablation_rates for ablation_rates in rates.values()):
                ids_by_category.setdefault(categorize(question), []).append(question["id"])
        categories = []
        for category in sorted(ids_by_category):
            ids = ids_by_category[category]
            categories.append({
                "category": category,
                "questions": len(ids),
                "accuracy": {name: stats.mean([r[i] for i in ids if i in r]) for name, r in sorted(rates.items())},
            })
        tables.append({"by": by, "categories": categories})
    return tables


# ---- Reading the matrix ----

def pick_reference(requested, manifest, names):
    """The one asked for, else the one the matrix was started with, else the first by name."""
    reference = requested or (manifest or {}).get("reference") or min(names)
    if reference not in names:
        raise SystemExit(f"reference ablation '{reference}' has no complete runs here, found: {', '.join(sorted(names))}")
    return reference


def check(manifest, run_files, warnings):
    """Warnings about runs that are missing or made with another golden set."""
    planned = (manifest or {}).get("repeats", {})
    for name, runs in sorted(run_files.items()):
        if name in planned and len(runs) != planned[name]:
            warnings.append(f"{name} has {len(runs)} complete runs, {planned[name]} were planned")
    golden_sha256 = results.golden_sha256()
    other = sum(run["run"]["golden_sha256"] != golden_sha256 for runs in run_files.values() for run in runs)
    if other:
        warnings.append(f"{other} runs were made with a different version of the golden set than the one in the repository now")


def build(matrix_dir, requested_reference=None):
    manifest = results.load_manifest(matrix_dir)
    run_files, warnings = results.load_runs(matrix_dir)
    if not run_files:
        raise SystemExit(f"no complete runs (<ablation>/run-NN/run-NN.json) in {matrix_dir}")
    check(manifest, run_files, warnings)

    ablations = {name: [by_question(run) for run in runs] for name, runs in run_files.items()}
    configs = {name: runs[0]["run"]["config"] for name, runs in run_files.items()}
    reference = pick_reference(requested_reference, manifest, ablations)
    return manifest, {
        "generated_at": datetime.now().astimezone().isoformat(),
        "reference": reference,
        "bootstrap_resamples": stats.BOOTSTRAP_RESAMPLES,
        "bootstrap_seed": stats.BOOTSTRAP_SEED,
        "warnings": warnings,
        "ablations": compare(ablations, configs, reference),
        "categories": breakdowns(results.golden_set(), ablations),
    }


# ---- summary.txt ----

def percent(value):
    return f"{value * 100:.1f}%"


def table(headers, rows):
    """First column left-aligned, the others right-aligned."""
    widths = [max(len(str(row[column])) for row in [headers, *rows]) for column in range(len(headers))]

    def line(cells):
        return "  ".join(
            f"{cell:<{width}}" if column == 0 else f"{cell:>{width}}"
            for column, (cell, width) in enumerate(zip(cells, widths))
        ).rstrip()

    lines = [line(headers)]
    lines.append("-" * len(lines[0]))
    lines += [line(row) for row in rows]
    return "\n".join(lines)


def provenance_lines(manifest):
    git = manifest.get("git", {})
    commit = (git.get("commit") or "unknown")[:12]
    dirty = {True: " with uncommitted changes", False: ""}.get(git.get("dirty"), ", working tree state unknown")
    limit = f" (only the first {manifest['question_limit']} questions)" if manifest.get("question_limit") else ""
    llm = manifest.get("llm") or {}
    return [
        f"Code: commit {commit}{dirty}. Golden set: {manifest['golden_file']} sha256 {manifest['golden_sha256'][:12]}{limit}.",
        f"LLM: {llm.get('provider') or 'unknown'} {llm.get('model', 'unknown')}. Jev: {manifest.get('jev_model') or 'default model'}.",
        f"Isolation: {manifest['isolation']}",
    ]


def ablation_row(ablation):
    interval = ablation["accuracy_ci95"]
    comparison = ablation["vs_reference"]
    if comparison:
        p = comparison["p_value"]
        versus = [
            f"{comparison['accuracy_difference'] * 100:+.1f} pp",
            f"[{comparison['ci95'][0] * 100:+.1f}, {comparison['ci95'][1] * 100:+.1f}]",
            "<0.001" if p < 0.001 else f"{p:.3f}",
        ]
    else:
        versus = ["reference", "-", "-"]
    return [
        ablation["name"],
        str(ablation["runs"]),
        percent(ablation["accuracy_mean"]),
        f"[{interval[0] * 100:.1f}, {interval[1] * 100:.1f}]" if interval else "-",
        *versus,
        percent(ablation["error_rate"]),
        percent(ablation["unanswerable_rate"]),
        percent(ablation["cache_reuse_rate"]),
        f"{ablation['latency_mean_ms']:.0f}",
        f"{ablation['latency_median_ms']:.0f}",
        f"{ablation['llm_calls_per_question']:.2f}",
        f"{ablation['jev_calls_per_question']:.2f}",
    ]


def legend(reference):
    return "\n".join([
        "accuracy     share of questions whose returned rows equal expected_data exactly; errors count as failures",
        "95% CI       Student's t interval over the per-run accuracies, needs at least 2 runs",
        f"vs {reference:<9} accuracy minus the reference's, in percentage points. Interval and two-sided p come from a",
        f"{'':13}paired bootstrap over questions on each question's pass rate across runs ({stats.BOOTSTRAP_RESAMPLES} resamples)",
        "errors       questions where the pipeline returned an error",
        "unanswerable questions the pipeline declined to answer (unknown value, or validation never passed)",
        "reuse        questions answered from a stored template",
        "LLM calls/q  chat-completion calls per question; Jev is counted separately",
    ])


def category_table(breakdown, names):
    headers = [f"Accuracy by {breakdown['by']}", "questions", *names]
    rows = [
        [row["category"], str(row["questions"]), *(percent(row["accuracy"][name]) for name in names)]
        for row in breakdown["categories"]
    ]
    return table(headers, rows)


def render(matrix_dir, manifest, summary):
    parts = [f"Benchmark matrix {matrix_dir.name}"]
    if manifest:
        parts += provenance_lines(manifest)
    headers = ["Ablation", "runs", "accuracy", "95% CI", f"vs {summary['reference']}", "95% CI", "p", "errors", "unanswerable",
               "reuse", "mean ms", "median ms", "LLM calls/q", "Jev calls/q"]
    parts += ["", table(headers, [ablation_row(a) for a in summary["ablations"]]), "", legend(summary["reference"])]

    names = [ablation["name"] for ablation in summary["ablations"]]
    for breakdown in summary["categories"]:
        parts += ["", category_table(breakdown, names)]
    if summary["warnings"]:
        parts += ["", "Warnings:", *(f"  {warning}" for warning in summary["warnings"])]
    return "\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("matrix", help="a results/<time> directory or its name")
    parser.add_argument("--reference", help="the ablation to compare against (default: the one the benchmark was started with)")
    arguments = parser.parse_args()

    matrix_dir = results.find_matrix(arguments.matrix)
    manifest, summary = build(matrix_dir, arguments.reference)
    text = render(matrix_dir, manifest, summary)
    (matrix_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (matrix_dir / "summary.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"Summary written to {matrix_dir / 'summary.txt'}")


if __name__ == "__main__":
    main()
