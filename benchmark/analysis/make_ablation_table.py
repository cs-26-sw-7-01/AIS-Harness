#!/usr/bin/env python3
"""
Aggregate all four ablation configurations into the four LaTeX table rows.

Expected layout:

    claude_ablation/
        validation_plan/       run-01/run-01.json ... run-05/run-05.json
        no_validation_plan/    ...
        validation_direct/     ...
        no_validation_direct/  ...

Usage:
    python make_ablation_table.py claude_ablation

Every cell is "mean $\\pm$ 95% CI" over the runs (Student t, n-1 degrees of freedom).
Rows are printed in table order:
    Plan/On, Plan/Off, Direct/On, Direct/Off
The no-cache baseline row is not produced, and "Savings (%)" is "--" because it
needs that baseline.
"""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

# Two-sided 95% Student-t critical values by degrees of freedom
T_95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
        7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def load_runs(directory: Path):
    files = sorted(directory.glob("run-*/run-*.json"))
    runs = []
    for f in files:
        with open(f) as fh:
            data = json.load(fh)
        if not data["run"].get("complete", False):
            print(f"WARNING: {f} is not marked complete, skipping", file=sys.stderr)
            continue
        runs.append((f, data))
    return runs


def recount_tokens(data):
    """Recompute total tokens from per-question details (LLM calls + Jev calls)."""
    total = 0
    for q in data["questions"]:
        for call in q["llm"]["detail"]:
            total += (call.get("input_tokens") or 0) + (call.get("output_tokens") or 0)
        jev = q["cache"].get("jev")
        if jev:
            total += (jev.get("input_tokens") or 0) + (jev.get("output_tokens") or 0)
    return total


def run_metrics(f: Path, data):
    s = data["summary"]
    n = s["questions"]
    tokens = s["all_tokens"]

    recount = recount_tokens(data)
    if recount != tokens:
        print(f"WARNING: {f}: summary all_tokens={tokens} but per-question "
              f"recount={recount}", file=sys.stderr)

    return {
        "tokens": tokens,
        "tok_per_q": tokens / n,
        "tok_per_correct": tokens / s["correct"] if s["correct"] else float("nan"),
        "accuracy": 100 * s["correct"] / n,
        "cached": 100 * s["paths"].get("cache_reuse", 0) / n,
        "retries": s["validation_retries"],
    }


def mean_ci(values):
    m = statistics.mean(values)
    if len(values) < 2:
        return m, float("nan")
    sd = statistics.stdev(values)
    t = T_95.get(len(values) - 1, 1.96)
    return m, t * sd / math.sqrt(len(values))


def fmt(values, decimals):
    m, ci = mean_ci(values)
    return f"{m:.{decimals}f} $\\pm$ {ci:.{decimals}f}"


def build_row(directory: Path):
    runs = load_runs(directory)
    if not runs:
        print(f"WARNING: no complete runs in {directory}, skipping", file=sys.stderr)
        return None

    cfg0 = runs[0][1]["run"]["config"]
    for f, d in runs:
        c = d["run"]["config"]
        if (c["sql_generation"], c["validate"], c["cache"]) != \
           (cfg0["sql_generation"], cfg0["validate"], cfg0["cache"]):
            print(f"WARNING: {f} has a different config than the first run", file=sys.stderr)

    per_run = [run_metrics(f, d) for f, d in runs]
    col = lambda k: [r[k] for r in per_run]

    cells = [
        fmt(col("tokens"), 0),
        "--",                                  # savings: needs no-cache baseline
        fmt(col("tok_per_q"), 0),
        fmt(col("tok_per_correct"), 0),
        fmt(col("accuracy"), 1),
        fmt(col("cached"), 1),
        "0" if not cfg0["validate"] else fmt(col("retries"), 1),
    ]

    sql_gen = cfg0["sql_generation"].capitalize()
    validation = "On" if cfg0["validate"] else "Off"
    cache = "On" if cfg0["cache"] else "Off"
    row = f"{sql_gen:<6} & {validation:<3} & {cache:<3} & " + " & ".join(cells) + r" \\"

    print(f"% {directory.name}: {len(runs)} runs", file=sys.stderr)
    for (f, _), r in zip(runs, per_run):
        print(f"%   {f.name}: tokens={r['tokens']}  acc={r['accuracy']:.1f}%  "
              f"cached={r['cached']:.1f}%  retries={r['retries']}", file=sys.stderr)

    # Sort key: Plan before Direct, validation On before Off
    sort_key = (0 if cfg0["sql_generation"] == "plan" else 1,
                0 if cfg0["validate"] else 1)
    return sort_key, row


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="parent directory, e.g. claude_ablation")
    args = ap.parse_args()

    subdirs = sorted(p for p in args.root.iterdir() if p.is_dir())
    if not subdirs:
        sys.exit(f"No subdirectories found in {args.root}")

    rows = [r for r in (build_row(d) for d in subdirs) if r is not None]
    if not rows:
        sys.exit("No complete runs found.")

    for _, row in sorted(rows, key=lambda x: x[0]):
        print(row)


if __name__ == "__main__":
    main()