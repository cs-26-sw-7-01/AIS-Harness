"""Statistics and charts for one ablation, over all its runs. Pass the ablation directory:

    python analysis/plot_run.py results/<matrix>/<ablation>
    python analysis/plot_run.py <matrix>/<ablation>        # relative to results/

The runs of an ablation are repeats of the same configuration. The tables and charts pool
the questions of all runs, and the chart per question shows the mean over the runs. Passing
one run directory (<ablation>/run-01) analyses just that run.

The comparison between ablations is made by summarize.py.

Writes into the given directory:
    stats.txt                  p50 / p95 tables for stages, LLM calls, DB queries and paths
    time_per_question.png      where the time went in each question
    stage_times.png            p50 and p95 per pipeline stage
    paths.png                  time and accuracy for cache reuse vs. newly generated SQL
    llm_calls.png              p50 and p95 per kind of LLM call
    token_usage_per_question.png total LLM + Jev tokens per question in run order
    <y>_per_<x>.png            the free scatter plot, see X_FIELD / Y_FIELD
"""

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from plot_tokens import plot_token_usage

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

# Free scatter plot. Any per-question number works, as a dotted path into the record:
#   "index", "time.total_ms", "time.stages.jev", "llm.calls", "llm.total_ms",
#   "db.total_ms", "cache.qdrant_candidates", "cache.qdrant_top_similarity", "validation.retries" ...
# Booleans become 0/1. "cache_hits" is derived: qdrant_hit + jev_hit (0, 1 or 2).
X_FIELD = "index"
Y_FIELD = "time.total_ms"

# ---- Look ----
# Categorical slots in fixed order, checked for colour-blind separation.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
OTHER = "#b4b2ab"  # neutral for "other" / unaccounted time
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_MUTED = "#52514e"
GRID = "#e6e5e1"

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT_MUTED,
    "axes.titlecolor": TEXT,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": TEXT_MUTED,
    "ytick.color": TEXT_MUTED,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.frameon": False,
    "font.size": 10,
})

# Pipeline stages in the order they run, for the tables.
STAGE_ORDER = ["embed_question", "qdrant_search", "jev", "template_resolve", "plan_generation",
               "plan_resolve", "sql_generation", "sql_resolve", "validation", "db_query", "store_embed", "store_insert", "answer"]

# The stacked chart splits time by what was doing the work, not by stage: a stage like
# validation is mostly LLM calls and a DB query, and those should show up as such.
# 7 groups + "Other", so it stays within the 7 checked colours.
LLM_GROUPS = {
    "LLM: plan generation": {"generate_plan", "generate_sql"},
    "LLM: validation": {"decompose_question", "validate_sql", "validate_semantics"},
    "LLM: parameter extraction": {"extract_parameters"},
}
STAGE_WORK_GROUPS = {
    "Embedding + Qdrant": {"embed_question", "qdrant_search", "store_embed", "store_insert"},
    "Jev": {"jev"},
    # Only the part not spent in DB queries (the first lookup loads all vessel names).
    "Parameter resolution": {"plan_resolve", "sql_resolve", "template_resolve"},
}
WORK_ORDER = ["Embedding + Qdrant", "Jev", "LLM: plan generation", "Parameter resolution",
              "LLM: validation", "LLM: parameter extraction", "DB queries"]
PATH_LABELS = {
    "cache_reuse": "Cache reuse",
    "cache_fallback": "Cache fallback",
    "generated": "Generated",
    "unanswerable": "Unanswerable",
    "failed": "Failed",
}


# ---- Loading ----

def find_runs(name):
    """The directory and the complete runs in it: one run, or every run of an ablation."""
    if name:
        run_dir = Path(name) if Path(name).is_dir() else RESULTS_DIR / name
    else:
        runs = sorted(path for path in RESULTS_DIR.iterdir() if path.is_dir()) if RESULTS_DIR.exists() else []
        if not runs:
            sys.exit(f"no benchmark runs found in {RESULTS_DIR}")
        run_dir = runs[-1]
    paths = [run_dir / f"{run_dir.name}.json"] + sorted(run_dir.glob("run-*/run-*.json"))
    runs = [json.loads(path.read_text(encoding="utf-8")) for path in paths if path.exists()]
    runs = [data for data in runs if data["run"]["complete"]]
    if not runs:
        sys.exit(f"no complete runs in {run_dir}")
    return run_dir, runs


def pool(runs):
    """One run file for several repeats: the first run's settings and the summaries added up."""
    summary = {}
    for key in runs[0]["summary"]:
        values = [data["summary"].get(key) for data in runs]
        if key == "paths":
            summary[key] = dict(sum((Counter(value) for value in values), Counter()))
        else:
            summary[key] = None if None in values else sum(values)
    started_at = f"{runs[0]['run']['started_at']} (pooled over {len(runs)} runs)"
    return {"run": {**runs[0]["run"], "started_at": started_at}, "summary": summary,
            "questions": [q for data in runs for q in data["questions"]]}


def get_field(record, field):
    """A number from a question record by dotted path, or None if it isn't there."""
    if field == "cache_hits":
        return int(record["cache"]["qdrant_hit"]) + int(record["cache"]["jev_hit"])
    value = record
    for key in field.split("."):
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    if isinstance(value, bool):
        return int(value)
    return value if isinstance(value, (int, float)) else None


# ---- Statistics ----

def describe(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return None
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
        "sum": float(values.sum()),
    }


def nested_ms(question, kind, stages):
    """Time spent in LLM calls or DB queries ("llm" / "db") made inside the given stages."""
    return sum(item["ms"] for item in question[kind]["detail"] if item["stage"] in stages)


def stage_stats(questions):
    """Per stage: time in the questions where it ran, its share of all time,
    and how much of the stage was spent waiting on LLM calls and DB queries."""
    total = sum(q["time"]["total_ms"] for q in questions)
    names = STAGE_ORDER + sorted({s for q in questions for s in q["time"]["stages"]} - set(STAGE_ORDER))
    rows = {}
    for name in names + ["unaccounted"]:
        if name == "unaccounted":
            values = [q["time"]["unaccounted_ms"] for q in questions]
        else:
            values = [q["time"]["stages"][name] for q in questions if name in q["time"]["stages"]]
        stats = describe(values)
        if stats:
            stats["share"] = stats["sum"] / total if total else 0.0
            if name != "unaccounted" and stats["sum"]:
                stats["llm_share"] = sum(nested_ms(q, "llm", {name}) for q in questions) / stats["sum"]
                stats["db_share"] = sum(nested_ms(q, "db", {name}) for q in questions) / stats["sum"]
            rows[name] = stats
    return rows


def work_breakdown(question):
    """Split one question's time by what was doing the work. Values add up to total_ms."""
    stages = question["time"]["stages"]
    parts = {}
    for label, purposes in LLM_GROUPS.items():
        parts[label] = sum(c["ms"] for c in question["llm"]["detail"] if c["purpose"] in purposes)
    parts["DB queries"] = question["db"]["total_ms"]
    for label, names in STAGE_WORK_GROUPS.items():
        # Subtract LLM and DB time made inside these stages, it is already counted above.
        own = sum(stages.get(n, 0.0) for n in names)
        parts[label] = max(0.0, own - nested_ms(question, "llm", names) - nested_ms(question, "db", names))
    parts["Other"] = max(0.0, question["time"]["total_ms"] - sum(parts.values()))
    return parts


def grouped_stats(items, key, value):
    groups = {}
    for item in items:
        groups.setdefault(key(item), []).append(value(item))
    return {name: describe(values) for name, values in groups.items()}


def token_totals(summary, questions):
    """Use run totals when present, deriving them for results created by older versions."""
    totals = {}
    for field in ("input_tokens", "output_tokens"):
        value = summary.get(field)
        if value is None:
            known = [q.get("llm", {}).get(field) for q in questions]
            known = [count for count in known if isinstance(count, int)]
            value = sum(known) if known else None
        totals[field] = value

    all_tokens = summary.get("all_tokens")
    if all_tokens is None:
        known = [
            q.get("llm", {}).get("input_tokens") + q.get("llm", {}).get("output_tokens")
            for q in questions
            if isinstance(q.get("llm", {}).get("input_tokens"), int)
            and isinstance(q.get("llm", {}).get("output_tokens"), int)
        ]
        all_tokens = sum(known) if known else None
    totals["all_tokens"] = all_tokens
    return totals


def path_stats(questions):
    rows = {}
    for path in PATH_LABELS:
        subset = [q for q in questions if q["outcome"]["path"] == path]
        if not subset:
            continue
        stats = describe([q["time"]["total_ms"] for q in subset])
        judged = [q["outcome"]["correct"] for q in subset if q["outcome"]["correct"] is not None]
        stats["accuracy"] = sum(judged) / len(judged) if judged else None
        stats["llm_calls"] = float(np.mean([q["llm"]["calls"] for q in subset]))
        rows[path] = stats
    return rows


# ---- Text report ----

def table(title, rows, columns):
    """rows: {label: stats}; columns: [(header, key, format)]"""
    label_width = max([len(title)] + [len(label) for label in rows]) + 2
    header = f"{title:<{label_width}}" + "".join(f"{h:>11}" for h, _, _ in columns)
    lines = [header, "-" * len(header)]
    for label, stats in rows.items():
        cells = []
        for _, key, fmt in columns:
            value = stats.get(key)
            cells.append(f"{'-' if value is None else format(value, fmt):>11}")
        lines.append(f"{label:<{label_width}}" + "".join(cells))
    return "\n".join(lines)


TIME_COLUMNS = [("n", "n", "d"), ("mean ms", "mean", ",.0f"), ("p50 ms", "p50", ",.0f"),
                ("p95 ms", "p95", ",.0f"), ("max ms", "max", ",.0f")]


def report(data, questions, stages, paths, llm, db):
    run, summary = data["run"], data["summary"]
    config = run["config"]
    tokens = token_totals(summary, questions)
    total = describe([q["time"]["total_ms"] for q in questions])
    llm_ms = sum(q["llm"]["total_ms"] for q in questions)
    db_ms = sum(q["db"]["total_ms"] for q in questions)
    all_ms = total["sum"] if total else 0

    parts = [
        f"Run {run['started_at']}" + ("" if run["complete"] else "  (INCOMPLETE)"),
        "Config: " + ", ".join(f"{k}={v}" for k, v in config.items()),
        f"LLM: {(run.get('llm') or {}).get('model', '?')}   Jev: {run.get('jev_model') or 'default'}",
        "",
        f"Questions {summary['questions']}: {summary['correct']} correct, "
        f"{summary['succeeded'] - summary['correct']} wrong, {summary['failed']} failed",
        f"Cache: {summary['qdrant_hits']} Qdrant hits, {summary['jev_hits']} Jev hits, "
        f"{summary['templates_stored']} templates stored",
        f"LLM calls {summary['llm_calls']}, validation retries {summary['validation_retries']}",
        "Tokens: " + ", ".join(
            f"{label} {value:,}" if value is not None else f"{label} n/a"
            for label, value in (("input", tokens["input_tokens"]),
                                 ("output", tokens["output_tokens"]),
                                 ("all", tokens["all_tokens"]))
        ),
        "",
    ]
    if total:
        parts += [
            f"Time per question: mean {total['mean']:,.0f} ms, p50 {total['p50']:,.0f} ms, "
            f"p95 {total['p95']:,.0f} ms, max {total['max']:,.0f} ms",
            f"Inside LLM calls: {llm_ms / all_ms:.0%} of all time.  Inside DB queries: {db_ms / all_ms:.0%}.",
            "",
        ]
    parts += [
        table("Stage", stages, TIME_COLUMNS + [("share", "share", ".1%"),
                                               ("in LLM", "llm_share", ".0%"), ("in DB", "db_share", ".0%")]),
        "",
        table("Path", {PATH_LABELS[p]: s for p, s in paths.items()},
              TIME_COLUMNS + [("accuracy", "accuracy", ".0%"), ("LLM calls", "llm_calls", ".1f")]),
        "",
        table("LLM call", llm, TIME_COLUMNS + [("total ms", "sum", ",.0f")]),
        "",
        table("DB query", db, TIME_COLUMNS + [("total ms", "sum", ",.0f")]),
    ]
    failures = [q for q in questions if q["outcome"]["status"] == "error"]
    if failures:
        parts += ["", "Failures:"]
        parts += [f"  {q['id']} in {q['outcome']['failed_stage'] or '?'}: "
                  f"{(q['outcome']['error'] or '').splitlines()[0][:120]}" for q in failures]
    return "\n".join(parts) + "\n"


# ---- Charts ----

def seconds_axis(ax, axis="y"):
    formatter = plt.FuncFormatter(lambda v, _: f"{v / 1000:g} s")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(formatter)


def caption(config):
    return (f"candidates {config['qdrant_candidate_limit']} · threshold {config['qdrant_threshold']:.2f} · "
            f"validate {config['validate']}")


def title(ax, text, note):
    """Bold title with a muted one-line note directly under it."""
    ax.set_title(text, pad=22)
    ax.text(0, 1.015, note, transform=ax.transAxes, fontsize=8, color=TEXT_MUTED, va="bottom")


def save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def plot_time_per_question(runs, config, path):
    """Stacked bars: one per question, split by what was doing the work.

    `runs` is one list of questions per run; each bar is the mean over the runs."""
    count = min(len(questions) for questions in runs)
    fig, ax = plt.subplots(figsize=(max(9, count * 0.22), 5.2))
    x = np.arange(1, count + 1)
    bottom = np.zeros(count)
    handles = []
    breakdowns = []
    for i in range(count):
        parts = [work_breakdown(questions[i]) for questions in runs]
        breakdowns.append({label: np.mean([part[label] for part in parts]) for label in parts[0]})
    # Colours are tied to the group, not to which groups happen to be present.
    for label, color in zip(WORK_ORDER + ["Other"], SERIES + [OTHER]):
        heights = np.array([b[label] for b in breakdowns])
        if not heights.any():
            continue
        # The white edge gives the 2px gap between stacked segments.
        ax.bar(x, heights, bottom=bottom, width=0.72, color=color, edgecolor=SURFACE, linewidth=1)
        bottom += heights
        handles.append(Patch(color=color, label=label))

    # Mark questions that went wrong in most runs, with a symbol so it isn't colour alone.
    for i, (xi, top) in enumerate(zip(x, bottom)):
        outcomes = [questions[i]["outcome"] for questions in runs]
        symbol = ""
        if sum(o["status"] == "error" for o in outcomes) > len(runs) / 2:
            symbol = "!"
        elif sum(o["correct"] is False for o in outcomes) > len(runs) / 2:
            symbol = "✗"
        if symbol:
            ax.annotate(symbol, (xi, top), xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8, color=TEXT_MUTED)

    title(ax, f"What the time is spent on, per question (mean of {len(runs)} runs)",
          caption(config) + "   ✗ wrong in most runs · ! failed in most runs")
    ax.set_xlabel("Question (run order)")
    ax.set_xlim(0.3, count + 0.7)
    ax.set_xticks(x[::5] if len(x) > 20 else x)
    seconds_axis(ax)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    ax.legend(handles=handles[::-1], loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    save(fig, path)


def p50_p95_bars(ax, rows, color):
    """Horizontal bar at p50 with a thin line out to the p95 dot."""
    labels = list(rows)
    y = np.arange(len(labels))
    p50 = [rows[label]["p50"] for label in labels]
    p95 = [rows[label]["p95"] for label in labels]
    ax.barh(y, p50, height=0.55, color=color, label="p50")
    ax.hlines(y, p50, p95, color=TEXT_MUTED, linewidth=1.5)
    ax.plot(p95, y, "o", color=TEXT_MUTED, markersize=5, label="p95")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    seconds_axis(ax, "x")
    ax.set_xlim(left=0)


def plot_stage_times(stages, config, path):
    rows = {name: s for name, s in sorted(stages.items(), key=lambda item: -item[1]["sum"])}
    def label(name, s):
        # Say when a stage is mostly waiting on something else, e.g. validation on its DB query.
        inside = [f"{s[key]:.0%} {kind}" for key, kind in (("db_share", "DB"), ("llm_share", "LLM"))
                  if s.get(key, 0) >= 0.1]
        detail = f"{s['share']:.0%} of time, n={s['n']}" + "".join(f", {part}" for part in inside)
        return f"{name}  ({detail})"
    labels = {name: label(name, s) for name, s in rows.items()}
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(rows) + 1.6))
    p50_p95_bars(ax, {labels[name]: s for name, s in rows.items()}, SERIES[0])
    title(ax, "Time per stage, in the questions where it ran", caption(config) + "   bar = p50 · dot = p95")
    ax.legend(loc="lower right")
    save(fig, path)


def plot_paths(paths, config, path):
    """Two small charts, since time and accuracy don't share a scale."""
    names = list(paths)
    labels = [f"{PATH_LABELS[p]}\n(n={paths[p]['n']})" for p in names]
    fig, (time_ax, acc_ax) = plt.subplots(1, 2, figsize=(10, 0.5 * len(names) + 2.2),
                                          gridspec_kw={"width_ratios": [3, 2]}, sharey=True)
    p50_p95_bars(time_ax, dict(zip(labels, (paths[p] for p in names))), SERIES[0])
    time_ax.set_title("Time per question")
    time_ax.legend(loc="lower right")

    y = np.arange(len(names))
    accuracy = [paths[p]["accuracy"] for p in names]
    acc_ax.barh(y, [a or 0 for a in accuracy], height=0.55, color=SERIES[2])
    for yi, a in zip(y, accuracy):
        acc_ax.annotate("n/a" if a is None else f"{a:.0%}", (a or 0, yi), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=9, color=TEXT)
    acc_ax.set_xlim(0, 1.15)
    acc_ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}" if v <= 1 else ""))
    acc_ax.grid(axis="y", visible=False)
    acc_ax.set_axisbelow(True)
    acc_ax.set_title("Correct answers")
    fig.suptitle(caption(config), x=0.01, ha="left", y=1.03, fontsize=8, color=TEXT_MUTED)
    save(fig, path)


def plot_llm_calls(llm, config, path):
    rows = {f"{name}  (n={s['n']}, {s['sum'] / 1000:,.0f} s total)": s
            for name, s in sorted(llm.items(), key=lambda item: -item[1]["sum"])}
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(rows) + 1.6))
    p50_p95_bars(ax, rows, SERIES[1])
    title(ax, "LLM call latency by purpose", caption(config) + "   bar = p50 · dot = p95")
    ax.legend(loc="lower right")
    save(fig, path)


def plot_scatter(questions, config, run_dir):
    """The free X/Y plot, with an exponential fit y = A * e^(-k x)."""
    points = [(get_field(q, X_FIELD), get_field(q, Y_FIELD), q["outcome"]["correct"]) for q in questions]
    points = [p for p in points if p[0] is not None and p[1] is not None]
    if not points:
        print(f"skipping scatter: no questions with both '{X_FIELD}' and '{Y_FIELD}'")
        return
    x = np.array([p[0] for p in points], dtype=float)
    y = np.array([p[1] for p in points], dtype=float)

    fig, ax = plt.subplots(figsize=(9, 5))
    # Correctness uses shape as well as colour.
    for label, wanted, color, marker in [("correct", True, SERIES[0], "o"),
                                         ("wrong", False, SERIES[1], "X"),
                                         ("failed", None, OTHER, "s")]:
        mask = np.array([p[2] is wanted for p in points])
        if mask.any():
            ax.scatter(x[mask], y[mask], color=color, marker=marker, s=40, alpha=0.85,
                       edgecolor=SURFACE, linewidth=1, zorder=3, label=label)

    positive = y > 0
    if positive.sum() >= 2 and np.unique(x[positive]).size >= 2:
        slope, intercept = np.polyfit(x[positive], np.log(y[positive]), 1)
        a, k = np.exp(intercept), -slope
        xx = np.linspace(x.min(), x.max(), 200)
        ax.plot(xx, a * np.exp(-k * xx), color=TEXT_MUTED, linewidth=1.5,
                label=f"fit: y = {a:,.1f} · e^(−{k:.3f}x)")

    title(ax, f"{Y_FIELD} by {X_FIELD}", caption(config))
    ax.set_xlabel(X_FIELD)
    ax.set_ylabel(Y_FIELD)
    ax.set_ylim(bottom=0)
    if Y_FIELD.endswith("_ms"):
        seconds_axis(ax)
        ax.set_ylabel(Y_FIELD.removesuffix("_ms") + " (s)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    save(fig, run_dir / f"{Y_FIELD.replace('.', '_')}_per_{X_FIELD.replace('.', '_')}.png")


def main():
    run_dir, runs = find_runs(sys.argv[1] if len(sys.argv) > 1 else None)
    data = pool(runs)
    questions = data["questions"]
    if not questions:
        sys.exit("the run has no questions yet")
    config = data["run"]["config"]

    stages = stage_stats(questions)
    paths = path_stats(questions)
    llm_calls = [call for q in questions for call in q["llm"]["detail"]]
    llm = grouped_stats(llm_calls, lambda call: call["purpose"], lambda call: call["ms"])
    db_queries = [query for q in questions for query in q["db"]["detail"]]
    db = grouped_stats(db_queries, lambda query: query["purpose"], lambda query: query["ms"])

    text = report(data, questions, stages, paths, llm, db)
    print(text)
    (run_dir / "stats.txt").write_text(text, encoding="utf-8")

    plot_time_per_question([data["questions"] for data in runs], config, run_dir / "time_per_question.png")
    plot_stage_times(stages, config, run_dir / "stage_times.png")
    plot_paths(paths, config, run_dir / "paths.png")
    if llm:
        plot_llm_calls(llm, config, run_dir / "llm_calls.png")
    plot_scatter(questions, config, run_dir)
    plot_token_usage(questions, run_dir / "token_usage_per_question.png")


if __name__ == "__main__":
    main()
