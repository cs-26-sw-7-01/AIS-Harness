"""The numbers and charts of a scaling experiment, from its request logs. scale_experiment.py runs it at
the end; run it again to redraw the charts of an earlier run, for example after changing a chart:

    uv run deploy/qos/scale_report.py deploy/qos/results/scale-<time>

It reads manifest.json and requests-<copies>c-r<repeat>.csv in that directory and writes:

    summary.csv      one row per copy count, repeat and step: the tidy table the charts are drawn
                     from, to plot or tabulate in the paper with any tool
    summary.json     the same, plus the means over the repeats
    report.md        the tables, for reading
    fig_*.pdf/.png   the charts, sized for one IEEE column (3.5 in), the PDFs for LaTeX

A step's first SETTLE_SECONDS are left out of its numbers: the users are still starting, and each
waits up to the longest pause before its first question.
"""

import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, PercentFormatter

SETTLE_SECONDS = 60
NEW_PATHS = ("generated", "cache_fallback")
# Stages grouped by what does the work, in the order a question meets them (src/pipeline.py).
STAGE_GROUPS = {
    "Retrieval": ("embed_question", "qdrant_search"),
    "Jev": ("jev",),
    "LLM": ("plan_generation", "sql_generation", "validation"),
    "Database": ("db_query", "template_resolve", "plan_resolve", "sql_resolve"),
    "Store": ("store_embed", "store_insert"),
}

# Light chart surface and inks; categorical slots in fixed order (a copy count keeps its color).
SURFACE, INK, INK_SECONDARY, INK_MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRIDLINE, BASELINE, REFERENCE = "#e1e0d9", "#c3c2b7", "#898781"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a5cd0"]
COLUMN_WIDTH = 3.5  # inches, one IEEE column

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "pdf.fonttype": 42, "font.family": "serif"})


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    write_report(Path(sys.argv[1]))


def write_report(out: Path) -> None:
    manifest = json.loads((out / "manifest.json").read_text())
    runs = load_runs(out, manifest)
    if not runs:
        sys.exit(f"No request logs in {out}.")
    rows = [summarize_step(run, step, users, manifest["step_seconds"])
            for run in runs for step, users in enumerate(manifest["steps"])]
    write_csv(out / "summary.csv", rows)
    means = mean_over_repeats(rows)
    (out / "summary.json").write_text(json.dumps({"manifest": manifest, "steps": rows, "means": means}, indent=2))
    write_markdown(out / "report.md", manifest, means)

    copy_counts = sorted({row["copies"] for row in rows})
    colors = {copies: SLOTS[index % len(SLOTS)] for index, copies in enumerate(copy_counts)}
    draw_lines(out / "fig_throughput", means, "answers_per_s", "Answers per second", colors,
               offered=manifest)
    draw_latency(out / "fig_latency_p95", means, colors)
    draw_lines(out / "fig_errors", means, "error_share", "Failed requests", colors, percent=True,
               limit=(0.01, "QR6 limit, 1%"))
    draw_lines(out / "fig_db_wait_p95", means, "db_wait_p95_ms", "Wait for a database connection, p95 (ms)",
               colors)
    draw_reuse_over_time(out / "fig_reuse_over_time", runs, manifest, colors)
    draw_stages(out / "fig_stages", means, max(copy_counts))
    print(f"Report: {out / 'report.md'}")


# ---- Reading ----

def load_runs(out: Path, manifest: dict) -> list[dict]:
    runs = []
    for copies in manifest["copies"]:
        for repeat in range(1, manifest["repeat"] + 1):
            path = out / f"requests-{copies}c-r{repeat}.csv"
            if path.exists():
                with open(path, newline="", encoding="utf-8") as file:
                    requests = [parse(row) for row in csv.DictReader(file)]
                runs.append({"copies": copies, "repeat": repeat, "requests": requests})
    return runs


def parse(row: dict) -> dict:
    number = lambda value: float(value) if value not in ("", None) else None
    return {"sent_at": float(row["sent_at"]), "finished_at": float(row["finished_at"]),
            "seconds": float(row["seconds"]), "step": int(row["step"]), "users": int(row["users"]),
            "question_id": row["question_id"], "status": int(row["status"]), "path": row["path"],
            "llm_calls": number(row["llm_calls"]), "llm_tokens": number(row["llm_tokens"]),
            "jev_calls": number(row["jev_calls"]), "jev_tokens": number(row["jev_tokens"]),
            "db_wait_ms": number(row["db_wait_ms"]), "stages_ms": json.loads(row["stages_ms"] or "{}")}


# ---- Numbers ----

def summarize_step(run: dict, step: int, users: int, step_seconds: float) -> dict:
    """The step's numbers, over the requests sent after it settled and before it ended."""
    start, end = step * step_seconds + SETTLE_SECONDS, (step + 1) * step_seconds
    sent = [r for r in run["requests"] if start <= r["sent_at"] < end]
    ok = [r for r in sent if r["status"] == 200]
    reused = [r["seconds"] for r in ok if r["path"] == "cache_reuse"]
    new = [r["seconds"] for r in ok if r["path"] in NEW_PATHS]
    everything = [r["seconds"] for r in ok]
    stages = defaultdict(float)
    for r in ok:
        for group, names in STAGE_GROUPS.items():
            stages[group] += sum(r["stages_ms"].get(name, 0.0) for name in names)
    measured = max(end - start, 1e-9)
    return {
        "copies": run["copies"], "repeat": run["repeat"], "step": step, "users": users,
        "requests": len(sent), "answers": len(ok),
        "answers_per_s": round(sum(start <= r["finished_at"] < end for r in ok) / measured, 3),
        "error_share": round(1 - len(ok) / len(sent), 4) if sent else None,
        "reuse_share": round(len(reused) / len(ok), 4) if ok else None,
        "p50_s": quantile(everything, 0.50), "p95_s": quantile(everything, 0.95), "p99_s": quantile(everything, 0.99),
        "reused_n": len(reused), "reused_p50_s": quantile(reused, 0.50), "reused_p95_s": quantile(reused, 0.95),
        "new_n": len(new), "new_p50_s": quantile(new, 0.50), "new_p95_s": quantile(new, 0.95),
        "llm_tokens_per_q": mean([r["llm_tokens"] for r in ok]),
        "jev_tokens_per_q": mean([r["jev_tokens"] for r in ok]),
        "db_wait_p95_ms": quantile([r["db_wait_ms"] for r in ok if r["db_wait_ms"] is not None], 0.95),
        **{f"stage_{group.lower()}_ms": round(stages[group] / len(ok), 1) if ok else None for group in STAGE_GROUPS},
    }


def quantile(values: list[float], fraction: float) -> float | None:
    """The inclusive quantile, as in the benchmark's analysis; None with fewer than two values."""
    values = [v for v in values if v is not None]
    if len(values) < 2:
        return round(values[0], 3) if values else None
    return round(statistics.quantiles(values, n=100, method="inclusive")[round(fraction * 100) - 1], 3)


def mean(values: list) -> float | None:
    values = [v for v in values if v is not None]
    return round(statistics.fmean(values), 1) if values else None


def mean_over_repeats(rows: list[dict]) -> list[dict]:
    """One row per copy count and step: the mean of each number over the repeats, and for the
    plotted ones the lowest and highest repeat."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row["copies"], row["step"])].append(row)
    means = []
    for (copies, step), group in sorted(groups.items()):
        entry = {"copies": copies, "step": step, "users": group[0]["users"], "repeats": len(group)}
        for key in group[0]:
            if key in entry or key == "repeat":
                continue
            values = [row[key] for row in group if row[key] is not None]
            entry[key] = round(statistics.fmean(values), 4) if values else None
            if values:
                entry[f"{key}_min"], entry[f"{key}_max"] = min(values), max(values)
        means.append(entry)
    return means


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, manifest: dict, means: list[dict]) -> None:
    show = lambda value, unit="": "-" if value is None else f"{value:.2f}{unit}"
    share = lambda value: "-" if value is None else f"{value:.1%}"
    lines = [
        f"# Scaling experiment {manifest['started']}", "",
        f"Pipeline: ablation `{manifest['ablation']}` ({json.dumps(manifest['pipeline'])}). LLM: {manifest['llm']}. "
        f"Questions: {manifest['questions']} from golden sets A and B, at random. Each user pauses "
        f"{manifest['pause'][0]:g}-{manifest['pause'][1]:g} s between questions. Steps of "
        f"{manifest['step_seconds']:g} s, the first {SETTLE_SECONDS} s of each not counted. "
        f"{'Started from an empty template cache.' if not manifest['warm'] else 'Started with a warmed template cache.'} "
        f"Database round trip from a backend pod: {show(manifest.get('db_round_trip_ms'), ' ms')} (median).", "",
        "| copies | users | answers/s | failed | reused | p50 | p95 | p99 | reused p95 | new p95 | DB wait p95 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in means:
        lines.append(f"| {m['copies']} | {m['users']} | {show(m['answers_per_s'])} | {share(m['error_share'])} | "
                     f"{share(m['reuse_share'])} | {show(m['p50_s'], ' s')} | {show(m['p95_s'], ' s')} | "
                     f"{show(m['p99_s'], ' s')} | {show(m['reused_p95_s'], ' s')} | {show(m['new_p95_s'], ' s')} | "
                     f"{show(m['db_wait_p95_ms'], ' ms')} |")
    lines += ["", "QR5: p95 at most 10 s for reused templates and 30 s for new plans. QR6: QR5 met at 10 users, "
              "under 1% failed. Means over the repeats; summary.csv has every repeat."]
    path.write_text("\n".join(lines) + "\n")


# ---- Charts ----

def figure(height: float = 2.3):
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, height), facecolor=SURFACE)
    style(ax)
    return fig, ax


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRIDLINE, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(colors=INK_MUTED, labelcolor=INK_SECONDARY, length=0)
    ax.xaxis.label.set_color(INK_SECONDARY)
    ax.yaxis.label.set_color(INK_SECONDARY)


def users_axis(ax, users: list[int]) -> None:
    """Users on a log scale, ticked at the steps that were run."""
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(users))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([str(u) for u in users])
    ax.set_xlabel("Concurrent users")


def series(means: list[dict], copies: int, key: str):
    points = [m for m in means if m["copies"] == copies and m.get(key) is not None]
    return ([m["users"] for m in points], [m[key] for m in points],
            [m.get(f"{key}_min", m[key]) for m in points], [m.get(f"{key}_max", m[key]) for m in points])


def plot_copies(ax, means: list[dict], key: str, colors: dict) -> None:
    for copies, color in colors.items():
        users, values, low, high = series(means, copies, key)
        if not users:
            continue
        if any(lo != hi for lo, hi in zip(low, high)):
            ax.fill_between(users, low, high, color=color, alpha=0.15, linewidth=0)  # lowest to highest repeat
        ax.plot(users, values, color=color, linewidth=1.5, marker="o", markersize=3.5,
                markeredgecolor=SURFACE, markeredgewidth=0.8, label=f"{copies} {'copy' if copies == 1 else 'copies'}")


def finish(fig, ax, path: Path, legend: bool = True) -> None:
    if legend and len(ax.get_legend_handles_labels()[0]) > 1:
        ax.legend(frameon=False, labelcolor=INK_SECONDARY)
    fig.tight_layout()
    for suffix in (".pdf", ".png"):
        fig.savefig(path.with_suffix(suffix), dpi=300, facecolor=SURFACE)
    plt.close(fig)


def draw_lines(path: Path, means: list[dict], key: str, label: str, colors: dict, percent: bool = False,
               limit: tuple[float, str] | None = None, offered: dict | None = None) -> None:
    fig, ax = figure()
    users = sorted({m["users"] for m in means})
    if offered:
        # What the users would ask if every answer came at once: one question per mean pause.
        pause = sum(offered["pause"]) / 2
        ax.plot(users, [u / pause for u in users], color=REFERENCE, linewidth=1, linestyle="--",
                label=f"One question per user per {pause:g} s")
    plot_copies(ax, means, key, colors)
    if limit:
        ax.axhline(limit[0], color=REFERENCE, linewidth=1, linestyle="--")
        ax.annotate(limit[1], (users[0], limit[0]), xytext=(0, 3), textcoords="offset points", fontsize=7,
                    color=INK_MUTED)
    users_axis(ax, users)
    ax.set_ylabel(label)
    ax.set_ylim(bottom=0)
    if percent:
        # One decimal: shares of a few percent get ticks at half a percent, which 0 decimals would round.
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    finish(fig, ax, path)


def draw_latency(path: Path, means: list[dict], colors: dict) -> None:
    """p95 for reused templates and for new plans side by side, each with its QR5 limit."""
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN_WIDTH * 2, 2.3), facecolor=SURFACE, sharey=False)
    users = sorted({m["users"] for m in means})
    for ax, key, title, limit in ((axes[0], "reused_p95_s", "Reused template", 10),
                                  (axes[1], "new_p95_s", "New plan", 30)):
        style(ax)
        plot_copies(ax, means, key, colors)
        ax.axhline(limit, color=REFERENCE, linewidth=1, linestyle="--")
        ax.annotate(f"QR5 limit, {limit} s", (users[0], limit), xytext=(0, 3), textcoords="offset points",
                    fontsize=7, color=INK_MUTED)
        ax.set_title(title, loc="left", fontsize=8, color=INK)
        users_axis(ax, users)
        ax.set_ylabel("p95 time to answer (s)")
        ax.set_ylim(0, max([limit * 1.15] + [m[key] * 1.1 for m in means if m.get(key)]))
    if len(colors) > 1:
        axes[1].legend(frameon=False, labelcolor=INK_SECONDARY)
    finish(fig, axes[0], path, legend=False)


def draw_reuse_over_time(path: Path, runs: list[dict], manifest: dict, colors: dict, window: int = 50) -> None:
    """The share of answers from stored templates as the cache fills, as a moving share of the last
    `window` answers, with the step boundaries and their user counts. The first repeat of each copy count."""
    fig, ax = figure(2.4)
    step_seconds = manifest["step_seconds"]
    for run in runs:
        if run["repeat"] != 1:
            continue
        answered = sorted((r for r in run["requests"] if r["status"] == 200), key=lambda r: r["finished_at"])
        flags = [r["path"] == "cache_reuse" for r in answered]
        if len(flags) < window:
            continue
        times = [r["finished_at"] / 60 for r in answered][window - 1:]
        shares = [sum(flags[i - window + 1:i + 1]) / window for i in range(window - 1, len(flags))]
        copies = run["copies"]
        ax.plot(times, shares, color=colors[copies], linewidth=1.0,
                label=f"{copies} {'copy' if copies == 1 else 'copies'}")
    for step, users in enumerate(manifest["steps"]):
        ax.axvline(step * step_seconds / 60, color=GRIDLINE, linewidth=0.8)
        # Under the lines, where the share never is once the cache has started to fill.
        ax.annotate(f"{users} users" if step == 0 else f"{users}", (step * step_seconds / 60, 0.0), xytext=(2, 3),
                    textcoords="offset points", fontsize=6, color=INK_MUTED)
    ax.set_xlabel("Minutes since the start")
    ax.set_ylabel(f"Answers from stored templates\n(last {window})")
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    finish(fig, ax, path)


def draw_stages(path: Path, means: list[dict], copies: int) -> None:
    """Where the mean answer's time goes at each step, for the largest copy count: one horizontal bar
    per step, a segment per group of stages, with a 2 px surface gap between segments."""
    points = [m for m in means if m["copies"] == copies]
    fig, ax = figure(0.5 + 0.28 * len(points))
    ax.grid(axis="x", color=GRIDLINE, linewidth=0.6)
    ax.grid(axis="y", visible=False)
    for row, m in enumerate(points):
        left = 0.0
        for index, group in enumerate(STAGE_GROUPS):
            width = (m.get(f"stage_{group.lower()}_ms") or 0) / 1000
            ax.barh(row, width, left=left, height=0.6, color=SLOTS[index], edgecolor=SURFACE, linewidth=1,
                    label=group if row == 0 else None)
            left += width
    ax.set_yticks(range(len(points)), [f"{m['users']} users" for m in points])
    ax.invert_yaxis()
    ax.set_xlabel(f"Mean seconds per answer, by stage ({copies} {'copy' if copies == 1 else 'copies'})")
    ax.legend(frameon=False, labelcolor=INK_SECONDARY, ncol=len(STAGE_GROUPS), loc="lower center",
              bbox_to_anchor=(0.5, 1.0), handlelength=1, columnspacing=0.8)
    finish(fig, ax, path, legend=False)


if __name__ == "__main__":
    main()
