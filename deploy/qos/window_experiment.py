"""The time-window experiment, for QR7: how the database time of a question grows with the number of
days it covers, 1, 3 or 7, while the stored data stay the same full week.

    uv run deploy/qos/window_experiment.py                  each question and window 10 times
    uv run deploy/qos/window_experiment.py --times 20       more answers per question and window
    uv run deploy/qos/window_experiment.py --report DIR     redraw the charts of an earlier run

This is not the data growth QR7 asks about (1, 3 and 7 days *stored*): the group's database holds
the whole week, and only the period a question covers changes. A query over one day reads one daily
table, so the result shows how the time grows with the tables a question needs, not with the size
of the database.

Needs the same cluster as scale_experiment.py (`uv run deploy/cluster.py up --local-cache`), and
runs the backend with [ablations.qos]. One user asks each question about days 1, 1-3 and 1-7
(2026-09-08 to -08, -10 and -14), one at a time. The first ask of a question and window may
generate a plan; the measured asks are the --times after it, which reuse the stored template, so
the LLM stays out of them and the database time (Server-Timing's db_query) is what changes.

The answers, the tidy summary.csv and the charts go to deploy/qos/results/window-<time>/.
"""

import argparse
import csv
import json
import random
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import httpx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

from scale_report import COLUMN_WIDTH, INK_MUTED, INK_SECONDARY, REFERENCE, SLOTS, SURFACE, finish, quantile, style

HERE = Path(__file__).resolve().parent
BACKEND_URL = "http://localhost:30080"
FIRST_DAY = "2026-09-08"
WINDOWS = {1: "2026-09-08", 3: "2026-09-10", 7: "2026-09-14"}  # days covered: the last day
QUESTIONS = {
    "reports_esbjerg": "how many position reports were recorded near Esbjerg between {start} and {end}",
    "cargo_esbjerg": "how many position reports from cargo vessels were recorded near Esbjerg between {start} and {end}",
    "vessels_aalborg": "how many distinct vessels sent position reports near Aalborg between {start} and {end}",
    "fishing_speed": "what was the average speed over ground of fishing vessels between {start} and {end}",
}
QR7_LIMIT = 1.2  # at most 20% slower at 7 days than at 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--times", type=int, default=10, help="measured asks per question and window (default: 10)")
    parser.add_argument("--seed", type=int, default=1, help="for the order of the asks")
    parser.add_argument("--report", type=Path, metavar="DIR", help="only redraw the report of an earlier run")
    args = parser.parse_args()
    if args.report:
        write_report(args.report)
        return
    if args.times < 2:
        parser.error("--times must be 2 or more")

    from cache_experiment import backend_settings, empty_cache, set_copies
    from experiment import check_cluster
    from scale_experiment import check_database, check_ready, use_ablation

    check_cluster()
    check_ready(backend_settings())
    use_ablation("qos")
    set_copies(1)
    database = check_database(1)
    empty_cache()

    out = HERE / "results" / f"window-{datetime.now():%Y-%m-%d_%H-%M-%S}"
    out.mkdir(parents=True)
    (out / "manifest.json").write_text(json.dumps({
        "started": datetime.now().isoformat(timespec="seconds"), "windows": WINDOWS, "first_day": FIRST_DAY,
        "questions": QUESTIONS, "times": args.times, "seed": args.seed, **database}, indent=2))

    asks = [(key, days) for key in QUESTIONS for days in WINDOWS]
    measured = [ask for ask in asks for _ in range(args.times)]
    random.Random(args.seed).shuffle(measured)  # so a slow minute on the shared server hits every window alike
    with httpx.Client(timeout=180) as client, open(out / "answers.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["phase", "question", "days", "status", "path", "seconds", "db_query_ms", "answer"])
        print(f"First asks: {len(asks)}, which store the templates ...", flush=True)
        for phase, plan in (("first", asks), ("measured", measured)):
            if phase == "measured":
                print(f"Measured asks: {len(measured)} ...", flush=True)
            for key, days in plan:
                writer.writerow([phase, key, days, *ask(client, key, days)])
                file.flush()
    write_report(out)


def ask(client: httpx.Client, key: str, days: int) -> list:
    question = QUESTIONS[key].format(start=FIRST_DAY, end=WINDOWS[days])
    started = time.time()
    try:
        response = client.post(BACKEND_URL + "/query", json={"prompt": question})
    except httpx.HTTPError as error:
        return [0, "no_answer", f"{time.time() - started:.3f}", "", str(error)]
    stages = dict(part.strip().split(";dur=") for part in response.headers.get("server-timing", "").split(",")
                  if ";dur=" in part)
    answer = response.json().get("answer", "") if response.status_code == 200 else response.text
    return [response.status_code, response.headers.get("x-answer-path", "failed"), f"{time.time() - started:.3f}",
            stages.get("db_query", ""), answer[:300]]


# ---- Report ----

def write_report(out: Path) -> None:
    with open(out / "answers.csv", newline="", encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file) if row["phase"] == "measured"]
    groups = defaultdict(list)
    for row in rows:
        groups[(row["question"], int(row["days"]))].append(row)
    summary = []
    for (key, days), group in sorted(groups.items(), key=lambda item: (list(QUESTIONS).index(item[0][0]), item[0][1])):
        ok = [r for r in group if r["status"] == "200" and r["db_query_ms"]]
        db = [float(r["db_query_ms"]) for r in ok]
        summary.append({
            "question": key, "days": days, "asks": len(group), "answered": len(ok),
            "reused": sum(r["path"] == "cache_reuse" for r in ok),
            "db_median_ms": quantile(db, 0.5), "db_p95_ms": quantile(db, 0.95),
            "total_median_s": quantile([float(r["seconds"]) for r in ok], 0.5),
            "answers_seen": len({r["answer"] for r in ok}),
        })
    for entry in summary:
        base = next(s for s in summary if s["question"] == entry["question"] and s["days"] == min(WINDOWS))
        entry["db_median_vs_1_day"] = (round(entry["db_median_ms"] / base["db_median_ms"], 3)
                                       if entry["db_median_ms"] and base["db_median_ms"] else None)
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    lines = ["# Time-window experiment", "",
             "Database time (Server-Timing `db_query`) of each question over 1, 3 and 7 days, from the measured asks. "
             "QR7's limit: at most 20% higher at 7 days than at 1. All runs used the same stored week, so this "
             "measures the period covered, not data growth.", "",
             "| question | days | answered | reused | DB median | DB p95 | vs 1 day | total median |", "|---|---|---|---|---|---|---|---|"]
    for s in summary:
        lines.append(f"| {s['question']} | {s['days']} | {s['answered']}/{s['asks']} | {s['reused']} | "
                     f"{s['db_median_ms']} ms | {s['db_p95_ms']} ms | {s['db_median_vs_1_day']}x | {s['total_median_s']} s |")
    lines += ["", "`answers_seen` in summary.csv counts the different answers per question and window; more than one "
              "means the answer changed between asks."]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    draw(out / "fig_window_db", summary, "db_median_ms", "Median database time (ms)", log=True)
    draw(out / "fig_window_relative", summary, "db_median_vs_1_day", "Database time relative to 1 day",
         limit=QR7_LIMIT)
    print(f"Report: {out / 'report.md'}")


def draw(path: Path, summary: list[dict], key: str, label: str, log: bool = False, limit: float | None = None) -> None:
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.4), facecolor=SURFACE)
    style(ax)
    days = sorted(WINDOWS)
    for index, question in enumerate(QUESTIONS):
        points = [s for s in summary if s["question"] == question and s[key] is not None]
        ax.plot([s["days"] for s in points], [s[key] for s in points], color=SLOTS[index], linewidth=1.5, marker="o",
                markersize=3.5, markeredgecolor=SURFACE, markeredgewidth=0.8, label=question.replace("_", " "))
    if limit:
        ax.axhline(limit, color=REFERENCE, linewidth=1, linestyle="--")
        ax.annotate("QR7 limit, +20%", (days[0], limit), xytext=(0, 3), textcoords="offset points", fontsize=7,
                    color=INK_MUTED)
    if log:
        ax.set_yscale("log")
    ax.xaxis.set_major_locator(FixedLocator(days))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{d} {'day' if d == 1 else 'days'}" for d in days])
    ax.set_xlabel("Days covered by the question")
    ax.set_ylabel(label)
    ax.legend(frameon=False, labelcolor=INK_SECONDARY)
    finish(fig, ax, path, legend=False)


if __name__ == "__main__":
    main()
