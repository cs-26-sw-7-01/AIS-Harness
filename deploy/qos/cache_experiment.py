"""The cache experiment: the golden sample's questions asked through the real pipeline in the
cluster by several users at once, starting from an empty template cache, to see how much of the
work the cache takes over as it fills. Needs `uv run deploy/cluster.py up --local` (the cluster's
own database, Qdrant and embedding service) and the September week from `ingest`.

    uv run deploy/qos/cache_experiment.py                            1 user, then 4 users, all 110 questions each
    uv run deploy/qos/cache_experiment.py --users 4 8 --copies 1 3   every combination, one run each
    uv run deploy/qos/cache_experiment.py --questions 30             only the first 30 questions, to spend less
    uv run deploy/qos/cache_experiment.py --same-order               all users ask each question at the same moment

Every run starts with the cache emptied. Each user asks every question once, in its own random
order, and pauses --pause seconds after each answer. With --same-order the users go in step,
question by question, which shows what happens when a new question arrives several times at once:
none of them finds a template yet. The backend says how it made each answer (server.py,
X-Answer-Path): from a stored template (cache_reuse), with new SQL because the stored template
could not be filled in (cache_fallback), or with new SQL (generated).

It costs money. Once the cache holds templates, nearly every question goes to Jev (TypeSafe's paid
API), and new SQL takes several calls to the LLM in .env. It says how many questions it will ask,
and waits for a yes. The tables, charts and answers are written to deploy/qos/results/cache-<time>/.
"""

import argparse
import base64
import csv
import json
import random
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import httpx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

from experiment import CONTEXT, FAILED_COLOR, INK_SECONDARY, SURFACE, check_cluster, kubectl, label_line_ends, style

HERE = Path(__file__).resolve().parent
GOLDEN_SAMPLE = HERE.parents[1] / "benchmark" / "golden_sample.json"
BACKEND_URL = "http://localhost:30080"
# What `cluster.py up --local` points the backend at (start_local_services).
LOCAL_QDRANT_URL, LOCAL_DB_HOST = "http://qdrant:6333", "postgres"
GOLDEN_DAYS = [f"2026-09-{day:02}" for day in range(8, 15)]
REPORTS_PER_HOUR = 700_000  # about, in one hour of one day (README)
# Python run in a backend pod, with the pipeline's own settings and Qdrant client.
# The collection is the one the server uses: [pipeline]'s, or PIPELINE_ABLATION's when that is set (server.py).
IN_BACKEND = ("import os; from src.core.config import load_config; from src.caching.cache import ensure_collection, "
              "qdrant; config = load_config(); ablation = os.getenv('PIPELINE_ABLATION'); "
              "collection = (config.ablations[ablation].pipeline if ablation else config.pipeline).qdrant_collection; ")
# Categorical slots in their fixed order: a path keeps its color, the runs take theirs in order.
PATHS = {"cache_reuse": ("from a stored template", "#2a78d6"), "generated": ("new SQL", "#eb6834"),
         "cache_fallback": ("template unusable, new SQL", "#1baf7a")}
RUN_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
WINDOW = 20  # answers in the moving share of answers from stored templates
# The pipeline's stages in the order they run (src/pipeline.py), for the columns of the timing table.
STAGE_ORDER = ["embed_question", "qdrant_search", "jev", "template_resolve", "plan_generation", "sql_generation",
               "plan_resolve", "sql_resolve", "validation", "db_query", "store_embed", "store_insert", "answer"]


@dataclass
class Answer:
    user: int
    question_id: str
    sent: float  # seconds since the run started
    finished: float
    status: int  # the HTTP status; 0 when no answer came
    path: str  # cache_reuse, cache_fallback, generated or failed
    llm_calls: int
    jev_calls: int
    stages: dict[str, float] = field(default_factory=dict)  # ms per pipeline stage, from Server-Timing

    @property
    def seconds(self) -> float:
        return self.finished - self.sent

    @property
    def ok(self) -> bool:
        return self.status == 200


@dataclass
class Run:
    users: int
    copies: int
    answers: list[Answer]
    templates: int | None  # stored in Qdrant when the run ended

    @property
    def name(self) -> str:
        return f"{self.users} {'user' if self.users == 1 else 'users'}, {self.copies} {'copy' if self.copies == 1 else 'copies'}"

    def on_path(self, path: str) -> list[Answer]:
        return [a for a in self.answers if a.ok and a.path == path]

    @property
    def failed(self) -> list[Answer]:
        return [a for a in self.answers if not a.ok]

    @property
    def new_sql_more_than_once(self) -> int:
        """Questions that got new SQL more than once: work the cache did not save."""
        counts = {}
        for a in self.answers:
            if a.ok and a.path != "cache_reuse":
                counts[a.question_id] = counts.get(a.question_id, 0) + 1
        return sum(1 for count in counts.values() if count > 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--users", type=int, nargs="+", default=[1, 4], help="user counts, one run each (default: 1 4)")
    parser.add_argument("--copies", type=int, nargs="+", default=[3], help="backend copies, one run each (default: 3)")
    parser.add_argument("--questions", type=int, metavar="N", help="only the first N golden questions (default: all)")
    parser.add_argument("--same-order", action="store_true", help="all users ask the same question at the same moment")
    parser.add_argument("--pause", type=float, default=1.0, help="seconds a user waits after an answer (default: 1)")
    parser.add_argument("--seed", type=int, default=1, help="for the users' random orders")
    parser.add_argument("--timeout", type=float, default=180, help="seconds to wait for one answer (default: 180)")
    parser.add_argument("--yes", action="store_true", help="start without asking")
    args = parser.parse_args()
    if min(args.users + args.copies) < 1 or (args.questions is not None and args.questions < 1):
        parser.error("--users, --copies and --questions must be 1 or more")
    questions = [(str(item["id"]), item["question"])
                 for item in json.loads(GOLDEN_SAMPLE.read_text(encoding="utf-8"))][:args.questions]
    runs = [(users, copies) for copies in args.copies for users in args.users]
    asked = sum(users * len(questions) for users, _ in runs)

    check_cluster()
    settings = backend_settings()
    llm = f"{settings.get('LLM_MODEL') or 'the default model'} ({settings.get('LLM_PROVIDER') or 'groq'})"
    check_local_and_ready(settings)
    print(f"LLM: {llm}. {len(runs)} {'run' if len(runs) == 1 else 'runs'}, each from an empty cache: "
          + ", ".join(f"{users} {'user' if users == 1 else 'users'} with {copies} {'copy' if copies == 1 else 'copies'}"
                      for users, copies in runs) + ".")
    print(f"That is {asked} questions: up to {asked} paid calls to Jev (one per question once the cache holds "
          f"templates), and a few calls to the LLM for each question that needs new SQL.")
    if not args.yes and not confirm("Start?"):
        sys.exit("Nothing was asked.")

    out = HERE / "results" / f"cache-{datetime.now():%Y-%m-%d_%H-%M-%S}"
    out.mkdir(parents=True)
    original_copies = int(kubectl("get", "deployment/backend", "-o", "jsonpath={.spec.replicas}", capture=True) or 3)
    current_copies = original_copies
    results = []
    try:
        for number, (users, copies) in enumerate(runs, start=1):
            set_copies(copies)
            current_copies = copies
            empty_cache()
            print(f"[{number}/{len(runs)}] {users} {'user' if users == 1 else 'users'}, {copies} "
                  f"{'copy' if copies == 1 else 'copies'}: {users * len(questions)} questions ...", flush=True)
            answers = ask_everything(questions, users, args, out / f"answers-{number}.csv")
            run = Run(users, copies, answers, count_templates())
            results.append(run)
            print(f"      {len(run.on_path('cache_reuse'))} from stored templates, {len(run.on_path('cache_fallback'))} "
                  f"with an unusable template, {len(run.on_path('generated'))} with new SQL, {len(run.failed)} failed; "
                  f"{run.templates} templates stored", flush=True)
    finally:
        if current_copies != original_copies:
            print(f"Back to {original_copies} backend copies ...", flush=True)
            set_copies(original_copies)
        if results:
            write_report(results, len(questions), llm, args, out)
            print(f"\nReport: {out / 'report.md'}")


# ---- The cluster ----

def backend_settings() -> dict[str, str]:
    """The backend's settings, from the Secret that holds them. They are never printed."""
    stored = kubectl("get", "secret", "backend-env", "--ignore-not-found", "-o", "json", capture=True)
    if not stored.strip():
        sys.exit("The app is not deployed: run `uv run deploy/cluster.py up --local` first.")
    return {key: base64.b64decode(value).decode() for key, value in json.loads(stored)["data"].items()}


def check_local_and_ready(settings: dict[str, str]) -> None:
    """Every run empties the template cache, so it must be the cluster's own, never the team's.
    Also checks for Jev's key, for the backend image with the answer headers, and for the data."""
    if settings.get("QDRANT_URL") != LOCAL_QDRANT_URL:
        sys.exit("The backend uses the team's Qdrant. Every run empties the template cache, which would delete "
                 "the team's templates: run `uv run deploy/cluster.py up --local-cache` (or --local) first.")
    if not settings.get("TYPESAFE_API_KEY"):
        sys.exit("TYPESAFE_API_KEY is not set in .env, and the cache needs Jev to pick templates.")
    has_headers = subprocess.run(["kubectl", "--context", CONTEXT, "exec", "deploy/backend", "--", "grep", "-q",
                                  "X-Answer-Path", "server.py"], capture_output=True).returncode == 0
    if not has_headers:
        sys.exit("The backend does not say how it made its answers yet: rebuild it with "
                 "`uv run deploy/cluster.py up --local`.")
    if settings.get("DB_HOST") != LOCAL_DB_HOST:
        print("The backend uses the database from .env, which is assumed to hold the golden week.")
        return
    hours = loaded_hours()
    if not hours:
        sys.exit("The golden questions are about 2026-09-08 to 2026-09-14, and none of those days is loaded: run "
                 "`uv run deploy/cluster.py ingest --from 2026-09-08 --to 2026-09-14 --hours 24` first.")
    missing = [day for day in GOLDEN_DAYS if day not in hours]
    thin = [day for day, h in hours.items() if h < 20]
    typical = statistics.median(hours.values())
    print(f"Loaded: {len(hours)} of the 7 golden days, about {typical:.0f} {'hour' if round(typical) == 1 else 'hours'} each.")
    if missing or thin:
        print("  Some golden questions ask about 20:00-24:00 and vessels anywhere in the week, so with less data "
              "their answers come back empty, and missing vessel names stop templates from being reused. "
              "`ingest --from 2026-09-08 --to 2026-09-14 --hours 24` loads all of it.")


def loaded_hours() -> dict[str, float]:
    """The golden days in the cluster's database, with about how many hours of each (from the
    planner's row estimates, which the ingestion's ANALYZE keeps up to date)."""
    rows = kubectl("exec", "postgres-0", "--", "psql", "-U", "ais", "-d", "ais", "-tAc",
                   "SELECT relname, reltuples FROM pg_class WHERE relkind = 'r' AND relname LIKE 'aisdk-2026-09-%'",
                   capture=True)
    days = {}
    for line in rows.split():
        name, count = line.split("|")
        if name.removeprefix("aisdk-") in GOLDEN_DAYS:
            days[name.removeprefix("aisdk-")] = max(float(count), 0) / REPORTS_PER_HOUR
    return days


def set_copies(copies: int) -> None:
    kubectl("scale", "deployment/backend", f"--replicas={copies}", capture=True)
    kubectl("rollout", "status", "deployment/backend", "--timeout=300s", capture=True)
    deadline = time.time() + 300
    while time.time() < deadline:
        pods = json.loads(kubectl("get", "pods", "-l", "app=backend", "-o", "json", capture=True))["items"]
        pods = [pod for pod in pods if "deletionTimestamp" not in pod["metadata"]]
        if len(pods) == copies and all(any(c["type"] == "Ready" and c["status"] == "True"
                                           for c in pod["status"].get("conditions", [])) for pod in pods):
            return
        time.sleep(1)
    sys.exit(f"The backend did not get {copies} ready copies within 5 minutes.")


def empty_cache() -> None:
    kubectl("exec", "deploy/backend", "--", "python", "-c", IN_BACKEND + "ensure_collection(collection, erase=True)",
            capture=True)


def count_templates() -> int | None:
    output = kubectl("exec", "deploy/backend", "--", "python", "-c",
                     IN_BACKEND + "print(qdrant().count(collection, exact=True).count)", capture=True)
    return int(output.split()[-1]) if output.split() and output.split()[-1].isdigit() else None


def confirm(question: str) -> bool:
    try:
        return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


# ---- The questions ----

def ask_everything(questions: list[tuple[str, str]], users: int, args, log: Path) -> list[Answer]:
    """Every user asks every question once, each in a thread of its own."""
    rng = random.Random(args.seed)
    shared = rng.sample(questions, len(questions))
    orders = [shared if args.same_order else rng.sample(questions, len(questions)) for _ in range(users)]
    in_step = threading.Barrier(users)
    answers, lock, total = [], threading.Lock(), users * len(questions)
    started = time.time()

    def user(number: int, order: list[tuple[str, str]]) -> None:
        with httpx.Client(timeout=args.timeout) as client:
            for question_id, question in order:
                if args.same_order:
                    in_step.wait()  # all users ask this question at the same moment
                sent = time.time()
                try:
                    response = client.post(BACKEND_URL + "/query", json={"prompt": question})
                    status, headers = response.status_code, response.headers
                except httpx.HTTPError:
                    status, headers = 0, {}
                answer = Answer(number, question_id, sent - started, time.time() - started, status,
                                headers.get("x-answer-path", "failed"), int(headers.get("x-llm-calls", 0)),
                                int(headers.get("x-jev-calls", 0)), stage_times(headers.get("server-timing", "")))
                with lock:
                    answers.append(answer)
                    if len(answers) % 25 == 0 or len(answers) == total:
                        reused = sum(a.ok and a.path == "cache_reuse" for a in answers)
                        print(f"      {len(answers)}/{total} answered, {reused / len(answers):.0%} from stored templates",
                              flush=True)
                time.sleep(args.pause)

    threads = [threading.Thread(target=user, args=(n + 1, order), daemon=True) for n, order in enumerate(orders)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    answers.sort(key=lambda a: a.finished)
    with open(log, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["user", "question_id", "sent", "finished", "seconds", "status", "path", "llm_calls",
                         "jev_calls", "stages_ms"])
        for a in answers:
            writer.writerow([a.user, a.question_id, f"{a.sent:.3f}", f"{a.finished:.3f}", f"{a.seconds:.3f}", a.status,
                             a.path, a.llm_calls, a.jev_calls, json.dumps(a.stages)])
    return answers


def stage_times(header: str) -> dict[str, float]:
    """{"embed_question": 21.0, ...} from "embed_question;dur=21, ...", in the order the stages ran."""
    stages = {}
    for part in header.split(","):
        name, _, duration = part.strip().partition(";dur=")
        if name and duration:
            stages[name] = float(duration)
    return stages


# ---- Report ----

def median(values) -> float:
    values = list(values)
    return statistics.median(values) if values else float("nan")


def percentile(values, fraction: float) -> float:
    values = sorted(values)
    if len(values) < 2:
        return values[0] if values else float("nan")
    return statistics.quantiles(values, n=100, method="inclusive")[round(fraction * 100) - 1]


def seconds(value: float) -> str:
    return "–" if value != value else f"{value:.1f} s"


def write_report(runs: list[Run], questions: int, llm: str, args, out: Path) -> None:
    order = ("all users asked the same question at the same moment" if args.same_order
             else f"in its own random order, pausing {args.pause:g} s after each answer")
    lines = [
        f"# Cache experiment, {datetime.now():%Y-%m-%d %H:%M}",
        "",
        f"LLM: {llm}. {questions} questions from benchmark/golden_sample.json. Every run started from an empty "
        f"template cache, and each user asked every question once, {order}.",
        "",
        "| Run | Asked | Failed | From a stored template | Template unusable, new SQL | New SQL | "
        "Median, stored | Median, new SQL | 95th percentile, stored | 95th percentile, new SQL |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for run in runs:
        asked = len(run.answers)
        reused, fallback, generated = (run.on_path(path) for path in ("cache_reuse", "cache_fallback", "generated"))
        new_sql = [a.seconds for a in fallback + generated]
        lines.append(
            f"| {run.name} | {asked} | {len(run.failed)} | {len(reused)} ({len(reused) / asked:.0%}) | "
            f"{len(fallback)} ({len(fallback) / asked:.0%}) | {len(generated)} ({len(generated) / asked:.0%}) | "
            f"{seconds(median(a.seconds for a in reused))} | {seconds(median(new_sql))} | "
            f"{seconds(percentile([a.seconds for a in reused], 0.95))} | {seconds(percentile(new_sql, 0.95))} |")
    lines += ["", "## What it took", "",
              "| Run | Jev calls | LLM calls | Templates stored | Questions given new SQL more than once |",
              "|---|---|---|---|---|"]
    for run in runs:
        lines.append(f"| {run.name} | {sum(a.jev_calls for a in run.answers)} | {sum(a.llm_calls for a in run.answers)} "
                     f"| {'–' if run.templates is None else run.templates} | {run.new_sql_more_than_once} |")
    lines += where_the_time_goes([a for run in runs for a in run.answers])
    failures = [a for run in runs for a in run.failed]
    if failures:
        lines += ["", f"{len(failures)} questions failed: {sum(a.status == 0 for a in failures)} without an answer "
                  f"within {args.timeout:g} s, the others with an error from the backend (its log says which)."]
    lines += ["", "![Answers from stored templates as the cache fills](cache.png)", "",
              "![Response time of every question](times.png)", ""]
    draw_cache_chart(runs, out / "cache.png")
    draw_times_chart(runs, out / "times.png")
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def where_the_time_goes(answers: list[Answer]) -> list[str]:
    """The median milliseconds of each pipeline stage, per path, from the backend's Server-Timing."""
    seen = {stage for a in answers for stage in a.stages if stage != "total"}
    stages = [stage for stage in STAGE_ORDER if stage in seen] + sorted(seen - set(STAGE_ORDER))
    lines = ["", "## Where the time goes (median ms per answer)", "",
             "| Path | Answers | " + " | ".join(stages) + " | total |", "|---" * (len(stages) + 3) + "|"]
    for path, (label, _) in PATHS.items():
        on_path = [a for a in answers if a.ok and a.path == path]
        if on_path:
            cells = [f"{median(a.stages[s] for a in on_path if s in a.stages):.0f}"
                     if any(s in a.stages for a in on_path) else "–" for s in stages + ["total"]]
            lines.append(f"| {label} | {len(on_path)} | " + " | ".join(cells) + " |")
    return lines


def draw_cache_chart(runs: list[Run], path: Path) -> None:
    """Of the last answers, the share from stored templates, as the questions go by."""
    figure, ax = plt.subplots(figsize=(10, 4.4), dpi=150, facecolor=SURFACE)
    style(ax, f"Answers from a stored template, of the last {WINDOW}")
    ends = []
    for run, color in zip(runs, RUN_COLORS):  # four runs at most get a line each; the table has them all
        flags = [a.ok and a.path == "cache_reuse" for a in run.answers]
        shares = [100 * sum(flags[max(0, i - WINDOW + 1):i + 1]) / len(flags[max(0, i - WINDOW + 1):i + 1])
                  for i in range(len(flags))]
        ax.plot(range(1, len(shares) + 1), shares, color=color, linewidth=2, solid_joinstyle="round",
                solid_capstyle="round")
        ends.append((len(shares), shares[-1] if shares else 0, run.name))
    ax.set_ylim(0, 105)
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.margins(x=0.12)
    ax.set_xlim(left=0)
    label_line_ends(ax, ends)
    ax.set_xlabel("questions answered so far", color=INK_SECONDARY, fontsize=9)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if len(runs) > 1:
        ax.legend(handles=[Line2D([], [], color=c, linewidth=2, label=r.name) for r, c in zip(runs, RUN_COLORS)],
                  loc="lower right", frameon=False, fontsize=9, labelcolor=INK_SECONDARY)
    figure.tight_layout()
    figure.savefig(path, facecolor=SURFACE)
    plt.close(figure)


def draw_times_chart(runs: list[Run], path: Path) -> None:
    """Every question's response time when its answer came, by how the answer was made."""
    figure, axes = plt.subplots(len(runs), 1, figsize=(10, 3.4 * len(runs)), dpi=150, facecolor=SURFACE,
                                squeeze=False)
    for ax, run in zip(axes[:, 0], runs):
        style(ax, f"{run.name}: {len(run.on_path('cache_reuse'))} reused, {len(run.on_path('generated'))} new SQL, "
                  f"{len(run.on_path('cache_fallback'))} with an unusable template, {len(run.failed)} failed")
        for path_name, (_, color) in PATHS.items():
            on_path = run.on_path(path_name)
            ax.scatter([a.finished for a in on_path], [a.seconds for a in on_path], s=28, color=color,
                       edgecolors=SURFACE, linewidths=1, zorder=2)
        ax.scatter([a.finished for a in run.failed], [a.seconds for a in run.failed], marker="X", s=64,
                   color=FAILED_COLOR, edgecolors=SURFACE, linewidths=1.5, zorder=3)
        ax.set_ylim(bottom=0)
        ax.set_ylabel("seconds to answer", color=INK_SECONDARY, fontsize=9)
    axes[-1, 0].set_xlabel("seconds since the run started", color=INK_SECONDARY, fontsize=9)
    marker = dict(marker="o", linestyle="none", markersize=7, markeredgecolor=SURFACE)
    figure.legend(handles=[Line2D([], [], color=color, label=label, **marker) for label, color in PATHS.values()]
                  + [Line2D([], [], color=FAILED_COLOR, marker="X", linestyle="none", markersize=8, label="failed")],
                  loc="upper center", ncol=4, frameon=False, fontsize=9, labelcolor=INK_SECONDARY)
    figure.tight_layout(rect=(0, 0, 1, 1 - 0.45 / (3.4 * len(runs))))
    figure.savefig(path, facecolor=SURFACE)
    plt.close(figure)


if __name__ == "__main__":
    main()
