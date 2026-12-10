"""The scaling experiment: the real pipeline in the kind cluster, with more and more users at once, on
one or more backend copies. Answers QR6 (10 and 50 users) and shows where the service stops keeping
up as the users grow to 400.

    uv run deploy/qos/scale_experiment.py                               10 to 400 users on 1, 3 and 6 copies
    uv run deploy/qos/scale_experiment.py --copies 1 --steps 10 50      only QR6's two loads, on one copy
    uv run deploy/qos/scale_experiment.py --repeat 3                    each copy count three times
    uv run deploy/qos/scale_experiment.py --dry-run                     only show what would run

Needs `uv run deploy/cluster.py up --local-cache`: Qdrant and the embedding service in the cluster,
the database from .env (the group's server). Every run empties the cluster's template cache, so the
experiment refuses to run against the team's Qdrant.

The backend runs config.toml's [ablations.qos] (PIPELINE_ABLATION, server.py): plan generation,
no validation, s=0.65, c=0.70, k=25. The users (scale_locustfile.py) ask random questions from
golden sets A and B and pause 10-30 s between them. The users grow in steps (--steps), each held
for --step-minutes. Each run starts from an empty template cache, so the first steps also show the
cache filling up; --warm first asks every question once, for the steady state instead.

Everything calls the real services: the LLM in .env, Jev and the group's database. It says how
many questions it will ask and waits for a yes. While it runs it samples the CPU and memory of the
kind nodes. The request logs, the tidy summary.csv and the charts (scale_report.py) are written to
deploy/qos/results/scale-<time>/.
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import httpx

from cache_experiment import IN_BACKEND, LOCAL_QDRANT_URL, backend_settings, confirm, count_templates, empty_cache, \
    set_copies
from experiment import CLUSTER, check_cluster, kubectl
from scale_report import write_report

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BACKEND_URL = "http://localhost:30080"
ABLATION = "qos"
CONNECTIONS_PER_COPY = 10  # src/core/db.py's pool
SAMPLE_SECONDS = 5
PAPER_MODEL = "claude-sonnet-5-5"  # the model of the paper's evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, nargs="+", default=[10, 25, 50, 100, 200, 400],
                        help="the user counts, in order (default: 10 25 50 100 200 400)")
    parser.add_argument("--step-minutes", type=float, default=5, help="how long each user count runs (default: 5)")
    parser.add_argument("--copies", type=int, nargs="+", default=[1, 3, 6], help="backend copy counts (default: 1 3 6)")
    parser.add_argument("--repeat", type=int, default=1, help="runs per copy count (default: 1)")
    parser.add_argument("--pause", type=float, nargs=2, default=[10, 30], metavar=("MIN", "MAX"),
                        help="seconds a user pauses between questions (default: 10 30)")
    parser.add_argument("--warm", action="store_true", help="ask every question once before the load starts")
    parser.add_argument("--seed", type=int, default=1, help="for the users' questions and pauses")
    parser.add_argument("--dry-run", action="store_true", help="only show what would run")
    parser.add_argument("--yes", action="store_true", help="do not ask before starting")
    args = parser.parse_args()
    if min(args.steps + args.copies) < 1 or args.repeat < 1 or args.step_minutes * 60 <= 90:
        parser.error("--steps, --copies and --repeat must be 1 or more, and a step longer than 1.5 minutes")
    if not 0 <= args.pause[0] <= args.pause[1]:
        parser.error("--pause needs MIN <= MAX")

    step_seconds = args.step_minutes * 60
    runs = [(copies, repeat) for repeat in range(1, args.repeat + 1) for copies in args.copies]
    per_run = sum(users * step_seconds / (sum(args.pause) / 2 + 2) for users in args.steps)
    minutes = len(runs) * (len(args.steps) * args.step_minutes + 2)
    print(f"{len(runs)} runs ({', '.join(f'{c} {copy_word(c)}' for c in args.copies)}, {args.repeat}x each), "
          f"each {' -> '.join(map(str, args.steps))} users, {args.step_minutes:g} min per step: about "
          f"{per_run * len(runs):,.0f} questions and {minutes:.0f} minutes.")
    if args.dry_run:
        return

    check_cluster()
    settings = backend_settings()
    check_ready(settings)
    use_ablation(ABLATION)
    database = check_database(max(args.copies))
    if not args.yes and not confirm(f"This asks about {per_run * len(runs):,.0f} questions, which call {PAPER_MODEL} "
                                    "with your Anthropic key and Jev with your TypeSafe key, and both cost money. "
                                    "(--yes skips this question.) Start?"):
        sys.exit("Stopped; nothing was asked.")

    out = HERE / "results" / f"scale-{datetime.now():%Y-%m-%d_%H-%M-%S}"
    out.mkdir(parents=True)
    manifest = {
        "started": datetime.now().isoformat(timespec="seconds"), "git_commit": git_commit(),
        "steps": args.steps, "step_seconds": step_seconds, "copies": args.copies, "repeat": args.repeat,
        "pause": args.pause, "warm": args.warm, "seed": args.seed, "ablation": ABLATION,
        "pipeline": pipeline_settings(ABLATION), "questions": question_count(),
        "llm": PAPER_MODEL,
        "jev": settings.get("JEV_MODEL") or "default", **database, "runs": [],
    }
    write_manifest(out, manifest)
    for number, (copies, repeat) in enumerate(runs, start=1):
        print(f"[{number}/{len(runs)}] {copies} {copy_word(copies)}, repeat {repeat}", flush=True)
        set_copies(copies)
        empty_cache()
        if args.warm:
            warm_cache(out / f"warm-{copies}c-r{repeat}.csv")
        name = f"{copies}c-r{repeat}"
        stop = threading.Event()
        sampler = threading.Thread(target=sample_resources, args=(out / f"resources-{name}.csv", stop), daemon=True)
        sampler.start()
        run_locust(args, step_seconds, out / f"requests-{name}.csv", out / f"locust-{name}.log")
        stop.set()
        sampler.join()
        manifest["runs"].append({"copies": copies, "repeat": repeat, "templates_after": count_templates()})
        write_manifest(out, manifest)
    write_report(out)


def copy_word(copies: int) -> str:
    return "copy" if copies == 1 else "copies"


# ---- Before the runs ----

def check_ready(settings: dict[str, str]) -> None:
    check_llm(settings)
    if settings.get("QDRANT_URL") != LOCAL_QDRANT_URL:
        sys.exit("The backend uses the team's Qdrant, and every run empties the template cache: run "
                 "`uv run deploy/cluster.py up --local-cache` first.")
    if not settings.get("TYPESAFE_API_KEY"):
        sys.exit("TYPESAFE_API_KEY is not set in .env, and the cache needs Jev to pick templates.")
    has_headers = subprocess.run(["kubectl", "--context", f"kind-{CLUSTER}", "exec", "deploy/backend", "--", "grep",
                                  "-q", "X-DB-Wait-Ms", "server.py"], capture_output=True).returncode == 0
    if not has_headers:
        sys.exit("The backend image is older than this experiment: rebuild it with "
                 "`uv run deploy/cluster.py up --local-cache`.")


def check_llm(settings: dict[str, str]) -> None:
    """The paper's numbers are for Claude Sonnet, so the backend must call it, with the key in .env.
    The backend's settings are .env as it was at the last `cluster.py up`."""
    provider = (settings.get("LLM_PROVIDER") or "").lower()
    model = settings.get("LLM_MODEL") or (PAPER_MODEL if provider == "claude" else "")
    if provider != "claude" or model != PAPER_MODEL or not settings.get("LLM_API_KEY") or settings.get("LLM_API_URL"):
        sys.exit(f"The backend must call {PAPER_MODEL} with your Anthropic key, but it calls "
                 f"{model or provider or 'the default LLM'}{' at ' + settings['LLM_API_URL'] if settings.get('LLM_API_URL') else ''}"
                 f"{'' if settings.get('LLM_API_KEY') else ', without a key'}. In .env set\n\n"
                 f"    LLM_PROVIDER=claude\n    LLM_API_KEY=<your Anthropic API key>\n    LLM_MODEL={PAPER_MODEL}\n\n"
                 "with the other LLM blocks commented out, then run `uv run deploy/cluster.py up --local-cache` "
                 "(without --ollama) so the cluster gets them.")


def use_ablation(name: str) -> None:
    """Runs the backend with config.toml's [ablations.<name>], and waits until every copy does."""
    kubectl("set", "env", "deployment/backend", f"PIPELINE_ABLATION={name}", capture=True)
    kubectl("rollout", "status", "deployment/backend", "--timeout=300s", capture=True)


def in_backend(code: str) -> str:
    return kubectl("exec", "deploy/backend", "--", "python", "-c", code, capture=True).strip()


def check_database(copies: int) -> dict:
    """The database's connection limit and the round trip to it from a backend pod. The group's
    server is shared: every copy may hold 10 connections, and others use it too."""
    output = in_backend(
        "import json, statistics, time; from src.core.db import fetch_all\n"
        "times = []\n"
        "for _ in range(20):\n"
        "    started = time.perf_counter(); fetch_all('SELECT 1', 'ping'); times.append((time.perf_counter() - started) * 1000)\n"
        "limit = int(fetch_all('SHOW max_connections', 'limit')[0][0])\n"
        "used = fetch_all('SELECT count(*) FROM pg_stat_activity', 'used')[0][0]\n"
        "print(json.dumps({'db_round_trip_ms': round(statistics.median(times[1:]), 2), "
        "'db_max_connections': limit, 'db_connections_in_use': used}))")
    database = json.loads(output.splitlines()[-1])
    print(f"Database: {database['db_round_trip_ms']} ms round trip, {database['db_connections_in_use']} of "
          f"{database['db_max_connections']} connections in use.")
    needed = copies * CONNECTIONS_PER_COPY
    if database["db_connections_in_use"] + needed > database["db_max_connections"]:
        print(f"  Warning: {copies} copies may open {needed} more connections than the database allows; "
              "requests would fail with errors that come from the limit, not from the load.")
    return database


def pipeline_settings(ablation: str) -> dict:
    return json.loads(in_backend(IN_BACKEND + "import dataclasses, json; "
                                 f"print(json.dumps(dataclasses.asdict(config.ablations['{ablation}'].pipeline)))"))


def question_count() -> int:
    return sum(len(json.loads((ROOT / "benchmark" / name).read_text()))
               for name in ("golden_sample.json", "golden_sample_2_shuffled.json"))


def git_commit() -> str:
    found = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT)
    return found.stdout.strip() or "unknown"


def write_manifest(out: Path, manifest: dict) -> None:
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))


# ---- A run ----

def warm_cache(log: Path) -> None:
    """One user asks every question once, without pauses, so the load starts with a full cache."""
    questions = [(f"{name}-{entry['id']}", entry["question"]) for name, file in
                 (("A", "golden_sample.json"), ("B", "golden_sample_2_shuffled.json"))
                 for entry in json.loads((ROOT / "benchmark" / file).read_text())]
    print(f"  warming the cache: {len(questions)} questions, one at a time ...", flush=True)
    with httpx.Client(timeout=180) as client, open(log, "w", encoding="utf-8") as file:
        file.write("question_id,status,path,seconds\n")
        for question_id, question in questions:
            started = time.time()
            try:
                response = client.post(BACKEND_URL + "/query", json={"prompt": question})
                status, path = response.status_code, response.headers.get("x-answer-path", "failed")
            except httpx.HTTPError:
                status, path = 0, "no_answer"
            file.write(f"{question_id},{status},{path},{time.time() - started:.3f}\n")


def run_locust(args, step_seconds: float, log: Path, locust_log: Path) -> None:
    env = locust_env(args.steps, step_seconds, args.pause, log, args.seed)
    with open(locust_log, "w") as output:
        finished = subprocess.run([sys.executable, "-m", "locust", "-f", str(HERE / "scale_locustfile.py"),
                                   "--headless", "--host", BACKEND_URL, "--only-summary"],
                                  env=env, cwd=HERE, stdout=output, stderr=subprocess.STDOUT)
    if finished.returncode not in (0, 1):  # 1: some requests failed, which is a result, not an error
        sys.exit(f"Locust stopped with code {finished.returncode}; see {locust_log}.")


def locust_env(steps: list[int], step_seconds: float, pause, log: Path, seed: int) -> dict:
    return {**os.environ, "SCALE_STEPS": ",".join(map(str, steps)), "SCALE_STEP_SECONDS": str(step_seconds),
            "SCALE_PAUSE_MIN": str(pause[0]), "SCALE_PAUSE_MAX": str(pause[1]), "SCALE_REQUEST_LOG": str(log),
            "SCALE_SEED": str(seed)}


def sample_resources(path: Path, stop: threading.Event) -> None:
    """The CPU and memory of every kind node, and this computer's load, every few seconds, so the
    report can show whether the computer itself (also running Locust) was the limit."""
    started = time.time()
    with open(path, "w", encoding="utf-8") as file:
        file.write("seconds,container,cpu_percent,memory,load_1min\n")
        while not stop.is_set():
            stats = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{.Name}},{{.CPUPerc}},{{.MemUsage}}"],
                                   capture_output=True, text=True).stdout
            load = os.getloadavg()[0] if hasattr(os, "getloadavg") else ""
            for line in stats.splitlines():
                name, cpu, memory = (line.split(",") + ["", ""])[:3]
                if name.startswith(CLUSTER):
                    file.write(f"{time.time() - started:.1f},{name},{cpu.rstrip('%')},{memory.split(' / ')[0]},{load}\n")
            file.flush()
            stop.wait(SAMPLE_SECONDS)


if __name__ == "__main__":
    main()
