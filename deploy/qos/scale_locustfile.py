"""The load in the scaling experiment (deploy/qos/scale_experiment.py): real questions through the
real pipeline, by a number of users that grows in steps.

Each user asks a random question from golden sets A and B, waits for the answer, reads it for a
random 10-30 s (SCALE_PAUSE_MIN and SCALE_PAUSE_MAX) and asks again. The number of users follows
SCALE_STEPS ("10,25,50"), each held for SCALE_STEP_SECONDS. Every request is written to the CSV
file named by SCALE_REQUEST_LOG, with how the backend answered it (the X-* and Server-Timing
headers from server.py), so the analysis (scale_report.py) needs nothing else.
"""

import csv
import json
import os
import random
import threading
import time
from pathlib import Path

from locust import HttpUser, LoadTestShape, between, events, task

ROOT = Path(__file__).resolve().parents[2]
GOLDEN_SETS = {"A": ROOT / "benchmark" / "golden_sample.json", "B": ROOT / "benchmark" / "golden_sample_2_shuffled.json"}
QUESTIONS = [(f"{name}-{entry['id']}", entry["question"])
             for name, path in GOLDEN_SETS.items() for entry in json.loads(path.read_text(encoding="utf-8"))]

STEPS = [int(users) for users in os.getenv("SCALE_STEPS", "10").split(",")]
STEP_SECONDS = float(os.getenv("SCALE_STEP_SECONDS", "300"))
PAUSE = (float(os.getenv("SCALE_PAUSE_MIN", "10")), float(os.getenv("SCALE_PAUSE_MAX", "30")))
# Users start this many per second; a step's first seconds are its ramp, which the analysis marks.
SPAWN_RATE = float(os.getenv("SCALE_SPAWN_RATE", "20"))
TIMEOUT = float(os.getenv("SCALE_TIMEOUT", "120"))
random.seed(int(os.getenv("SCALE_SEED", "1")))

COLUMNS = ["sent_at", "finished_at", "seconds", "step", "users", "question_id", "status", "path", "llm_calls",
           "llm_tokens", "jev_calls", "jev_tokens", "db_wait_ms", "stages_ms"]
log = open(os.environ.get("SCALE_REQUEST_LOG", os.devnull), "w", newline="", encoding="utf-8")
writer = csv.writer(log)
writer.writerow(COLUMNS)
write_lock = threading.Lock()
started_at = time.time()  # set again when the test starts, the clock the steps follow


@events.test_start.add_listener
def start_clock(**kwargs):
    global started_at
    started_at = time.time()


def current_step() -> int:
    return min(int((time.time() - started_at) // STEP_SECONDS), len(STEPS) - 1)


def stage_times(header: str) -> dict[str, float]:
    """{"embed_question": 21.0, ...} from "embed_question;dur=21, ..."."""
    stages = {}
    for part in header.split(","):
        name, _, duration = part.strip().partition(";dur=")
        if name and duration:
            stages[name] = float(duration)
    return stages


class Asker(HttpUser):
    wait_time = between(*PAUSE)

    def on_start(self):
        # Users that start together would otherwise ask at the same moment, every time.
        time.sleep(random.uniform(0, PAUSE[1]))

    @task
    def ask(self):
        question_id, question = random.choice(QUESTIONS)
        step, users = current_step(), self.environment.runner.user_count
        sent = time.time()
        status, headers = 0, {}
        # catch_response: the outcome is logged here, and a 500 is still an answer with headers.
        with self.client.post("/query", json={"prompt": question}, timeout=(5, TIMEOUT), name="/query",
                              catch_response=True) as response:
            status, headers = response.status_code or 0, response.headers or {}
            if status != 200:
                response.failure(f"status {status}")
        finished = time.time()
        row = [f"{sent - started_at:.3f}", f"{finished - started_at:.3f}", f"{finished - sent:.3f}", step, users,
               question_id, status, headers.get("x-answer-path", "failed" if status else "no_answer"),
               headers.get("x-llm-calls", ""), headers.get("x-llm-tokens", ""), headers.get("x-jev-calls", ""),
               headers.get("x-jev-tokens", ""), headers.get("x-db-wait-ms", ""),
               json.dumps(stage_times(headers.get("server-timing", "")))]
        with write_lock:
            writer.writerow(row)
            log.flush()


class Steps(LoadTestShape):
    """SCALE_STEPS users, each count held for SCALE_STEP_SECONDS, then stop."""

    def tick(self):
        elapsed = self.get_run_time()
        if elapsed >= STEP_SECONDS * len(STEPS):
            return None
        return STEPS[min(int(elapsed // STEP_SECONDS), len(STEPS) - 1)], SPAWN_RATE


@events.quitting.add_listener
def close_log(**kwargs):
    log.close()
