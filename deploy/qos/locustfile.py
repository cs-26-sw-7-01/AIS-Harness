"""The load in the QoS experiment (deploy/qos/experiment.py): each simulated user asks a question,
waits for the answer, pauses 1-2 s, and asks again. Every request is written to the CSV file named
by QOS_REQUEST_LOG, from which the experiment computes its numbers and charts.
"""

import csv
import json
import os
import random
from pathlib import Path

from locust import HttpUser, between, events, task

QUESTIONS = json.loads(
    (Path(__file__).resolve().parents[2] / "tests" / "load_testing" / "questions.json").read_text(encoding="utf-8")
)

log = open(os.environ["QOS_REQUEST_LOG"], "w", newline="", encoding="utf-8")
writer = csv.writer(log)
writer.writerow(["finished_at", "seconds", "ok", "status"])


@events.request.add_listener
def record(start_time, response_time, exception, response=None, **kwargs):
    # The HTTP status, or 0 when there was none: the connection failed or the answer did not come in time.
    status = getattr(response, "status_code", None) or 0
    writer.writerow([f"{start_time + response_time / 1000:.3f}", f"{response_time / 1000:.3f}", int(exception is None),
                     status])


@events.quitting.add_listener
def close_log(**kwargs):
    log.close()


class Asker(HttpUser):
    wait_time = between(1, 2)

    @task
    def ask(self):
        # A short connect timeout: connecting to a copy that just died fails at once instead of hanging.
        self.client.post("/query", json={"prompt": random.choice(QUESTIONS)}, timeout=(3, 60))
