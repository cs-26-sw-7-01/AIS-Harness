import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from locust import HttpUser, between, events, task
from requests.exceptions import RequestException

from get_question import get_question
from reporting import capture_run_config, parse_server_timing, write_report

RESULTS_DIR = Path(__file__).resolve().parent / "results"
WAIT_MIN_SECONDS = 1
WAIT_MAX_SECONDS = 5
REQUEST_RESULTS: list[dict] = []
RUN_STARTED_AT: datetime | None = None
RUN_CONFIG: dict = {}


@events.test_start.add_listener
def reset_results(environment, **kwargs):
    global RUN_CONFIG, RUN_STARTED_AT
    REQUEST_RESULTS.clear()
    RUN_STARTED_AT = datetime.now(timezone.utc)
    RUN_CONFIG = capture_run_config(
        environment.host,
        environment.parsed_options,
        environment.runner,
        WAIT_MIN_SECONDS,
        WAIT_MAX_SECONDS,
    )


@events.test_stop.add_listener
def write_results(environment, **kwargs):
    started_at = RUN_STARTED_AT or datetime.now(timezone.utc)
    finished_at = datetime.now(timezone.utc)
    result_path = write_report(REQUEST_RESULTS, RUN_CONFIG, started_at, finished_at, RESULTS_DIR)
    print(f"Saved detailed Locust results to {result_path}")


class WebsiteUser(HttpUser):

    wait_time = between(WAIT_MIN_SECONDS, WAIT_MAX_SECONDS)

    @task
    def query(self):
        request_id = str(uuid4())
        started = time.perf_counter()
        try:
            with self.client.post(
                "/query",
                json={"prompt": get_question(), "request_id": request_id},
                headers={"X-Collect-Timings": "true"},
                catch_response=True,
            ) as response:
                client_ms = round((time.perf_counter() - started) * 1000, 1)
                server_ms, stages_ms = parse_server_timing(response.headers.get("Server-Timing"))
                REQUEST_RESULTS.append({
                    "request_id": request_id,
                    "status": response.status_code,
                    "path": response.headers.get("X-Query-Path"),
                    "client_ms": client_ms,
                    "server_ms": server_ms,
                    "stages_ms": stages_ms,
                })
        except RequestException:
            REQUEST_RESULTS.append({
                "request_id": request_id,
                "status": None,
                "path": None,
                "client_ms": round((time.perf_counter() - started) * 1000, 1),
                "server_ms": None,
                "stages_ms": {},
                "error": "request_error",
            })
            raise