"""Helpers for building the per-request Locust JSON report."""

import json
import math
from datetime import datetime
from pathlib import Path
from uuid import uuid4


def capture_run_config(
    host: str | None, options: object | None, runner: object | None,
    wait_min_seconds: int, wait_max_seconds: int,
) -> dict:
    users = getattr(options, "num_users", None)
    if users is None:
        users = getattr(runner, "target_user_count", None)
    spawn_rate = getattr(options, "spawn_rate", None)
    if spawn_rate is None:
        spawn_rate = getattr(runner, "spawn_rate", None)
    return {
        "host": host,
        "users": users,
        "spawn_rate_per_second": spawn_rate,
        "run_time_seconds": getattr(options, "run_time", None),
        "headless": getattr(options, "headless", None),
        "wait_time_seconds": {
            "min": wait_min_seconds,
            "max": wait_max_seconds,
        },
    }


def parse_server_timing(value: str | None) -> tuple[float | None, dict[str, float]]:
    total_ms = None
    stages_ms = {}
    if not value:
        return total_ms, stages_ms

    for metric in value.split(","):
        parts = [part.strip() for part in metric.split(";")]
        duration = next((part[4:] for part in parts[1:] if part.startswith("dur=")), None)
        if duration is None:
            raise ValueError(f"Server-Timing metric is missing its duration: {metric}")
        try:
            duration_ms = float(duration)
        except ValueError as error:
            raise ValueError(f"Invalid Server-Timing duration: {metric}") from error

        if parts[0] == "total":
            total_ms = duration_ms
        else:
            stages_ms[parts[0]] = duration_ms

    return total_ms, stages_ms


def summarize_requests(requests: list[dict]) -> dict:
    client_times = [request["client_ms"] for request in requests]
    server_times = [request["server_ms"] for request in requests if request["server_ms"] is not None]
    stage_values: dict[str, list[float]] = {}
    statuses: dict[str, int] = {}
    failed = 0

    for request in requests:
        status = request["status"]
        statuses[str(status)] = statuses.get(str(status), 0) + 1
        failed += status is None or status == 0 or status >= 400
        for stage, duration in request["stages_ms"].items():
            stage_values.setdefault(stage, []).append(duration)

    ordered_client_times = sorted(client_times)
    p95_client_ms = (
        ordered_client_times[max(0, math.ceil(len(ordered_client_times) * 0.95) - 1)]
        if ordered_client_times else None
    )
    return {
        "request_count": len(requests),
        "failed_requests": failed,
        "status_counts": statuses,
        "client_average_seconds": round(sum(client_times) / len(client_times) / 1000, 3) if client_times else None,
        "client_p95_seconds": round(p95_client_ms / 1000, 3) if p95_client_ms is not None else None,
        "server_average_seconds": round(sum(server_times) / len(server_times) / 1000, 3) if server_times else None,
        "stage_total_seconds": {
            stage: round(sum(values) / 1000, 3) for stage, values in sorted(stage_values.items())
        },
        "stage_average_seconds_per_request": {
            stage: round(sum(values) / len(values) / 1000, 3) for stage, values in sorted(stage_values.items())
        },
        "stage_sample_counts": {stage: len(values) for stage, values in sorted(stage_values.items())},
    }


def write_report(
    requests: list[dict], config: dict, started_at: datetime, finished_at: datetime, results_dir: Path,
) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    filename = f"locust-{started_at.strftime('%Y%m%dT%H%M%S')}-{uuid4().hex[:8]}.json"
    result_path = results_dir / filename
    duration_seconds = max(0.0, (finished_at - started_at).total_seconds())
    summary = summarize_requests(requests)
    summary["test_duration_seconds"] = round(duration_seconds, 3)
    summary["actual_requests_per_second"] = (
        round(len(requests) / duration_seconds, 3) if duration_seconds else None
    )
    report = {
        "config": config,
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "summary": summary,
        "requests": requests,
    }
    result_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return result_path
