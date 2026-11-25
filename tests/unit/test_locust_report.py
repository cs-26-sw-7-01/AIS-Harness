"""The Locust per-request JSON report and its stage-time summary."""

import importlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

load_testing_dir = Path(__file__).parents[1] / "load_testing"
sys.path.insert(0, str(load_testing_dir))
try:
    reporting = importlib.import_module("reporting")
finally:
    sys.path.remove(str(load_testing_dir))


def test_run_config_records_locust_options_and_wait_range():
    config = reporting.capture_run_config(
        "http://localhost:8080",
        SimpleNamespace(num_users=50, spawn_rate=5.0, run_time=600, headless=True),
        SimpleNamespace(target_user_count=50, spawn_rate=5.0),
        1,
        5,
    )

    assert config == {
        "host": "http://localhost:8080",
        "users": 50,
        "spawn_rate_per_second": 5.0,
        "run_time_seconds": 600,
        "headless": True,
        "wait_time_seconds": {"min": 1, "max": 5},
    }


def test_server_timing_header_separates_total_and_stage_durations():
    total_ms, stages_ms = reporting.parse_server_timing(
        "total;dur=1200.0, embed_question;dur=120.0, jev;dur=400.0"
    )

    assert total_ms == 1200.0
    assert stages_ms == {"embed_question": 120.0, "jev": 400.0}


def test_report_summary_includes_cumulative_and_per_request_stage_seconds():
    summary = reporting.summarize_requests([
        {
            "status": 200, "client_ms": 1500.0, "server_ms": 1200.0,
            "stages_ms": {"embed_question": 200.0, "jev": 400.0},
        },
        {
            "status": 500, "client_ms": 2500.0, "server_ms": 2100.0,
            "stages_ms": {"embed_question": 300.0, "plan_generation": 900.0},
        },
    ])

    assert summary == {
        "request_count": 2,
        "failed_requests": 1,
        "status_counts": {"200": 1, "500": 1},
        "client_average_seconds": 2.0,
        "client_p95_seconds": 2.5,
        "server_average_seconds": 1.65,
        "stage_total_seconds": {"embed_question": 0.5, "jev": 0.4, "plan_generation": 0.9},
        "stage_average_seconds_per_request": {
            "embed_question": 0.25, "jev": 0.4, "plan_generation": 0.9,
        },
        "stage_sample_counts": {"embed_question": 2, "jev": 1, "plan_generation": 1},
    }


def test_locust_connection_errors_count_as_failures():
    summary = reporting.summarize_requests([
        {
            "status": 0, "client_ms": 1000.0, "server_ms": None,
            "stages_ms": {},
        },
    ])

    assert summary["failed_requests"] == 1
    assert summary["status_counts"] == {"0": 1}


def test_report_is_written_with_summary_and_per_request_rows(tmp_path):
    started_at = datetime(2026, 11, 25, 10, 0, tzinfo=timezone.utc)
    finished_at = datetime(2026, 11, 25, 10, 1, tzinfo=timezone.utc)
    config = {"users": 10, "spawn_rate_per_second": 1}
    requests = [{
        "request_id": "test-id", "status": 200, "path": "cache_reuse",
        "client_ms": 100.0, "server_ms": 80.0, "stages_ms": {"jev": 40.0},
    }]

    result_path = reporting.write_report(requests, config, started_at, finished_at, tmp_path)
    report = json.loads(result_path.read_text(encoding="utf-8"))
    assert list(report)[0] == "config"
    assert report["config"] == config
    assert report["summary"]["stage_average_seconds_per_request"] == {"jev": 0.04}
    assert report["summary"]["test_duration_seconds"] == 60.0
    assert report["summary"]["actual_requests_per_second"] == 0.017
    assert report["requests"] == requests
