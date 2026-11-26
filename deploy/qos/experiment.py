"""The QoS experiment: how the backend behaves with one copy and with three, under light and heavy
load, and when a copy is killed. Runs in the kind cluster from `uv run deploy/cluster.py up`.

    uv run deploy/qos/experiment.py                    the LLM is gemma3:1b on this computer's Ollama
    uv run deploy/qos/experiment.py --llm gemma4:e2b   the same, with another model Ollama has
    uv run deploy/qos/experiment.py --llm fake         a fake LLM: a fixed delay, and no limit at all

Each scenario puts Locust load on the backend for --duration seconds. In a kill scenario the
process in one backend container is killed halfway, as in a crash, and Kubernetes restarts it.
The table, two charts and the request logs are written to deploy/qos/results/<time>/.
"""

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as DrawPath
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
CONTEXT = "kind-sw7"  # every kubectl command names it, so no other cluster is ever touched
NAMESPACE = "qos"
BACKEND_URL = "http://localhost:30090"
OLLAMA_URL = "http://host.docker.internal:11434/v1/chat/completions"  # this computer's Ollama, from a pod
FAKE_LLM_URL = "http://fake-llm:8000/v1/chat/completions"

# Chart colors (light chart surface): categorical slots 1 and 2, the "critical" status color, ink.
SURFACE, INK, INK_SECONDARY, INK_MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRIDLINE, BASELINE = "#e1e0d9", "#c3c2b7"
COPY_COLORS = {1: "#2a78d6", 3: "#eb6834"}
FAILED_COLOR = "#d03b3b"


@dataclass
class Scenario:
    name: str
    copies: int
    users: int
    kill: bool = False


@dataclass
class Request:
    finished_at: float
    seconds: float
    ok: bool


@dataclass
class Result:
    scenario: Scenario
    started_at: float
    duration: int
    requests: list[Request]
    killed_at: float | None = None

    @property
    def answered(self) -> list[Request]:
        """Requests answered during the run; the users' last requests may finish after it."""
        end = self.started_at + self.duration
        return [r for r in self.requests if r.ok and r.finished_at <= end]

    @property
    def failed(self) -> list[Request]:
        return [r for r in self.requests if not r.ok]

    @property
    def answers_per_second(self) -> float:
        return len(self.answered) / self.duration

    def percentile(self, fraction: float) -> float:
        seconds = sorted(r.seconds for r in self.requests if r.ok)
        if len(seconds) < 2:
            return seconds[0] if seconds else float("nan")
        return statistics.quantiles(seconds, n=100, method="inclusive")[round(fraction * 100) - 1]

    @property
    def seconds_without_answers(self) -> float:
        """From the last answer before the kill to the first answer after it."""
        finished = sorted(r.finished_at for r in self.requests if r.ok)
        before = [t for t in finished if t <= self.killed_at]
        after = [t for t in finished if t > self.killed_at]
        end = self.started_at + self.duration
        return (after[0] if after else end) - (before[-1] if before else self.started_at)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llm", default="gemma3:1b", metavar="MODEL",
                        help="a model on this computer's Ollama, such as gemma4:e2b, or fake (default: gemma3:1b)")
    parser.add_argument("--duration", type=int, default=60, help="seconds of load per scenario")
    parser.add_argument("--light-users", type=int, default=2)
    parser.add_argument("--heavy-users", type=int, default=24)
    parser.add_argument("--kill-users", type=int, default=8)
    args = parser.parse_args()

    check_cluster()
    fake = args.llm == "fake"
    if not fake:
        check_ollama_model(args.llm)
    scenarios = [
        Scenario("1 copy, light load", 1, args.light_users),
        Scenario("3 copies, light load", 3, args.light_users),
        Scenario("1 copy, heavy load", 1, args.heavy_users),
        Scenario("3 copies, heavy load", 3, args.heavy_users),
        Scenario("1 copy, killed halfway", 1, args.kill_users, kill=True),
        Scenario("3 copies, one killed halfway", 3, args.kill_users, kill=True),
    ]
    llm = "the fake LLM (about 1.4 s per call, no limit)" if fake else f"{args.llm} on this computer's Ollama"

    print(f"Deploying the experiment, with {llm} as the LLM ...", flush=True)
    wait_until_previous_run_is_removed()
    out = HERE / "results" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out.mkdir(parents=True)
    kubectl("apply", "-f", str(HERE.parents[0] / "k8s" / "qos.yaml"), quiet=True)
    kubectl("-n", NAMESPACE, "set", "env", "deployment/backend", f"LLM_API_URL={FAKE_LLM_URL if fake else OLLAMA_URL}",
            f"LLM_MODEL={args.llm}", quiet=True)
    results = []
    try:
        for number, scenario in enumerate(scenarios, start=1):
            set_copies(scenario.copies)
            if number == 1:
                warm_up()
            print(f"[{number}/{len(scenarios)}] {scenario.name}: {scenario.users} users for {args.duration} s ...",
                  flush=True)
            result = run_load(scenario, args.duration, out / f"requests-{number}.csv", out / f"locust-{number}.log")
            results.append(result)
            print(f"      {len(result.answered)} answered, {len(result.failed)} failed, "
                  f"{result.answers_per_second:.1f} answers/s, median {result.percentile(0.5):.1f} s", flush=True)
    finally:
        kubectl("delete", "namespace", NAMESPACE, "--wait=false", quiet=True)

    write_report(results, llm, args.duration, out)
    print(f"\nReport: {out / 'report.md'}")


# ---- Kubernetes ----

def wait_until_previous_run_is_removed() -> None:
    """A run deletes its namespace at the end without waiting; the next one cannot use it until it is gone.
    Two runs at once would scale and kill each other's copies, so a running one is waited for too."""
    deadline = time.time() + 180
    while subprocess.run(["kubectl", "--context", CONTEXT, "get", "namespace", NAMESPACE], capture_output=True).returncode == 0:
        if time.time() > deadline:
            sys.exit(f"The namespace {NAMESPACE} is still there after 3 minutes: another experiment is probably "
                     "running. Wait for it to finish, then try again.")
        time.sleep(2)


def set_copies(copies: int) -> None:
    kubectl("-n", NAMESPACE, "scale", "deployment/backend", f"--replicas={copies}", quiet=True)
    kubectl("-n", NAMESPACE, "rollout", "status", "deployment/fake-llm", "--timeout=180s", quiet=True)
    deadline = time.time() + 180
    while time.time() < deadline:
        pods = backend_pods()
        if len(pods) == copies and all(is_ready(pod) for pod in pods):
            return
        time.sleep(1)
    sys.exit(f"The backend did not get {copies} ready copies within 3 minutes.")


def backend_pods() -> list[dict]:
    """The backend's pods, without the ones shutting down."""
    pods = json.loads(kubectl("-n", NAMESPACE, "get", "pods", "-l", "app=qos-backend", "-o", "json", capture=True))
    return [pod for pod in pods["items"] if "deletionTimestamp" not in pod["metadata"]]


def is_ready(pod: dict) -> bool:
    return any(c["type"] == "Ready" and c["status"] == "True" for c in pod["status"].get("conditions", []))


def kill_one_copy() -> float:
    """Kills the process in one backend container with SIGKILL, from the node it runs on, as in a
    crash. Kubernetes notices and restarts the container. Returns when it was killed."""
    pod = next(pod for pod in backend_pods() if is_ready(pod))
    node = pod["spec"]["nodeName"]  # a kind node is a Docker container with the node's name
    container = pod["status"]["containerStatuses"][0]["containerID"].split("://", 1)[1]
    pid = json.loads(run("docker", "exec", node, "crictl", "inspect", container, capture=True))["info"]["pid"]
    killed_at = time.time()
    run("docker", "exec", node, "kill", "-9", str(pid))
    return killed_at


def kubectl(*args: str, capture: bool = False, quiet: bool = False) -> str:
    return run("kubectl", "--context", CONTEXT, *args, capture=capture or quiet)


def run(*command: str, capture: bool = False) -> str:
    result = subprocess.run(command, text=True, capture_output=capture)
    if result.returncode != 0:
        sys.exit(f"Failed: {' '.join(command)}" + (f"\n{result.stderr.strip()}" if capture else ""))
    return result.stdout if capture else ""


def check_cluster() -> None:
    clusters = subprocess.run(["kind", "get", "clusters"], capture_output=True, text=True).stdout.split()
    if "sw7" not in clusters:
        sys.exit("There is no cluster yet: run `uv run deploy/cluster.py up` first.")


def check_ollama_model(model: str) -> None:
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=5) as response:
            models = {entry["name"] for entry in json.load(response)["models"]}
    except OSError:
        sys.exit("Ollama is not running on this computer. Start it, or use --llm fake.")
    if model not in models and f"{model}:latest" not in models:
        sys.exit(f"Ollama does not have {model} yet: run `ollama pull {model}` first, "
                 "or pick a model it has (`ollama list`) with --llm.")


# ---- Load ----

def warm_up() -> None:
    """A few questions before measuring, so that the LLM is loaded and the first scenario is not slower."""
    request = urllib.request.Request(BACKEND_URL + "/query", data=b'{"prompt": "warm up"}',
                                     headers={"Content-Type": "application/json"})
    for _ in range(3):
        try:
            urllib.request.urlopen(request, timeout=120).read()
        except OSError:
            pass


def run_load(scenario: Scenario, duration: int, request_log: Path, locust_log: Path) -> Result:
    command = [
        sys.executable, "-m", "locust", "-f", str(HERE / "locustfile.py"), "--headless",
        "--users", str(scenario.users), "--spawn-rate", str(scenario.users), "--run-time", f"{duration}s",
        "--stop-timeout", "15", "--host", BACKEND_URL, "--only-summary", "--exit-code-on-error", "0",
    ]
    killed = {}
    timer = threading.Timer(duration / 2, lambda: killed.update(at=kill_one_copy())) if scenario.kill else None
    started_at = time.time()
    if timer:
        timer.start()
    with open(locust_log, "w", encoding="utf-8") as output:
        subprocess.run(command, env={**os.environ, "QOS_REQUEST_LOG": str(request_log)},
                       stdout=output, stderr=subprocess.STDOUT, check=True)
    if timer:
        timer.join()
    with open(request_log, encoding="utf-8") as log:
        requests = [Request(float(row["finished_at"]), float(row["seconds"]), row["ok"] == "1") for row in csv.DictReader(log)]
    return Result(scenario, started_at, duration, requests, killed.get("at"))


# ---- Report ----

def write_report(results: list[Result], llm: str, duration: int, out: Path) -> None:
    load = [r for r in results if not r.scenario.kill]
    kills = [r for r in results if r.scenario.kill]
    lines = [
        f"# QoS experiment, {datetime.now():%Y-%m-%d %H:%M}",
        "",
        f"LLM: {llm}. Each question makes 2 LLM calls; each copy answers at most 8 questions at "
        f"once; every scenario ran for {duration} s.",
        "",
        "| Scenario | Copies | Users | Answered | Failed | Answers/s | Median | 95th percentile |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(f"| {r.scenario.name} | {r.scenario.copies} | {r.scenario.users} | {len(r.answered)} | "
                     f"{len(r.failed)} | {r.answers_per_second:.1f} | {r.percentile(0.5):.1f} s | {r.percentile(0.95):.1f} s |")
    lines += ["", "## A copy killed halfway", "", "| Scenario | Failed requests | Time without answers |", "|---|---|---|"]
    for r in kills:
        lines.append(f"| {r.scenario.name} | {len(r.failed)} | {r.seconds_without_answers:.1f} s |")
    lines += ["", "![Answers per second and response time](load.png)", "", "![A copy killed halfway](kill.png)", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    draw_load_chart(load, out / "load.png")
    draw_kill_chart(kills, out / "kill.png")


def style(ax, title: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=11, pad=10)
    ax.grid(axis="y", color=GRIDLINE, linewidth=1, linestyle="solid")
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(colors=INK_MUTED, labelcolor=INK_SECONDARY, length=0, labelsize=9)


def column(ax, x: float, width: float, height: float, color: str) -> None:
    """A column with a 4 px rounded top and a square base."""
    to_data = ax.transData.inverted()
    origin = to_data.transform((0, 0))
    rx, ry = abs(to_data.transform((4, 4)) - origin)
    rx, ry = min(rx, width / 2), min(ry, height)
    left, right = x - width / 2, x + width / 2
    path = DrawPath(
        [(left, 0), (left, height - ry), (left, height), (left + rx, height), (right - rx, height),
         (right, height), (right, height - ry), (right, 0), (left, 0)],
        [DrawPath.MOVETO, DrawPath.LINETO, DrawPath.CURVE3, DrawPath.CURVE3, DrawPath.LINETO,
         DrawPath.CURVE3, DrawPath.CURVE3, DrawPath.LINETO, DrawPath.CLOSEPOLY],
    )
    ax.add_patch(PathPatch(path, facecolor=color, edgecolor="none"))


def draw_load_chart(results: list[Result], path: Path) -> None:
    loads = sorted({r.scenario.users for r in results})
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150, facecolor=SURFACE)
    measures = [("Answers per second", lambda r: r.answers_per_second, "{:.1f}"),
                ("Median response time (s)", lambda r: r.percentile(0.5), "{:.1f}")]
    for ax, (title, value, label) in zip(axes, measures):
        style(ax, title)
        top = max(value(r) for r in results) * 1.25
        ax.set_xlim(-0.6, len(loads) - 0.4)
        ax.set_ylim(0, top)
        figure.canvas.draw()  # the pixel scale is needed to size the columns
        pixel = ax.transData.inverted().transform((1, 0))[0] - ax.transData.inverted().transform((0, 0))[0]
        width, gap = min(0.3, 24 * pixel), 2 * pixel
        for i, users in enumerate(loads):
            for side, copies in ((-1, 1), (1, 3)):
                result = next(r for r in results if r.scenario.users == users and r.scenario.copies == copies)
                x = i + side * (width + gap) / 2
                column(ax, x, width, value(result), COPY_COLORS[copies])
                ax.text(x, value(result) + top * 0.02, label.format(value(result)), ha="center", va="bottom",
                        fontsize=9, color=INK_SECONDARY)
        ax.set_xticks(range(len(loads)), [f"{'Light' if u == loads[0] else 'Heavy'} load\n{u} users" for u in loads])
    figure.legend(handles=[Patch(color=COPY_COLORS[1], label="1 copy"), Patch(color=COPY_COLORS[3], label="3 copies")],
                  loc="upper center", ncol=2, frameon=False, fontsize=9, labelcolor=INK_SECONDARY)
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    figure.savefig(path, facecolor=SURFACE)
    plt.close(figure)


def draw_kill_chart(results: list[Result], path: Path) -> None:
    """The running total of answered requests: a flat stretch is a time without answers."""
    figure, axes = plt.subplots(len(results), 1, figsize=(10, 3.2 * len(results)), dpi=150, sharex=True,
                                facecolor=SURFACE)
    for ax, result in zip(axes, results):
        answered = sorted(r.finished_at - result.started_at for r in result.answered)
        failed = sorted(r.finished_at - result.started_at for r in result.failed)
        killed = result.killed_at - result.started_at
        color = COPY_COLORS[result.scenario.copies]
        style(ax, f"{result.scenario.name}: {len(failed)} failed, "
                  f"{result.seconds_without_answers:.1f} s without answers")
        # The stretch from the last answer before the kill to the first one after it.
        before = [t for t in answered if t <= killed]
        after = [t for t in answered if t > killed]
        ax.axvspan(before[-1] if before else 0, after[0] if after else result.duration, color=GRIDLINE, linewidth=0)
        ax.step([0, *answered, result.duration], [0, *range(1, len(answered) + 1), len(answered)], where="post",
                color=color, linewidth=2, solid_joinstyle="round", solid_capstyle="round")
        if failed:
            on_line = [sum(1 for t in answered if t <= f) for f in failed]
            ax.scatter(failed, on_line, marker="X", s=64, color=FAILED_COLOR, edgecolors=SURFACE, linewidths=1.5,
                       zorder=3)
        ax.axvline(killed, color=INK_SECONDARY, linewidth=1)
        ax.annotate("copy killed", (killed, 1), xycoords=("data", "axes fraction"), xytext=(4, -4),
                    textcoords="offset points", ha="left", va="top", fontsize=9, color=INK_SECONDARY)
        ax.set_ylabel("answered so far", color=INK_SECONDARY, fontsize=9)
        ax.set_ylim(bottom=0)
        ax.legend(handles=[Line2D([], [], color=color, linewidth=2, label="answered requests"),
                           Line2D([], [], color=FAILED_COLOR, marker="X", linestyle="none", markersize=8,
                                  label="failed request"),
                           Patch(color=GRIDLINE, label="no answers")],
                  loc="upper left", frameon=False, fontsize=9, labelcolor=INK_SECONDARY)
    axes[-1].set_xlim(0, results[0].duration)
    axes[-1].xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[-1].set_xlabel("seconds since the load started", color=INK_SECONDARY, fontsize=9)
    figure.tight_layout()
    figure.savefig(path, facecolor=SURFACE)
    plt.close(figure)


if __name__ == "__main__":
    main()
