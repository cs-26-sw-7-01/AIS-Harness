"""The QoS experiment: how the backend behaves as the load grows, with more copies, and when
something breaks. Runs in the kind cluster from `uv run deploy/cluster.py up`, in its own namespace,
with a simulated pipeline (deploy/qos/sim_server.py) and, by default, a fake LLM (fake_llm.py).

    uv run deploy/qos/experiment.py                           every family once, 60 s runs (~25 min)
    uv run deploy/qos/experiment.py --suite full --repeat 3   more scenarios, each three times (~2 h)
    uv run deploy/qos/experiment.py --only load,crash         some of the families
    uv run deploy/qos/experiment.py --llm gemma4:e2b          a model on this computer's Ollama
    uv run deploy/qos/experiment.py --dry-run                 only show what would run

The families, where N users fill one copy (--copy-users):
    load      1 and 3 copies as the users grow from N to 4N (full: N/2 to 6N): where answers slow down
    scaling   1, 3 and 6 copies (full: 1, 2, 3, 6), each with 2N users per copy: answers/s per copy count
    crash     3 copies, one killed halfway (full: also two at once), as in a crash (SIGKILL)
    frozen    3 copies, the worker node of one frozen for a while (docker pause), as a hung machine
    update    3 copies, replaced one by one during the load (kubectl rollout restart)
    llm       3 copies, the fake LLM slow (5 s per call), then failing 10% of its calls
    overload  1 copy with 5N users, with no limit on waiting questions and with at most 8 waiting

Each user asks a question, waits for the answer, pauses 1-2 s and asks again (locustfile.py).
The table, the charts and the request logs are written to deploy/qos/results/<time>/.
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
from dataclasses import dataclass, field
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
CLUSTER = "sw7"
CONTEXT = f"kind-{CLUSTER}"  # every kubectl command names it, so no other cluster is ever touched
NAMESPACE = "qos"
BACKEND_URL = "http://localhost:30090"
OLLAMA_URL = "http://host.docker.internal:11434/v1/chat/completions"  # this computer's Ollama, from a pod
FAKE_LLM_URL = "http://fake-llm:8000/v1/chat/completions"
FAKE_LLM_DEFAULTS = {"FAKE_LLM_MEDIAN_SECONDS": "1.4", "FAKE_LLM_ERROR_RATE": "0"}
FAMILIES = ("load", "scaling", "crash", "frozen", "update", "llm", "overload")
WARMUP_SECONDS = 10  # the start of a steady run, while the users start, is not measured
RUN_OVERHEAD_SECONDS = 25  # for the time estimate: scaling, the idle check and the users stopping

# Chart colors (light chart surface): categorical slots 1 and 2 for 1 and 3 copies, slot 3 for
# any other count, the "critical" status color, ink.
SURFACE, INK, INK_SECONDARY, INK_MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRIDLINE, BASELINE = "#e1e0d9", "#c3c2b7"
COPY_COLORS = {1: "#2a78d6", 3: "#eb6834"}
OTHER_COPIES_COLOR = "#1baf7a"
FAILED_COLOR = "#d03b3b"


@dataclass
class Scenario:
    family: str
    name: str
    copies: int
    users: int
    duration: int
    # What goes wrong during the run: (when, as a share of the run, what).
    faults: list[tuple[float, str]] = field(default_factory=list)
    llm_env: dict[str, str] = field(default_factory=dict)  # the fake LLM's settings, beyond its defaults
    backend_env: dict[str, str] = field(default_factory=dict)  # the backend's extra settings


@dataclass
class Event:
    at: float  # seconds since the run started
    label: str


@dataclass
class Request:
    finished_at: float
    seconds: float
    ok: bool
    status: int  # 0: no answer at all (the connection failed or the time ran out)


@dataclass
class Result:
    scenario: Scenario
    repeat: int
    started_at: float
    requests: list[Request]
    events: list[Event]

    @property
    def window(self) -> tuple[float, float]:
        """The measured part of the run: all of it when something goes wrong in it, otherwise
        without the first seconds, while the users start."""
        skip = 0 if self.scenario.faults else min(WARMUP_SECONDS, self.scenario.duration / 4)
        return self.started_at + skip, self.started_at + self.scenario.duration

    @property
    def answered(self) -> list[Request]:
        """Requests answered in the measured part; the users' last requests may finish after it."""
        start, end = self.window
        return [r for r in self.requests if r.ok and start < r.finished_at <= end]

    @property
    def failed(self) -> list[Request]:
        return [r for r in self.requests if not r.ok]

    @property
    def turned_away(self) -> list[Request]:
        """Failed at once because the copy was full (503), rather than after waiting."""
        return [r for r in self.failed if r.status == 503]

    @property
    def failed_share(self) -> float:
        return len(self.failed) / max(1, len(self.requests))

    @property
    def answers_per_second(self) -> float:
        start, end = self.window
        return len(self.answered) / (end - start)

    def percentile(self, fraction: float) -> float:
        seconds = sorted(r.seconds for r in self.answered)
        if len(seconds) < 2:
            return seconds[0] if seconds else float("nan")
        return statistics.quantiles(seconds, n=100, method="inclusive")[round(fraction * 100) - 1]

    @property
    def gap(self) -> tuple[float, float] | None:
        """From the last answer before the first fault to the first answer after it, in seconds
        since the start; None without faults."""
        if not self.events:
            return None
        fault = self.events[0].at
        finished = sorted(r.finished_at - self.started_at for r in self.requests if r.ok)
        before = [t for t in finished if t <= fault]
        after = [t for t in finished if t > fault]
        return (before[-1] if before else 0.0), (after[0] if after else float(self.scenario.duration))

    @property
    def seconds_without_answers(self) -> float:
        return self.gap[1] - self.gap[0] if self.gap else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llm", default="fake", metavar="MODEL",
                        help="fake (the default), or a model on this computer's Ollama, such as gemma4:e2b")
    parser.add_argument("--suite", choices=["quick", "full"], default="quick")
    parser.add_argument("--only", metavar="FAMILIES", help=f"comma-separated, from: {', '.join(FAMILIES)}")
    parser.add_argument("--repeat", type=int, default=1, help="runs of each scenario; the report shows medians")
    parser.add_argument("--duration", type=int, default=60, help="seconds of load per run (a frozen node: twice)")
    parser.add_argument("--copy-users", type=int, metavar="N",
                        help="users that fill one copy: 12 with the fake LLM (default), 1 with Ollama")
    parser.add_argument("--dry-run", action="store_true", help="show the runs and how long they take, then stop")
    args = parser.parse_args()
    fake = args.llm == "fake"
    families = args.only.split(",") if args.only else list(FAMILIES)
    if unknown := [family for family in families if family not in FAMILIES]:
        parser.error(f"unknown families: {', '.join(unknown)} (there are: {', '.join(FAMILIES)})")
    if args.repeat < 1 or args.duration < 20 or (args.copy_users is not None and args.copy_users < 1):
        parser.error("--repeat and --copy-users must be 1 or more, and --duration at least 20")
    if not fake and "llm" in families:
        families.remove("llm")
        print("The llm family changes the fake LLM, so it is left out with Ollama.")
    users_per_copy = args.copy_users or (12 if fake else 1)
    scenarios = plan(args.suite, families, users_per_copy, args.duration)
    print_plan(scenarios, args.repeat)
    if args.dry_run or not scenarios:
        return

    check_cluster()
    if not fake:
        check_ollama_model(args.llm)
    llm = "the fake LLM (about 1.4 s per call, no limit)" if fake else f"{args.llm} on this computer's Ollama"
    print(f"\nDeploying the experiment, with {llm} as the LLM ...", flush=True)
    thaw_frozen_nodes()
    wait_until_previous_run_is_removed()
    out = HERE / "results" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out.mkdir(parents=True)
    kubectl("apply", "-f", str(HERE.parents[0] / "k8s" / "qos.yaml"), quiet=True)
    set_env("backend", {"LLM_API_URL": FAKE_LLM_URL if fake else OLLAMA_URL, "LLM_MODEL": args.llm})
    settings = {"llm": dict(FAKE_LLM_DEFAULTS), "backend": {}}  # what the manifest starts with
    results, usual_seconds = [], None
    try:
        total = len(scenarios) * args.repeat
        for repeat in range(1, args.repeat + 1):
            for scenario in scenarios:
                number = len(results) + 1
                apply_settings(scenario, settings)
                set_copies(scenario.copies)
                if usual_seconds is None:
                    usual_seconds = warm_up()
                print(f"[{number}/{total}] {scenario.family}: {scenario.name} ({scenario.copies} "
                      f"{copies_word(scenario.copies)}, {scenario.users} {users_word(scenario.users)}, {scenario.duration} s) ...",
                      flush=True)
                result = run_load(scenario, repeat, out / f"requests-{number}.csv", out / f"locust-{number}.log")
                results.append(result)
                print(f"      {len(result.answered)} answered, {len(result.failed)} failed "
                      f"({len(result.turned_away)} turned away), {result.answers_per_second:.1f} answers/s, "
                      f"median {result.percentile(0.5):.1f} s", flush=True)
                wait_until_idle(usual_seconds, scenario)
    finally:
        thaw_frozen_nodes()
        kubectl("delete", "namespace", NAMESPACE, "--wait=false", quiet=True)
        if results:
            write_report(results, llm, users_per_copy, out)
            print(f"\nReport: {out / 'report.md'}")


def plan(suite: str, families: list[str], n: int, duration: int) -> list[Scenario]:
    """The scenarios of the suite, family by family. The ones that change settings come last."""
    full = suite == "full"
    load_shares = (0.5, 1, 2, 3, 4, 6) if full else (1, 2, 4)
    busy = 2 * n  # with 3 copies: two thirds of what they can answer
    scenarios = {
        "load": [Scenario("load", f"{copies} {copies_word(copies)}, {users} {users_word(users)}", copies, users, duration)
                 for copies in (1, 3) for users in sorted({max(1, round(n * share)) for share in load_shares})],
        "scaling": [Scenario("scaling", f"{copies} {copies_word(copies)}", copies, 2 * n * copies, duration)
                    for copies in ((1, 2, 3, 6) if full else (1, 3, 6))],
        "crash": [Scenario("crash", "1 of 3 copies killed", 3, busy, duration, [(0.5, "kill one")])]
        + ([Scenario("crash", "2 of 3 copies killed", 3, busy, duration, [(0.5, "kill two")])] if full else []),
        # Twice as long: Kubernetes takes 40-50 s to notice a node that stopped answering.
        "frozen": [Scenario("frozen", f"a worker frozen for {duration} s", 3, busy, 2 * duration,
                            [(0.25, "freeze"), (0.75, "thaw")])],
        "update": [Scenario("update", "rolling update", 3, busy, duration, [(1 / 3, "update")])],
        "llm": [Scenario("llm", "LLM at 5 s per call", 3, busy, duration, llm_env={"FAKE_LLM_MEDIAN_SECONDS": "5"}),
                Scenario("llm", "LLM failing 10% of calls", 3, busy, duration, llm_env={"FAKE_LLM_ERROR_RATE": "0.1"})],
        "overload": [Scenario("overload", "no limit on waiting", 1, 5 * n, duration),
                     Scenario("overload", "at most 8 waiting", 1, 5 * n, duration,
                              backend_env={"SIM_MAX_WAITING": "8"})],
    }
    return [scenario for family in FAMILIES if family in families for scenario in scenarios[family]]


def print_plan(scenarios: list[Scenario], repeat: int) -> None:
    seconds = repeat * sum(scenario.duration + RUN_OVERHEAD_SECONDS for scenario in scenarios) + 60
    print(f"{len(scenarios) * repeat} runs ({len(scenarios)} scenarios"
          f"{f' x {repeat}' if repeat > 1 else ''}), about {round(seconds / 60)} minutes:")
    for scenario in scenarios:
        print(f"  {scenario.family:9} {scenario.name:27} {scenario.copies} {copies_word(scenario.copies):6} "
              f"{scenario.users:4} {users_word(scenario.users):5}  {scenario.duration} s")


def copies_word(copies: int) -> str:
    return "copy" if copies == 1 else "copies"


def users_word(users: int) -> str:
    return "user" if users == 1 else "users"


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


def apply_settings(scenario: Scenario, current: dict) -> None:
    """Gives the fake LLM and the backend the scenario's settings, when they are not already set.
    Each change restarts that deployment's copies."""
    llm = {**FAKE_LLM_DEFAULTS, **scenario.llm_env}
    if llm != current["llm"]:
        set_env("fake-llm", llm)
        current["llm"] = llm
    if scenario.backend_env != current["backend"]:
        set_env("backend", scenario.backend_env, remove=[key for key in current["backend"] if key not in scenario.backend_env])
        current["backend"] = dict(scenario.backend_env)


def set_env(deployment: str, values: dict[str, str], remove: list[str] = ()) -> None:
    """Sets (and removes) environment variables, and waits until every copy runs with them."""
    changes = [f"{key}={value}" for key, value in values.items()] + [f"{key}-" for key in remove]
    if changes:
        kubectl("-n", NAMESPACE, "set", "env", f"deployment/{deployment}", *changes, quiet=True)
        kubectl("-n", NAMESPACE, "rollout", "status", f"deployment/{deployment}", "--timeout=180s", quiet=True)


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


def inject(fault: str, frozen: list[str]) -> str:
    """Makes one thing go wrong, and returns what to call it in the charts."""
    if fault in ("kill one", "kill two"):
        killed = kill_copies(1 if fault == "kill one" else 2)
        return "copy killed" if killed == 1 else f"{killed} copies killed"
    if fault == "freeze":
        frozen.append(freeze_node())
        return f"{frozen[-1]} frozen"
    if fault == "thaw":
        thaw_frozen_nodes()
        frozen.clear()
        return "node back"
    if fault == "update":
        kubectl("-n", NAMESPACE, "rollout", "restart", "deployment/backend", quiet=True)
        return "rolling update"
    raise ValueError(f"unknown fault: {fault}")


def kill_copies(count: int) -> int:
    """Kills the process in `count` backend containers with SIGKILL, from the nodes they run on,
    as in a crash. Kubernetes notices and restarts the containers. Returns how many were killed."""
    targets = []
    for pod in [pod for pod in backend_pods() if is_ready(pod)][:count]:
        node = pod["spec"]["nodeName"]  # a kind node is a Docker container with the node's name
        container = pod["status"]["containerStatuses"][0]["containerID"].split("://", 1)[1]
        targets.append((node, json.loads(run("docker", "exec", node, "crictl", "inspect", container, capture=True))["info"]["pid"]))
    for node, pid in targets:  # looked up first, so that they die at the same moment
        run("docker", "exec", node, "kill", "-9", str(pid))
    return len(targets)


def freeze_node() -> str:
    """Freezes every process on the worker node of one backend copy (docker pause), as a machine
    that hangs: its copies stop answering, but their connections stay open. Returns the node."""
    node = next(pod for pod in backend_pods() if is_ready(pod))["spec"]["nodeName"]
    if node == f"{CLUSTER}-control-plane":
        raise RuntimeError("will not freeze the control plane: the API server and the ports to this computer run there")
    run("docker", "pause", node)
    return node


def thaw_frozen_nodes() -> None:
    """Unpauses every frozen node of the cluster, also one left by a run that was stopped."""
    paused = subprocess.run(["docker", "ps", "--filter", f"label=io.x-k8s.kind.cluster={CLUSTER}", "--filter",
                             "status=paused", "--format", "{{.Names}}"], capture_output=True, text=True).stdout.split()
    for node in paused:
        subprocess.run(["docker", "unpause", node], capture_output=True)


def kubectl(*args: str, capture: bool = False, quiet: bool = False) -> str:
    return run("kubectl", "--context", CONTEXT, *args, capture=capture or quiet)


def run(*command: str, capture: bool = False) -> str:
    result = subprocess.run(command, text=True, capture_output=capture)
    if result.returncode != 0:
        sys.exit(f"Failed: {' '.join(command)}" + (f"\n{result.stderr.strip()}" if capture else ""))
    return result.stdout if capture else ""


def check_cluster() -> None:
    try:
        clusters = subprocess.run(["kind", "get", "clusters"], capture_output=True, text=True).stdout.split()
    except FileNotFoundError:
        sys.exit("kind is not installed (on macOS: `brew install kind`).")
    if CLUSTER not in clusters:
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

def ask(prompt: str, timeout: float) -> float | None:
    """One question to the backend: how long its answer took, or None when it failed."""
    request = urllib.request.Request(BACKEND_URL + "/query", data=json.dumps({"prompt": prompt}).encode(),
                                     headers={"Content-Type": "application/json"})
    started = time.time()
    try:
        urllib.request.urlopen(request, timeout=timeout).read()
        return time.time() - started
    except OSError:
        return None


def warm_up() -> float:
    """A few questions before measuring, so that the LLM is loaded and the first run is not slower.
    Returns how long an answer usually takes without load."""
    seconds = [s for s in (ask("warm up", 120) for _ in range(3)) if s is not None]
    return statistics.median(seconds) if seconds else 5.0


def wait_until_idle(usual_seconds: float, scenario: Scenario) -> None:
    """After an overloaded run the copies still answer questions that nobody waits for any more,
    which would slow the next run. It starts when three questions in a row are answered about as
    fast as without load, or after 3 minutes, with the copies restarted."""
    slower = float({**FAKE_LLM_DEFAULTS, **scenario.llm_env}["FAKE_LLM_MEDIAN_SECONDS"]) / float(FAKE_LLM_DEFAULTS["FAKE_LLM_MEDIAN_SECONDS"])
    limit = max(5.0, 3 * usual_seconds * slower)
    deadline = time.time() + 180
    fast = 0
    while fast < 3:
        if time.time() > deadline:
            print("      The copies are still busy after 3 minutes, so they are restarted.", flush=True)
            kubectl("-n", NAMESPACE, "rollout", "restart", "deployment/backend", quiet=True)
            kubectl("-n", NAMESPACE, "rollout", "status", "deployment/backend", "--timeout=180s", quiet=True)
            return
        seconds = ask("idle check", timeout=60)
        fast = fast + 1 if seconds is not None and seconds < limit else 0


def run_load(scenario: Scenario, repeat: int, request_log: Path, locust_log: Path) -> Result:
    command = [
        sys.executable, "-m", "locust", "-f", str(HERE / "locustfile.py"), "--headless",
        "--users", str(scenario.users), "--spawn-rate", str(scenario.users), "--run-time", f"{scenario.duration}s",
        "--stop-timeout", "15", "--host", BACKEND_URL, "--only-summary", "--exit-code-on-error", "0",
    ]
    events, frozen = [], []
    started_at = time.time()

    def fault_at(fraction: float, fault: str) -> threading.Timer:
        def happen():
            try:
                label = inject(fault, frozen)
            except BaseException as error:  # run() exits on a failed command; that must not go unnoticed
                label = f"{fault} failed"
                print(f"      Could not {fault}: {error}", flush=True)
            events.append(Event(time.time() - started_at, label))
        return threading.Timer(fraction * scenario.duration, happen)

    timers = [fault_at(fraction, fault) for fraction, fault in scenario.faults]
    for timer in timers:
        timer.start()
    try:
        with open(locust_log, "w", encoding="utf-8") as output:
            subprocess.run(command, env={**os.environ, "QOS_REQUEST_LOG": str(request_log)},
                           stdout=output, stderr=subprocess.STDOUT, check=True)
    finally:
        for timer in timers:
            timer.cancel()  # those that have not happened yet, when the run was stopped early
            timer.join()
        if frozen:
            thaw_frozen_nodes()
    with open(request_log, encoding="utf-8") as log:
        requests = [Request(float(row["finished_at"]), float(row["seconds"]), row["ok"] == "1", int(row["status"]))
                    for row in csv.DictReader(log)]
    return Result(scenario, repeat, started_at, requests, sorted(events, key=lambda event: event.at))


# ---- Report ----

def median_of(runs: list[Result], value) -> float:
    values = [v for v in (value(run) for run in runs) if v == v]  # without NaN: a run with no answers
    return statistics.median(values) if values else float("nan")


def write_report(results: list[Result], llm: str, users_per_copy: int, out: Path) -> None:
    runs_of = {}  # every scenario's runs, in the order they ran
    for result in results:
        runs_of.setdefault((result.scenario.family, result.scenario.name), []).append(result)
    repeats = max(len(runs) for runs in runs_of.values())
    lines = [
        f"# QoS experiment, {datetime.now():%Y-%m-%d %H:%M}",
        "",
        f"LLM: {llm}. Each question makes 2 LLM calls; each copy answers at most 8 questions at once, "
        f"and about {users_per_copy} users fill one copy. The first {WARMUP_SECONDS} s of a run without "
        "faults are not measured." + (f" Each scenario ran {repeats} times; the numbers are medians." if repeats > 1 else ""),
        "",
        "| Family | Scenario | Copies | Users | Answered | Failed | Turned away | Answers/s | Median | 95th percentile |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for runs in runs_of.values():
        s = runs[0].scenario
        lines.append(
            f"| {s.family} | {s.name} | {s.copies} | {s.users} | {median_of(runs, lambda r: len(r.answered)):.0f} | "
            f"{median_of(runs, lambda r: len(r.failed)):.0f} | {median_of(runs, lambda r: len(r.turned_away)):.0f} | "
            f"{median_of(runs, lambda r: r.answers_per_second):.1f} | {median_of(runs, lambda r: r.percentile(0.5)):.1f} s | "
            f"{median_of(runs, lambda r: r.percentile(0.95)):.1f} s |")
    faulty = [runs[0] for runs in runs_of.values() if runs[0].scenario.faults]
    if faulty:
        lines += ["", "## When something breaks", "",
                  "| Scenario | Failed requests | Time without answers |", "|---|---|---|"]
        lines += [f"| {r.scenario.name} | {len(r.failed)} | {r.seconds_without_answers:.1f} s |" for r in faulty]
    charts = [("load", "Answers and response times as the load grows", draw_load_chart),
              ("scaling", "Answers per second with more copies", draw_scaling_chart)]
    lines.append("")
    for family, title, draw in charts:
        family_runs = [runs for (f, _), runs in runs_of.items() if f == family]
        if family_runs:
            draw(family_runs, out / f"{family}.png")
            lines += [f"![{title}]({family}.png)", ""]
    if faulty:
        draw_fault_chart(faulty, out / "faults.png")
        lines += ["![When something breaks](faults.png)", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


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


def draw_load_chart(scenario_runs: list[list[Result]], path: Path) -> None:
    """One line per copy count, across the user counts: answers/s, the 95th percentile, failures."""
    copy_counts = sorted({runs[0].scenario.copies for runs in scenario_runs})
    measures = [("Answers per second", lambda r: r.answers_per_second),
                ("95th percentile response time (s)", lambda r: r.percentile(0.95)),
                ("Failed requests (%)", lambda r: 100 * r.failed_share)]
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=150, facecolor=SURFACE)
    for ax, (title, value) in zip(axes, measures):
        style(ax, title)
        ends = []
        for copies in copy_counts:
            points = sorted((runs[0].scenario.users, median_of(runs, value))
                            for runs in scenario_runs if runs[0].scenario.copies == copies)
            users, values = zip(*points)
            color = COPY_COLORS.get(copies, OTHER_COPIES_COLOR)
            ax.plot(users, values, color=color, linewidth=2, marker="o", markersize=6, markeredgecolor=SURFACE,
                    markeredgewidth=1.5, solid_joinstyle="round", solid_capstyle="round")
            ends.append((users[-1], values[-1], f"{copies} {copies_word(copies)}"))
        ax.set_ylim(bottom=0)
        if title.startswith("Failed"):
            ax.set_ylim(top=max(5, ax.get_ylim()[1]))  # no failures should not look like a range of them
        ax.margins(x=0.14)
        if ax is axes[0]:  # the legend names the lines everywhere; the first chart names them at their ends too
            label_line_ends(ax, ends)
        ax.set_xlabel("users", color=INK_SECONDARY, fontsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    figure.legend(handles=[Line2D([], [], color=COPY_COLORS.get(c, OTHER_COPIES_COLOR), linewidth=2, marker="o",
                                  label=f"{c} {copies_word(c)}") for c in copy_counts],
                  loc="upper center", ncol=len(copy_counts), frameon=False, fontsize=9, labelcolor=INK_SECONDARY)
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    figure.savefig(path, facecolor=SURFACE)
    plt.close(figure)


def label_line_ends(ax, ends: list[tuple[float, float, str]]) -> None:
    """Names each line at its last point, moving a label up when it would cover the one below."""
    bottom, top = ax.get_ylim()
    placed = []
    for x, y, text in sorted(ends, key=lambda end: end[1]):
        if placed and y - placed[-1] < (top - bottom) * 0.07:
            y = placed[-1] + (top - bottom) * 0.07
        placed.append(y)
        ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9,
                    color=INK_SECONDARY)


def draw_scaling_chart(scenario_runs: list[list[Result]], path: Path) -> None:
    """A column per copy count, with a dashed line where it would be if every copy added as much
    as the first one."""
    scenario_runs = sorted(scenario_runs, key=lambda runs: runs[0].scenario.copies)
    copy_counts = [runs[0].scenario.copies for runs in scenario_runs]
    rates = [median_of(runs, lambda r: r.answers_per_second) for runs in scenario_runs]
    per_copy = rates[0] / copy_counts[0]
    linear = [per_copy * copies for copies in copy_counts]
    figure, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150, facecolor=SURFACE)
    style(ax, "Answers per second, with the same load per copy")
    top = max(max(rates), max(linear)) * 1.2 or 1
    ax.set_xlim(-0.6, len(copy_counts) - 0.4)
    ax.set_ylim(0, top)
    figure.canvas.draw()  # the pixel scale is needed to size the columns
    for i, rate in enumerate(rates):
        column(ax, i, 0.5, rate, COPY_COLORS[1])
        ax.text(i, rate + top * 0.02, f"{rate:.1f}", ha="center", va="bottom", fontsize=9, color=INK_SECONDARY)
    ax.plot(range(len(linear)), linear, color=INK_MUTED, linewidth=1.5, linestyle="--")
    ax.legend(handles=[Patch(color=COPY_COLORS[1], label="measured"),
                       Line2D([], [], color=INK_MUTED, linewidth=1.5, linestyle="--",
                              label="if each copy added as much as the first")],
              loc="upper left", frameon=False, fontsize=9, labelcolor=INK_SECONDARY)
    ax.set_xticks(range(len(copy_counts)), [f"{c} {copies_word(c)}\n{runs[0].scenario.users} users"
                                            for c, runs in zip(copy_counts, scenario_runs)])
    figure.tight_layout()
    figure.savefig(path, facecolor=SURFACE)
    plt.close(figure)


def draw_fault_chart(results: list[Result], path: Path) -> None:
    """Per run, the running total of answered requests: a flat stretch is a time without answers."""
    figure, axes = plt.subplots(len(results), 1, figsize=(10, 3.2 * len(results)), dpi=150, facecolor=SURFACE,
                                squeeze=False)
    for ax, result in zip(axes[:, 0], results):
        answered = sorted(r.finished_at - result.started_at for r in result.answered)
        failed = sorted(r.finished_at - result.started_at for r in result.failed)
        duration = result.scenario.duration
        color = COPY_COLORS.get(result.scenario.copies, OTHER_COPIES_COLOR)
        style(ax, f"{result.scenario.name}: {len(failed)} failed, {result.seconds_without_answers:.1f} s without answers")
        ax.axvspan(*result.gap, color=GRIDLINE, linewidth=0)
        ax.step([0, *answered, duration], [0, *range(1, len(answered) + 1), len(answered)], where="post",
                color=color, linewidth=2, solid_joinstyle="round", solid_capstyle="round")
        if failed:
            on_line = [sum(1 for t in answered if t <= f) for f in failed]
            ax.scatter(failed, on_line, marker="X", s=64, color=FAILED_COLOR, edgecolors=SURFACE, linewidths=1.5,
                       zorder=3)
        for event in result.events:
            ax.axvline(event.at, color=INK_SECONDARY, linewidth=1)
            ax.annotate(event.label, (event.at, 1), xycoords=("data", "axes fraction"), xytext=(4, -4),
                        textcoords="offset points", ha="left", va="top", fontsize=9, color=INK_SECONDARY)
        ax.set_ylabel("answered so far", color=INK_SECONDARY, fontsize=9)
        ax.set_ylim(bottom=0)
        ax.set_xlim(0, duration)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(handles=[Line2D([], [], color=color, linewidth=2, label="answered requests"),
                           Line2D([], [], color=FAILED_COLOR, marker="X", linestyle="none", markersize=8,
                                  label="failed request"),
                           Patch(color=GRIDLINE, label="no answers")],
                  loc="lower right", frameon=False, fontsize=9, labelcolor=INK_SECONDARY)
    axes[-1, 0].set_xlabel("seconds since the load started", color=INK_SECONDARY, fontsize=9)
    figure.tight_layout()
    figure.savefig(path, facecolor=SURFACE)
    plt.close(figure)


if __name__ == "__main__":
    main()
