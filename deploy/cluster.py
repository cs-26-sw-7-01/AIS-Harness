"""Runs the app in a local Kubernetes cluster made by kind (Kubernetes in Docker):

    uv run deploy/cluster.py up                      build the images, create the cluster, deploy
    uv run deploy/cluster.py up --ollama gemma3:1b   the same, with this computer's Ollama as the LLM
    uv run deploy/cluster.py up --local              the same, with the database and Qdrant in the cluster
    uv run deploy/cluster.py up --local-cache        Qdrant and the embedder in the cluster, the database from .env
    uv run deploy/cluster.py ingest                  load the newest 3 days of AIS data into the cluster's database
    uv run deploy/cluster.py ingest --last 7         the same, with the newest 7 days (or --from DAY --to DAY)
    uv run deploy/cluster.py ui                      open Headlamp, a web UI for the cluster
    uv run deploy/cluster.py status                  the copies, and the node each one runs on
    uv run deploy/cluster.py down                    delete the cluster, and the data in it

The frontend is then on http://localhost:30030 and the backend on http://localhost:30080. The
backend's settings come from .env, stored in the cluster as the Secret "backend-env". With --local,
the database, Qdrant and the embedding service run in the cluster (deploy/k8s/local-db.yaml and
local.yaml) in place of those in .env, and `ingest` fills the database (deploy/local/ingest.py).
With --local-cache only Qdrant and the embedding service do, and the backend reads the group's
database from .env: the QoS experiments empty the template cache, so it must be the cluster's own. Running `up` again
rebuilds the images and restarts the copies with them. Needs Docker, kind and kubectl.
"""

import argparse
import base64
import json
import secrets
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from datetime import date
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
CLUSTER = "sw7"
CONTEXT = f"kind-{CLUSTER}"  # every kubectl command names it, so no other cluster is ever touched
BACKEND_IMAGE = "sw7-backend:dev"
FRONTEND_IMAGE = "sw7-frontend:dev"
# A pod reaches this computer, and so its Ollama, at host.docker.internal.
HOST_OLLAMA_URL = "http://host.docker.internal:11434/v1/chat/completions"
# What the local embedding service runs on Ollama (deploy/local/embedder.py).
EMBED_MODEL = "hf.co/CompendiumLabs/bge-small-en-v1.5-gguf:F16"
UI_PORT = 4466


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    up_command = commands.add_parser("up", help="build the images, create the cluster if needed, deploy the app")
    up_command.add_argument("--ollama", metavar="MODEL", help="use this model on this computer's Ollama as the LLM")
    where = up_command.add_mutually_exclusive_group()
    where.add_argument("--local", action="store_true",
                       help="run the database, Qdrant and the embedding service in the cluster too")
    where.add_argument("--local-cache", action="store_true",
                       help="run Qdrant and the embedding service in the cluster, with the database from .env")
    ingest_command = commands.add_parser("ingest", help="load AIS data into the cluster's database (after up --local)")
    which_days = ingest_command.add_mutually_exclusive_group()
    which_days.add_argument("days", nargs="*", type=date.fromisoformat, default=[], help="days such as 2026-09-14")
    which_days.add_argument("--from", dest="start", type=date.fromisoformat, metavar="DAY",
                            help="the first day of a range, given with --to")
    which_days.add_argument("--last", type=int, metavar="N", help="the newest N days with data (default: 3)")
    ingest_command.add_argument("--to", dest="end", type=date.fromisoformat, metavar="DAY",
                                help="the last day of the range")
    ingest_command.add_argument("--hours", type=int, help="the first N hours of each day (default: 1; 24 is all)")
    commands.add_parser("ui", help="open Headlamp, a web UI for the cluster, until Ctrl+C")
    commands.add_parser("status", help="the copies, and the node each one runs on")
    commands.add_parser("down", help="delete the cluster, and the data in it")
    args = parser.parse_args()
    if args.command == "ingest":
        check_days(ingest_command, args)

    check_tools()
    check_docker()
    if args.command == "up":
        up(args.ollama, args.local, args.local_cache)
    elif args.command == "ingest":
        ingest(args)
    elif args.command == "ui":
        ui()
    elif args.command == "status":
        kubectl("get", "pods", "--all-namespaces", "-l", "app", "-o", "wide")
    else:
        run("kind", "delete", "cluster", "--name", CLUSTER)


def up(ollama_model: str | None, local: bool, local_cache: bool = False) -> None:
    if not (ROOT / ".env").exists():
        sys.exit("There is no .env yet: copy .env.example to .env and fill it in (see the README).")
    if ollama_model:
        check_ollama_model(ollama_model)
    if local or local_cache:
        check_ollama_model(EMBED_MODEL)
    build_images()
    existed = cluster_exists()
    if not existed:
        run("kind", "create", "cluster", "--config", str(ROOT / "deploy" / "kind.yaml"))
    run("kind", "load", "docker-image", BACKEND_IMAGE, FRONTEND_IMAGE, "--name", CLUSTER)
    settings = {}
    if ollama_model:
        settings.update(LLM_PROVIDER="ollama", LLM_MODEL=ollama_model, LLM_API_URL=HOST_OLLAMA_URL)
    if local or local_cache:
        settings.update(start_local_services(restart=existed, database=local))
    store_env_as_secret(settings)
    kubectl("apply", "-f", str(ROOT / "deploy" / "k8s" / "app.yaml"))
    kubectl("apply", "-f", str(ROOT / "deploy" / "k8s" / "headlamp.yaml"))
    if existed:
        # A rebuilt image keeps its tag, so the copies already running are restarted to run it.
        kubectl("rollout", "restart", "deployment/backend", "deployment/frontend")
    for deployment in ("backend", "frontend"):
        kubectl("rollout", "status", f"deployment/{deployment}", "--timeout=300s")
    kubectl("get", "pods", "-o", "wide")
    print("\nFrontend: http://localhost:30030\nBackend:  http://localhost:30080/docs")
    if local and not local_database_has_data():
        print("\nThe database is still empty: `uv run deploy/cluster.py ingest` loads AIS data into it.")


def start_local_services(restart: bool, database: bool = True) -> dict[str, str]:
    """Starts Qdrant, the embedding service and, with `database`, the database in the cluster, and
    returns the settings that point the backend at them. Without `database` the backend keeps the
    database from .env."""
    passwords = local_passwords()
    workloads = ["statefulset/qdrant", "deployment/embedder"]
    if database:
        kubectl("apply", "-f", str(ROOT / "deploy" / "k8s" / "local-db.yaml"))
        workloads.insert(0, "statefulset/postgres")
    kubectl("apply", "-f", str(ROOT / "deploy" / "k8s" / "local.yaml"))
    if restart:
        kubectl("rollout", "restart", "deployment/embedder")  # it runs the backend image, which was rebuilt
    for workload in workloads:
        # The first time, the nodes download the database's and Qdrant's images.
        kubectl("rollout", "status", workload, "--timeout=600s")
    settings = {
        "QDRANT_URL": "http://qdrant:6333", "QDRANT_API_KEY": passwords["QDRANT_API_KEY"],
        "EMBED_URL": "http://embedder:8000/embed",
    }
    if database:
        settings.update(DB_HOST="postgres", DB_PORT="5432", DB_NAME="ais", DB_USER="app",
                        DB_PASSWORD=passwords["APP_PASSWORD"])
    return settings


def local_passwords() -> dict[str, str]:
    """The passwords of the local database and Qdrant, kept in the Secret local-secrets. They are
    made only once, because the database keeps the passwords it was created with."""
    stored = kubectl("get", "secret", "local-secrets", "--ignore-not-found", "-o", "json", capture=True)
    if stored.strip():
        return {key: base64.b64decode(value).decode() for key, value in json.loads(stored)["data"].items()}
    passwords = {key: secrets.token_urlsafe(24) for key in ("POSTGRES_PASSWORD", "APP_PASSWORD", "QDRANT_API_KEY")}
    store_secret("local-secrets", passwords)
    return passwords


def local_database_has_data() -> bool:
    found = kubectl("exec", "postgres-0", "--", "psql", "-U", "ais", "-d", "ais", "-tAc",
                    "SELECT to_regclass('public.vessels') IS NOT NULL", capture=True)
    return found.strip() == "t"


def check_days(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """What argparse cannot check itself, as deploy/local/ingest.py checks it, but before the Job starts."""
    if (args.start is None) != (args.end is None):
        parser.error("--from and --to go together")
    if args.start and args.end < args.start:
        parser.error("--to is before --from")
    if args.last is not None and args.last < 1:
        parser.error("--last needs 1 or more")


def ingest(args: argparse.Namespace) -> None:
    """Runs deploy/local/ingest.py in the cluster as the Job "ingest", with the same options, and
    shows its output."""
    if not cluster_exists() or not kubectl("get", "statefulset/postgres", "--ignore-not-found", capture=True):
        sys.exit("There is no local database yet: run `uv run deploy/cluster.py up --local` first.")
    command = ["python", "-m", "deploy.local.ingest", *map(str, args.days)]
    for option, value in (("--from", args.start), ("--to", args.end), ("--last", args.last), ("--hours", args.hours)):
        if value is not None:
            command += [option, str(value)]
    job = {
        "apiVersion": "batch/v1", "kind": "Job", "metadata": {"name": "ingest"},
        "spec": {"backoffLimit": 0, "template": {"spec": {"restartPolicy": "Never", "containers": [{
            "name": "ingest", "image": BACKEND_IMAGE, "imagePullPolicy": "Never", "command": command,
            # As the database's owner, since it creates the tables.
            "env": [{"name": "DB_HOST", "value": "postgres"}, {"name": "DB_PORT", "value": "5432"},
                    {"name": "DB_NAME", "value": "ais"}, {"name": "DB_USER", "value": "ais"},
                    {"name": "DB_PASSWORD",
                     "valueFrom": {"secretKeyRef": {"name": "local-secrets", "key": "POSTGRES_PASSWORD"}}}],
        }]}}},
    }
    # Foreground: the last run's pod is gone before the new one starts, so only the new one is followed.
    kubectl("delete", "job", "ingest", "--ignore-not-found", "--cascade=foreground", capture=True)
    kubectl("apply", "-f", "-", input=json.dumps(job), capture=True)
    wait_until_started("job-name=ingest")
    try:
        kubectl("logs", "--follow", "job/ingest")
    except KeyboardInterrupt:
        sys.exit(f"\nThe ingestion goes on in the cluster: `kubectl --context {CONTEXT} logs -f job/ingest` follows it.")
    succeeded = job_succeeded("ingest")
    # The backend reads the vessel and zone names once, so its copies restart to read the new ones.
    # Also after a failure, since the days before it were loaded.
    kubectl("rollout", "restart", "deployment/backend")
    kubectl("rollout", "status", "deployment/backend", "--timeout=300s")
    if not succeeded:
        sys.exit("The ingestion failed; its output is above.")


def wait_until_started(selector: str) -> None:
    """Waits until the pod has left Pending, so that its output can be followed."""
    deadline = time.time() + 120
    phases = ("", "Pending")
    while kubectl("get", "pods", "-l", selector, "-o", "jsonpath={.items[*].status.phase}", capture=True) in phases:
        if time.time() > deadline:
            sys.exit(f"The pod did not start: `kubectl --context {CONTEXT} describe pods -l {selector}` says why.")
        time.sleep(1)


def job_succeeded(name: str) -> bool:
    """Waits for the Job's result, which follows soon after its pod ends."""
    while True:
        status = json.loads(kubectl("get", "job", name, "-o", "json", capture=True)).get("status", {})
        if status.get("succeeded") or status.get("failed"):
            return bool(status.get("succeeded"))
        time.sleep(1)


def ui() -> None:
    """Opens Headlamp in the browser through a port-forward, and keeps it open until Ctrl+C."""
    if not cluster_exists():
        sys.exit("There is no cluster yet: run `uv run deploy/cluster.py up` first.")
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", UI_PORT)) == 0:
            sys.exit(f"Port {UI_PORT} is already in use; is the UI already open in another terminal?")
    kubectl("apply", "-f", str(ROOT / "deploy" / "k8s" / "headlamp.yaml"), capture=True)
    kubectl("-n", "kube-system", "rollout", "status", "deployment/headlamp", "--timeout=180s", capture=True)
    token = kubectl("-n", "kube-system", "create", "token", "headlamp-admin", "--duration=24h", capture=True).strip()
    forward = subprocess.Popen(
        ["kubectl", "--context", CONTEXT, "-n", "kube-system", "port-forward", "svc/headlamp", f"{UI_PORT}:80"],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
    )
    url = f"http://localhost:{UI_PORT}"
    deadline = time.time() + 20
    while not answers(url):
        if forward.poll() is not None or time.time() > deadline:
            forward.terminate()
            sys.exit(f"Could not open the UI: {forward.stderr.read().strip()}")
        time.sleep(0.5)
    # Headlamp has no users of its own: the token says who is signed in, and the cluster's role
    # bindings decide what that account may do (headlamp.yaml).
    copied = shutil.which("pbcopy") and subprocess.run(["pbcopy"], input=token, text=True).returncode == 0
    print(f"Headlamp: {url}\n\nSign in with this token (valid for 24 hours"
          f"{', and copied to the clipboard' if copied else ''}):\n\n{token}\n\nCtrl+C closes the UI.", flush=True)
    webbrowser.open(url)
    try:
        forward.wait()
    except KeyboardInterrupt:
        pass
    finally:
        forward.terminate()


def answers(url: str) -> bool:
    try:
        urllib.request.urlopen(url, timeout=2)
        return True
    except OSError:
        return False


def cluster_exists() -> bool:
    return CLUSTER in run("kind", "get", "clusters", capture=True).split()


def build_images() -> None:
    run("docker", "build", "-t", BACKEND_IMAGE, str(ROOT))
    # The browser reaches the backend through its NodePort; the address is built into the page.
    run("docker", "build", "-t", FRONTEND_IMAGE, "--build-arg", "NEXT_PUBLIC_API_URL=http://localhost:30080",
        str(ROOT / "frontend"))


def store_env_as_secret(settings: dict[str, str]) -> None:
    """Stores .env, read the way the app reads it, as the Secret backend-env, with `settings` in
    place of its own."""
    values = {key: value for key, value in dotenv_values(ROOT / ".env").items() if value}
    values.update(settings)
    store_secret("backend-env", values)


def store_secret(name: str, values: dict[str, str]) -> None:
    """Creates the Secret, or replaces all of it. An apply would keep keys that are no longer given,
    such as LLM_API_URL after `up --ollama`. The values are passed on stdin, so they never appear
    on a command line."""
    secret = {"apiVersion": "v1", "kind": "Secret", "metadata": {"name": name}, "stringData": values}
    exists = kubectl("get", "secret", name, "--ignore-not-found", "-o", "name", capture=True).strip()
    kubectl("replace" if exists else "create", "-f", "-", input=json.dumps(secret))


def check_ollama_model(model: str) -> None:
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=5) as response:
            models = {entry["name"] for entry in json.load(response)["models"]}
    except OSError:
        sys.exit("Ollama is not running on this computer. Start it, then try again.")
    if model not in models and f"{model}:latest" not in models:
        sys.exit(f"Ollama does not have {model} yet: run `ollama pull {model}` first.")


def check_tools() -> None:
    # First, as `up` would otherwise build the images before it finds one missing.
    missing = [tool for tool in ("kind", "kubectl") if shutil.which(tool) is None]
    if missing:
        sys.exit(f"{' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} not installed "
                 f"(on macOS: `brew install {' '.join(missing)}`).")


def check_docker() -> None:
    try:
        subprocess.run(["docker", "info"], capture_output=True, timeout=30, check=True)
    except FileNotFoundError:
        sys.exit("Docker is not installed.")
    except subprocess.TimeoutExpired:
        sys.exit("Docker does not answer (`docker info` hangs). Restart Docker Desktop and try again.")
    except subprocess.CalledProcessError:
        sys.exit("Docker is not running. Start Docker Desktop and try again.")


def kubectl(*args: str, input: str | None = None, capture: bool = False) -> str:
    return run("kubectl", "--context", CONTEXT, *args, input=input, capture=capture)


def run(*command: str, input: str | None = None, capture: bool = False) -> str:
    result = subprocess.run(command, input=input, text=True, capture_output=capture)
    if result.returncode != 0:
        sys.exit(f"Failed: {' '.join(command)}" + (f"\n{result.stderr.strip()}" if capture else ""))
    return result.stdout if capture else ""


if __name__ == "__main__":
    main()
