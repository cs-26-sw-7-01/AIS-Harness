"""Runs the app in a local Kubernetes cluster made by kind (Kubernetes in Docker):

    uv run deploy/cluster.py up                      build the images, create the cluster, deploy
    uv run deploy/cluster.py up --ollama gemma3:1b   the same, with this computer's Ollama as the LLM
    uv run deploy/cluster.py ui                      open Headlamp, a web UI for the cluster
    uv run deploy/cluster.py status                  the copies, and the node each one runs on
    uv run deploy/cluster.py down                    delete the cluster

The frontend is then on http://localhost:30030 and the backend on http://localhost:30080. The
backend's settings come from .env, stored in the cluster as the Secret "backend-env". Running `up`
again rebuilds the images and restarts the copies with them. Needs Docker, kind and kubectl.
"""

import argparse
import json
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
CLUSTER = "sw7"
CONTEXT = f"kind-{CLUSTER}"  # every kubectl command names it, so no other cluster is ever touched
BACKEND_IMAGE = "sw7-backend:dev"
FRONTEND_IMAGE = "sw7-frontend:dev"
# A pod reaches this computer, and so its Ollama, at host.docker.internal.
HOST_OLLAMA_URL = "http://host.docker.internal:11434/v1/chat/completions"
UI_PORT = 4466


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    up_command = commands.add_parser("up", help="build the images, create the cluster if needed, deploy the app")
    up_command.add_argument("--ollama", metavar="MODEL", help="use this model on this computer's Ollama as the LLM")
    commands.add_parser("ui", help="open Headlamp, a web UI for the cluster, until Ctrl+C")
    commands.add_parser("status", help="the copies, and the node each one runs on")
    commands.add_parser("down", help="delete the cluster")
    args = parser.parse_args()

    check_docker()
    if args.command == "up":
        up(args.ollama)
    elif args.command == "ui":
        ui()
    elif args.command == "status":
        kubectl("get", "pods", "--all-namespaces", "-l", "app", "-o", "wide")
    else:
        run("kind", "delete", "cluster", "--name", CLUSTER)


def up(ollama_model: str | None) -> None:
    if not (ROOT / ".env").exists():
        sys.exit("There is no .env yet: copy .env.example to .env and fill it in (see the README).")
    if ollama_model:
        check_ollama_model(ollama_model)
    build_images()
    existed = cluster_exists()
    if not existed:
        run("kind", "create", "cluster", "--config", str(ROOT / "deploy" / "kind.yaml"))
    run("kind", "load", "docker-image", BACKEND_IMAGE, FRONTEND_IMAGE, "--name", CLUSTER)
    store_env_as_secret(ollama_model)
    kubectl("apply", "-f", str(ROOT / "deploy" / "k8s" / "app.yaml"))
    kubectl("apply", "-f", str(ROOT / "deploy" / "k8s" / "headlamp.yaml"))
    if existed:
        # A rebuilt image keeps its tag, so the copies already running are restarted to run it.
        kubectl("rollout", "restart", "deployment/backend", "deployment/frontend")
    for deployment in ("backend", "frontend"):
        kubectl("rollout", "status", f"deployment/{deployment}", "--timeout=300s")
    kubectl("get", "pods", "-o", "wide")
    print("\nFrontend: http://localhost:30030\nBackend:  http://localhost:30080/docs")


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


def store_env_as_secret(ollama_model: str | None) -> None:
    """Stores .env, read the way the app reads it, as the Secret backend-env. The values are passed
    on stdin, so they never appear on a command line."""
    values = {key: value for key, value in dotenv_values(ROOT / ".env").items() if value}
    if ollama_model:
        values.update(LLM_PROVIDER="ollama", LLM_MODEL=ollama_model, LLM_API_URL=HOST_OLLAMA_URL)
    secret = {"apiVersion": "v1", "kind": "Secret", "metadata": {"name": "backend-env"}, "stringData": values}
    kubectl("apply", "-f", "-", input=json.dumps(secret))


def check_ollama_model(model: str) -> None:
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=5) as response:
            models = {entry["name"] for entry in json.load(response)["models"]}
    except OSError:
        sys.exit("Ollama is not running on this computer. Start it, then try again.")
    if model not in models and f"{model}:latest" not in models:
        sys.exit(f"Ollama does not have {model} yet: run `ollama pull {model}` first.")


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
