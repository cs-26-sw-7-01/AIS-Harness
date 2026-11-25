"""Starts the backend and the frontend together for development:

    uv run dev.py
    uv run dev.py --backend-port 8081 --frontend-port 3001

The backend restarts when a Python file changes, and the frontend reloads in the browser when
its code changes. The frontend's npm packages are installed first when they are missing or
older than package-lock.json, the way `uv run` keeps the Python packages up to date. Ctrl+C
stops both, and so does either one stopping on its own.
"""

import argparse
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "frontend"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend-port", type=int, default=8080)
    parser.add_argument("--frontend-port", type=int, default=3000)
    args = parser.parse_args()

    if not (ROOT / ".env").exists():
        sys.exit("There is no .env yet: copy .env.example to .env and fill it in (see the README).")
    npm = shutil.which("npm")
    if npm is None:
        sys.exit("The frontend needs Node.js 20.9 or newer, which comes with npm: https://nodejs.org")
    for name, port in [("backend", args.backend_port), ("frontend", args.frontend_port)]:
        if port_in_use(port):
            sys.exit(f"Port {port} for the {name} is already in use by another program. Stop that "
                     f"program, or choose another port: uv run dev.py --{name}-port {port + 1}")
    install_frontend_packages(npm)

    # The reloader skips frontend/ and .venv/, which hold many files that are not backend code.
    # The paths must be absolute: uvicorn silently ignores a relative directory here.
    backend = [
        sys.executable, "-m", "uvicorn", "server:app", "--port", str(args.backend_port),
        "--reload", "--reload-exclude", str(FRONTEND), "--reload-exclude", str(ROOT / ".venv"),
    ]
    frontend = [npm, "run", "dev", "--", "--port", str(args.frontend_port)]
    # The frontend sends its questions to this address (frontend/lib/sendQuery.ts).
    frontend_env = {**os.environ, "NEXT_PUBLIC_API_URL": f"http://localhost:{args.backend_port}"}

    signal.signal(signal.SIGINT, stop_on_signal)
    signal.signal(signal.SIGTERM, stop_on_signal)
    processes: dict[str, subprocess.Popen] = {}
    exit_code = 0
    try:
        processes["backend"] = start("backend", backend, ROOT)
        processes["frontend"] = start("frontend", frontend, FRONTEND, frontend_env)
        print(f"Starting the backend (port {args.backend_port}) and the frontend "
              f"(http://localhost:{args.frontend_port}). Ctrl+C stops both.", flush=True)
        while all(process.poll() is None for process in processes.values()):
            time.sleep(0.5)
        name, process = next((name, process) for name, process in processes.items() if process.poll() is not None)
        print(f"The {name} stopped with exit code {process.returncode}, so everything is stopped.", flush=True)
        exit_code = process.returncode or 1
    except KeyboardInterrupt:
        pass
    finally:
        ignore_stop_signals()
        for process in processes.values():
            stop(process)
    sys.exit(exit_code)


def stop_on_signal(signum, frame) -> None:
    """Ctrl+C reaches this script twice under `uv run`: from the terminal, and forwarded by uv.
    Only the first one starts the shutdown, so that the second cannot cut it short."""
    ignore_stop_signals()
    raise KeyboardInterrupt


def ignore_stop_signals() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)


def port_in_use(port: int) -> bool:
    """True when another program already accepts connections on the port."""
    with socket.socket() as connection:
        connection.settimeout(1)
        return connection.connect_ex(("127.0.0.1", port)) == 0


def install_frontend_packages(npm: str) -> None:
    """Runs `npm ci` when node_modules is missing or older than package-lock.json."""
    installed = FRONTEND / "node_modules" / ".package-lock.json"  # written by npm on every install
    lock = FRONTEND / "package-lock.json"
    if installed.exists() and installed.stat().st_mtime >= lock.stat().st_mtime:
        return
    print("Installing the frontend's npm packages ...", flush=True)
    subprocess.run([npm, "ci", "--no-audit", "--no-fund"], cwd=FRONTEND, check=True)


def start(name: str, command: list[str], cwd: Path, env: dict[str, str] | None = None) -> subprocess.Popen:
    """Starts a command in its own process group, printing each line of its output with [name] in front."""
    if os.name == "nt":
        group = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    else:
        group = {"start_new_session": True}
    process = subprocess.Popen(
        command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1, **group,
    )
    threading.Thread(target=print_output, args=(name, process), daemon=True).start()
    return process


def print_output(name: str, process: subprocess.Popen) -> None:
    for line in process.stdout:
        print(f"[{name}] {line}", end="", flush=True)


def stop(process: subprocess.Popen) -> None:
    """Stops the process and everything it started: npm runs Next.js, and uvicorn runs a worker."""
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True)
    else:
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        if os.name != "nt":
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


if __name__ == "__main__":
    main()
