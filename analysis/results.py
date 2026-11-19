"""Reading a benchmark matrix: results/<time>/manifest.json and <ablation>/run-NN/run-NN.json.

benchmark.py writes these files; everything in analysis/ only reads them.
"""

import hashlib
import json
from pathlib import Path

# results/ and golden_sample.json are in the repository root, one level above analysis/.
REPO_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_DIR / "results"
GOLDEN_FILE = REPO_DIR / "golden_sample.json"


def find_matrix(name):
    """A matrix directory, given as a path or as a directory name under results/."""
    path = Path(name)
    if not path.is_dir():
        path = RESULTS_DIR / name
    if not path.is_dir():
        raise SystemExit(f"no matrix directory {name}, nor {path}")
    return path


def load_manifest(matrix_dir):
    """manifest.json: what was run. None if the matrix has none."""
    path = Path(matrix_dir) / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def run_files(matrix_dir):
    """<matrix>/<ablation>/run-NN/run-NN.json, as {ablation: [path, ...]} in run order."""
    runs = {}
    for ablation_dir in sorted(p for p in Path(matrix_dir).iterdir() if p.is_dir()):
        for run_dir in sorted(p for p in ablation_dir.iterdir() if p.is_dir()):
            path = run_dir / f"{run_dir.name}.json"
            if path.is_file():
                runs.setdefault(ablation_dir.name, []).append(path)
    return runs


def load_runs(matrix_dir):
    """The complete runs of every ablation, as ({ablation: [run file, ...]}, warnings).

    A run file is the JSON as written by the benchmark: {"run": ..., "summary": ..., "questions": [...]}.
    Incomplete runs are left out with a warning.
    """
    ablations, warnings = {}, []
    for name, paths in run_files(matrix_dir).items():
        for path in paths:
            data = json.loads(path.read_text(encoding="utf-8"))
            run = data["run"]
            if not run["complete"]:
                warnings.append(f"{name} run {run['run']} is incomplete and was left out")
                continue
            if run.get("qdrant_points_before") != 0:
                warnings.append(f"{name} run {run['run']} did not start from an empty Qdrant collection")
            ablations.setdefault(name, []).append(data)
    return ablations, warnings


def golden_set():
    return json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))


def golden_sha256():
    return hashlib.sha256(GOLDEN_FILE.read_bytes()).hexdigest()
