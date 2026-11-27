"""Loads config.toml: the settings that are not secret.

[pipeline] is the pipeline as the server runs it. Each [ablations.<name>] table is a variant
for the benchmark: [pipeline] with only the listed keys changed, plus `repeats` and the
benchmark-only `origin` scoring switch.
"""

import re
import tomllib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import ConfigDict, Field
from pydantic.dataclasses import dataclass

CONFIG_PATH = Path(__file__).resolve().parents[2] / "config.toml"

# A misspelled key must fail loudly instead of being silently ignored.
STRICT = ConfigDict(extra="forbid")


@dataclass(config=STRICT)
class ServerConfig:
    address: str


@dataclass(config=STRICT)
class PipelineConfig:
    qdrant_collection: str
    similarity_threshold: Annotated[float, Field(ge=0, le=1)]
    # The Jev API accepts at most 254 candidates per request.
    candidate_limit: Annotated[int, Field(ge=1, le=254)]
    jev_template_detail: Literal["select_only", "full"]
    jev_timeout_secs: Annotated[int, Field(ge=1)]
    # A Jev selection below this confidence is not reused; new SQL is generated instead.
    jev_min_confidence: Annotated[float, Field(ge=0, le=1)]
    validate: bool
    sql_generation: Literal["plan", "direct"]
    cache: bool


@dataclass(config=STRICT)
class BenchmarkConfig:
    ablations: list[str]
    limit: Annotated[int, Field(ge=1)] | None = None
    # The ablation the others are compared with. The first one when not set.
    reference: str | None = None


@dataclass(config=STRICT)
class Ablation:
    repeats: Annotated[int, Field(ge=1)]
    pipeline: PipelineConfig
    # Whether actual answer origins must match expected_origin in the golden set.
    origin: bool = False


@dataclass(config=STRICT)
class Config:
    server: ServerConfig
    pipeline: PipelineConfig
    benchmark: BenchmarkConfig
    ablations: dict[str, Ablation]


def load_config(path: Path = CONFIG_PATH) -> Config:
    return parse_config(path.read_text())


def parse_config(text: str) -> Config:
    """Pydantic checks the types and ranges, so a bad config fails at startup, not mid-run."""
    raw = tomllib.loads(text)

    ablations = {}
    for name, overrides in raw.get("ablations", {}).items():
        ablations[name] = resolve_ablation(name, raw["pipeline"], overrides)

    config = Config(**{**raw, "ablations": ablations})
    check_benchmark(config.benchmark, ablations)
    return config


def resolve_ablation(name: str, pipeline: dict, overrides: dict) -> Ablation:
    """Resolve pipeline overrides, repeats and the optional origin-scoring switch."""
    # The name is used as a directory name in the benchmark results.
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError(f"ablation name '{name}' in config.toml may only contain letters, digits, '_' and '-'")

    settings = {**pipeline, **overrides}
    repeats = settings.pop("repeats", 1)
    origin = settings.pop("origin", False)
    if type(origin) is not bool:
        raise ValueError(f"[ablations.{name}] origin must be a boolean, got {origin!r}")
    # Checked by hand, because Pydantic would quietly turn 2.0 or true into a whole number.
    if type(repeats) is not int or repeats < 1:
        raise ValueError(f"[ablations.{name}] repeats must be a whole number of at least 1, got {repeats}")
    return Ablation(repeats=repeats, pipeline=PipelineConfig(**settings), origin=origin)


def check_benchmark(benchmark: BenchmarkConfig, ablations: dict[str, Ablation]) -> None:
    """[benchmark] may only name ablations that exist, and each of them once."""
    for name in benchmark.ablations:
        if name not in ablations:
            raise ValueError(f"[benchmark] lists ablation '{name}', but there is no [ablations.{name}]")
    if len(set(benchmark.ablations)) != len(benchmark.ablations):
        raise ValueError("[benchmark] lists an ablation more than once")

    if benchmark.reference is None and benchmark.ablations:
        benchmark.reference = benchmark.ablations[0]
    elif benchmark.reference is not None and benchmark.reference not in benchmark.ablations:
        raise ValueError(f"[benchmark] reference '{benchmark.reference}' is not in its list of ablations")
