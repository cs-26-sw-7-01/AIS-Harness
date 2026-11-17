"""Loads config.toml: the settings that are not secret.

[pipeline] is the pipeline as the server runs it. Each [ablations.<name>] table is a variant
for the benchmark: [pipeline] with only the listed keys changed, plus `repeats`.
"""

import tomllib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import ConfigDict, Field
from pydantic.dataclasses import dataclass

CONFIG_PATH = Path(__file__).parent / "config.toml"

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
    validate: bool
    max_answer_data_chars: Annotated[int, Field(ge=0)]


@dataclass(config=STRICT)
class BenchmarkConfig:
    ablations: list[str]
    limit: Annotated[int, Field(ge=1)] | None = None


@dataclass(config=STRICT)
class Ablation:
    repeats: Annotated[int, Field(ge=1)]
    pipeline: PipelineConfig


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
        settings = {**raw["pipeline"], **overrides}
        repeats = settings.pop("repeats", 1)
        ablations[name] = Ablation(repeats=repeats, pipeline=PipelineConfig(**settings))

    config = Config(**{**raw, "ablations": ablations})

    for name in config.benchmark.ablations:
        if name not in config.ablations:
            raise ValueError(f"[benchmark] lists ablation '{name}', but there is no [ablations.{name}]")
    return config
