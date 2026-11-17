"""What one run of the pipeline reports back.

The server only uses the rows and the answer. The benchmark also records which path the
question took and where the time went.
"""

import time
from contextlib import contextmanager
from dataclasses import dataclass, field


@dataclass
class QueryReport:
    question: str
    # Which way the question went: "cache_reuse", "cache_fallback", "generated" or "failed".
    path: str = "failed"
    sql: str = ""
    rows: list[dict] = field(default_factory=list)
    answer: str = ""
    error: str | None = None

    # What the query cache (Qdrant + Jev) did.
    top_similarity: float | None = None
    jev_candidates: int = 0
    template_stored: bool = False
    validation_retries: int = 0

    # Where the time went: milliseconds per named stage, and for the whole question.
    stage_ms: dict[str, float] = field(default_factory=dict)
    last_stage: str = ""
    total_ms: float = 0.0

    @contextmanager
    def stage(self, name: str):
        """Times one pipeline step: `with report.stage("jev"): ...`."""
        self.last_stage = name
        started = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000
            self.stage_ms[name] = round(self.stage_ms.get(name, 0.0) + elapsed_ms, 1)
