"""What one run of the pipeline reports back, and the trace of where its time went.

The server returns the rows, answer and answer origin. The benchmark also records which path
the question took, what the cache did, and every LLM call and database query.

While `pipeline.run_query` runs, its report is the "current report". `llm.prompt_llm` and
`db.query_db` add one entry per call with `record_llm_call` and `record_db_query`, so they
do not need the report passed down to them. Outside a run (tests, one-off tools) these
functions do nothing.
"""

import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Literal

AnswerOrigin = Literal["cached", "generated", "unanswerable"]


@dataclass
class QueryReport:
    question: str
    # Which way the question went: "cache_reuse", "cache_fallback", "generated",
    # "unanswerable" (no trustworthy answer for this question) or "failed".
    path: str = "failed"
    sql: str = ""
    rows: list[dict] = field(default_factory=list)
    answer: str = ""
    error: str | None = None
    # The stage that started last. After a failure, this is the stage that failed.
    last_stage: str = ""

    # What the query cache (Qdrant + Jev) did.
    # Stored questions Qdrant returned above `qdrant_threshold`, and the best similarity.
    qdrant_candidates: int = 0
    qdrant_top_similarity: float | None = None
    qdrant_hit: bool = False
    # Candidates left after dropping unusable and duplicate templates: what Jev saw.
    jev_candidates: int = 0
    # Jev's answer: selected, confidence, choice_probability, below_min_confidence,
    # input_tokens and output_tokens. None when Jev was not asked.
    jev: dict | None = None
    # Jev picked a template and it was used.
    jev_hit: bool = False
    template_stored: bool = False
    template_not_stored_reason: str | None = None
    validation_retries: int = 0
    validation_errors: list[str] = field(default_factory=list)

    # Where the time went. `stage_ms` is the total per stage name, `spans` lists the stages
    # in the order they ran: {stage, ms}.
    stage_ms: dict[str, float] = field(default_factory=dict)
    spans: list[dict] = field(default_factory=list)
    # One entry per LLM call: {purpose, stage, ms, ok, input_tokens, output_tokens}.
    llm_calls: list[dict] = field(default_factory=list)
    # One entry per database query: {purpose, stage, ms, ok, rows}.
    db_queries: list[dict] = field(default_factory=list)
    total_ms: float = 0.0

    @property
    def origin(self) -> AnswerOrigin | None:
        """The answer's pipeline origin, or None when the pipeline failed."""
        if self.path in {"cache_reuse", "cache_fallback"}:
            return "cached"
        if self.path in {"generated", "unanswerable"}:
            return self.path
        return None

    @contextmanager
    def stage(self, name: str):
        """Times one pipeline step: `with report.stage("jev"): ...`.

        LLM calls and database queries made inside it are tagged with `name`.
        """
        self.last_stage = name
        started = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
            self.stage_ms[name] = round(self.stage_ms.get(name, 0.0) + elapsed_ms, 1)
            self.spans.append({"stage": name, "ms": elapsed_ms})


# The report of the pipeline run this thread (or async task) is working on, if any.
# A ContextVar keeps concurrent server requests apart.
current_report: ContextVar[QueryReport | None] = ContextVar("current_report", default=None)


def record_llm_call(
    purpose: str, ms: float, ok: bool, input_tokens: int | None = None, output_tokens: int | None = None
) -> None:
    """Adds one LLM call to the current report. Token counts are None when the provider gives none."""
    report = current_report.get()
    if report is not None:
        report.llm_calls.append({
            "purpose": purpose, "stage": report.last_stage, "ms": round(ms, 1), "ok": ok,
            "input_tokens": input_tokens, "output_tokens": output_tokens,
        })


def record_db_query(purpose: str, ms: float, ok: bool, rows: int | None, wait_ms: float | None = None) -> None:
    """Adds one database query to the current report. `rows` is None when the query failed.
    `wait_ms` is the part of `ms` spent waiting for a free pooled connection, when one was got."""
    report = current_report.get()
    if report is not None:
        entry = {"purpose": purpose, "stage": report.last_stage, "ms": round(ms, 1), "ok": ok, "rows": rows}
        if wait_ms is not None:
            entry["wait_ms"] = round(wait_ms, 1)
        report.db_queries.append(entry)
