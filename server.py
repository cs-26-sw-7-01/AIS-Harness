"""The HTTP server: POST /query with {"prompt": ...}, answered with vessels, answer and origin.

Run it with:  uvicorn server:app
"""

from contextlib import asynccontextmanager
from contextvars import ContextVar
import logging
import os
from uuid import UUID, uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from benchmark.report import AnswerOrigin, QueryReport
from src.caching.cache import ensure_collection
from src.core.config import load_config
from src.pipeline import run_query

request_id_context: ContextVar[str] = ContextVar("request_id", default="-")


class RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_context.get()
        return True

logging.basicConfig(
    level=logging.INFO,
    format="request_id=%(request_id)s %(asctime)s %(levelname)s %(name)s: %(message)s",
)
for handler in logging.getLogger().handlers:
    handler.addFilter(RequestIdFilter())

logger = logging.getLogger(__name__)

load_dotenv()
config = load_config()
# PIPELINE_ABLATION runs one of config.toml's [ablations.<name>] instead of [pipeline], so a load test
# (deploy/qos/scale_experiment.py) runs the same settings as the benchmark without editing the file.
if os.getenv("PIPELINE_ABLATION"):
    name = os.environ["PIPELINE_ABLATION"]
    if name not in config.ablations:
        raise ValueError(f"PIPELINE_ABLATION names '{name}', but config.toml has no [ablations.{name}]")
    config.pipeline = config.ablations[name].pipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once at startup: the pipeline needs a Qdrant collection to store templates in."""
    ensure_collection(config.pipeline.qdrant_collection)
    yield


app = FastAPI(title="Question to SQL", lifespan=lifespan)
# The frontend is served from another origin, so the browser needs CORS to be allowed.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class QueryRequest(BaseModel):
    prompt: str
    request_id: UUID | None = None


class QueryResponse(BaseModel):
    vessels: list[dict]
    answer: str
    origin: AnswerOrigin


@app.post("/query")
def query(request: QueryRequest, response: Response) -> QueryResponse:
    request_id = str(request.request_id or uuid4())
    token = request_id_context.set(request_id)
    try:
        logger.info("Question: %s", request.prompt)
        report = run_query(request.prompt, config.pipeline)
        headers = how_it_was_answered(report)
        if report.error:
            logger.error("Query failed: %s", report.error)
            raise HTTPException(status_code=500, detail=report.error, headers=headers)
        if report.origin is None:
            raise HTTPException(
                status_code=500, detail=f"Query completed with unknown pipeline path: {report.path}", headers=headers
            )
        response.headers.update(headers)
        logger.info("Question: %s | Answer origin: %s | Answer: %s", request.prompt, report.origin, report.answer)
        # What is sent to the frontend
        return QueryResponse(vessels=report.rows, answer=report.answer, origin=report.origin)
    finally:
        request_id_context.reset(token)


def how_it_was_answered(report: QueryReport) -> dict[str, str]:
    """Headers that tell a load test (deploy/qos/cache_experiment.py) how the answer was made: its
    path (cache_reuse, cache_fallback, generated or failed), the paid calls it took, and the time
    per stage. The browser's network panel shows Server-Timing too."""
    stages = {**report.stage_ms, "total": report.total_ms}
    return {
        "X-Answer-Path": report.path,
        "X-LLM-Calls": str(len(report.llm_calls)),
        "X-Jev-Calls": "1" if "jev" in report.stage_ms else "0",  # Jev is asked only when Qdrant finds candidates
        "X-LLM-Tokens": str(sum((call.get("input_tokens") or 0) + (call.get("output_tokens") or 0)
                                for call in report.llm_calls)),
        "X-Jev-Tokens": str(sum(report.jev.get(key) or 0 for key in ("input_tokens", "output_tokens"))
                            if report.jev else 0),
        "X-DB-Wait-Ms": f"{sum(query.get('wait_ms') or 0 for query in report.db_queries):.0f}",
        "Server-Timing": ", ".join(f"{stage};dur={ms:.0f}" for stage, ms in stages.items()),
    }


if __name__ == "__main__":
    # `python server.py` listens on the address from config.toml.
    import uvicorn

    host, port = config.server.address.rsplit(":", 1)
    uvicorn.run(app, host=host, port=int(port))
