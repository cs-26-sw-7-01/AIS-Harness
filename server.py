"""The HTTP server: POST /query with {"prompt": ...}, answered with {"vessels": ..., "answer": ...}.

Run it with:  uvicorn server:app
"""

from contextlib import asynccontextmanager
from contextvars import ContextVar
import logging
from uuid import UUID, uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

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


@app.post("/query")
def query(
    request: QueryRequest,
    response: Response,
    collect_timings: bool = Header(default=False, alias="X-Collect-Timings"),
) -> QueryResponse:
    request_id = str(request.request_id or uuid4())
    token = request_id_context.set(request_id)
    try:
        logger.info("Question: %s", request.prompt)
        report = run_query(request.prompt, config.pipeline)
        timing_headers = {
            "Server-Timing": ", ".join(
                [f"total;dur={report.total_ms:.1f}"]
                + [f"{stage};dur={duration:.1f}" for stage, duration in report.stage_ms.items()]
            ),
            "X-Query-Path": report.path,
        }
        if report.error:
            logger.error("Query failed: %s", report.error)
            raise HTTPException(
                status_code=500,
                detail=report.error,
                headers=timing_headers if collect_timings else None,
            )
        if collect_timings:
            response.headers.update(timing_headers)
        logger.info("Question: %s | Answer: %s", request.prompt, report.answer)
        return QueryResponse(vessels=report.rows, answer=report.answer)
    finally:
        request_id_context.reset(token)


if __name__ == "__main__":
    # `python server.py` listens on the address from config.toml.
    import uvicorn

    host, port = config.server.address.rsplit(":", 1)
    uvicorn.run(app, host=host, port=int(port))
