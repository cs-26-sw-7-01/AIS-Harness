"""The HTTP server: POST /query with {"prompt": ...}, answered with {"vessels": ..., "answer": ...}.

Run it with:  uvicorn server:app
"""

from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.caching.cache import ensure_collection
from src.core.config import load_config
from src.pipeline import run_query

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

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


class QueryResponse(BaseModel):
    request_id: str
    vessels: list[dict]
    answer: str


@app.post("/query")
def query(request: QueryRequest) -> QueryResponse:
    logger.info("Question: %s", request.prompt)
    report = run_query(request.prompt, config.pipeline)
    if report.error:
        logger.error("Query failed: %s", report.error)
        raise HTTPException(status_code=500, detail=report.error)
    logger.info("Question: %s | Answer: %s", request.prompt, report.answer)
    return QueryResponse(request_id=request_id, vessels=report.rows, answer=report.answer)


if __name__ == "__main__":
    # `python server.py` listens on the address from config.toml.
    import uvicorn

    host, port = config.server.address.rsplit(":", 1)
    uvicorn.run(app, host=host, port=int(port))
