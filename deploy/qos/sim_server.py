"""The backend in the QoS experiment: the real server (server.py) with a simulated pipeline.

Each question makes SIM_LLM_CALLS calls to the LLM through src/core/llm.py, as a generated answer
does (one to plan, more to validate), and gets the last reply as its answer. The embedding service,
Qdrant, Jev and the database are left out, so a load test costs nothing and loads no shared
service. In the benchmark the LLM took 89% of a question's time, so the timing stays realistic.
Everything else is the real thing: the FastAPI app, its logging and request ids, the container and
Kubernetes.
"""

import os
from contextlib import asynccontextmanager

import anyio.to_thread

import server
from benchmark.report import QueryReport
from src.core.llm import prompt_llm

LLM_CALLS = int(os.getenv("SIM_LLM_CALLS", "2"))
# How many questions one copy answers at once. FastAPI's default is 40; with a smaller number one
# copy fills up within a short test, which shows what more copies change.
THREADS = int(os.getenv("SIM_THREADS", "8"))


def simulated_run_query(question: str, config) -> QueryReport:
    answer = ""
    for step in range(LLM_CALLS):
        answer = prompt_llm(f"Answer in one short sentence: {question}", purpose=f"simulated_step_{step}")
    return QueryReport(question=question, rows=[], answer=answer.strip())


server_lifespan = server.app.router.lifespan_context


@asynccontextmanager
async def lifespan(app):
    anyio.to_thread.current_default_thread_limiter().total_tokens = THREADS
    async with server_lifespan(app):
        yield


server.run_query = simulated_run_query
server.ensure_collection = lambda name: None  # there is no Qdrant in the experiment
server.app.router.lifespan_context = lifespan
app = server.app
