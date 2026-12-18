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
from fastapi.responses import JSONResponse

import server
from benchmark.report import QueryReport
from src.core.llm import prompt_llm

LLM_CALLS = int(os.getenv("SIM_LLM_CALLS", "2"))
# How many questions one copy answers at once. FastAPI's default is 40; with a smaller number one
# copy fills up within a short test, which shows what more copies change.
THREADS = int(os.getenv("SIM_THREADS", "8"))
# How many more questions may wait for one of those threads. Unset, there is no limit: waiting
# questions pile up, and under overload they wait until their users give up, while the copy still
# answers them for nobody. With a limit, a question beyond it is turned away at once with 503.
MAX_WAITING = int(os.environ["SIM_MAX_WAITING"]) if os.getenv("SIM_MAX_WAITING") else None


def simulated_run_query(question: str, config) -> QueryReport:
    report = QueryReport(question=question, path="generated")
    try:
        for step in range(LLM_CALLS):
            report.answer = prompt_llm(f"Answer in one short sentence: {question}", purpose=f"simulated_step_{step}").strip()
    except Exception as error:
        # As in the real run_query: a failure is reported, not raised, and the server answers 500.
        report.path, report.error = "failed", f"simulated_step: {error}"
    return report


open_questions = 0  # being answered or waiting for a thread; only changed on the event loop


async def turn_away_when_full(request, call_next):
    global open_questions
    if MAX_WAITING is None or request.url.path != "/query":
        return await call_next(request)
    if open_questions >= THREADS + MAX_WAITING:
        return JSONResponse({"detail": "Too many questions at once; try again shortly."}, status_code=503)
    open_questions += 1
    try:
        return await call_next(request)
    finally:
        open_questions -= 1


server_lifespan = server.app.router.lifespan_context


@asynccontextmanager
async def lifespan(app):
    anyio.to_thread.current_default_thread_limiter().total_tokens = THREADS
    async with server_lifespan(app):
        yield


server.run_query = simulated_run_query
server.ensure_collection = lambda name: None  # there is no Qdrant in the experiment
server.app.router.lifespan_context = lifespan
server.app.middleware("http")(turn_away_when_full)
app = server.app
