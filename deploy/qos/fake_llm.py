"""A fake LLM for the QoS experiment (`--llm fake`): answers every OpenAI-style chat request after
a random delay, as many at a time as it gets.

It stands in for the scalable LLM service without rate limits that the project will eventually
use. A single Ollama on one computer is itself a shared bottleneck, so with it more backend copies
cannot answer more questions per second. The experiment makes it slow (FAKE_LLM_MEDIAN_SECONDS) or
unreliable (FAKE_LLM_ERROR_RATE) to see how the backend copes with an LLM service in trouble.
"""

import asyncio
import os
import random

from fastapi import FastAPI, HTTPException

# About 1.4 s per call: in the benchmark a generated answer took 6.5 s for four LLM calls.
MEDIAN_SECONDS = float(os.getenv("FAKE_LLM_MEDIAN_SECONDS", "1.4"))
# The share of calls that fail with 503 after their delay, as from an overloaded LLM service.
ERROR_RATE = float(os.getenv("FAKE_LLM_ERROR_RATE", "0"))

app = FastAPI()


@app.post("/v1/chat/completions")
async def chat_completions(request: dict) -> dict:
    # Log-normal: most answers take about the median and a few much longer, as with a real model.
    await asyncio.sleep(MEDIAN_SECONDS * random.lognormvariate(0, 0.3))
    if random.random() < ERROR_RATE:
        raise HTTPException(status_code=503, detail="The fake LLM failed on purpose (FAKE_LLM_ERROR_RATE).")
    return {
        "choices": [{"message": {"role": "assistant", "content": "A simulated answer."}}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0},
    }


@app.get("/health")
async def health() -> dict:
    return {"ok": True}
