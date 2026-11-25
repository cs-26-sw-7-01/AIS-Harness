"""The embedding service of the local setup, with the API of the team's server: POST /embed with
{"texts": [...]} answers {"embeddings": [[...], ...]}.

The vectors come from BAAI/bge-small-en-v1.5 on this computer's Ollama, the model of the team's
service: the same 384 numbers per text (VECTOR_SIZE in src/caching/cache.py), so questions are as
similar as there, and similarity_threshold in config.toml reuses the same templates.
"""

import os

import httpx
from fastapi import FastAPI

OLLAMA_URL = os.getenv("OLLAMA_EMBED_URL", "http://host.docker.internal:11434/api/embed")
MODEL = os.getenv("EMBED_MODEL", "hf.co/CompendiumLabs/bge-small-en-v1.5-gguf:F16")

app = FastAPI()
http = httpx.Client()


@app.post("/embed")
def embed(request: dict) -> dict:
    response = http.post(OLLAMA_URL, json={"model": MODEL, "input": request["texts"]}, timeout=30)
    response.raise_for_status()
    return {"embeddings": response.json()["embeddings"]}


@app.get("/health")
def health() -> dict:
    return {"ok": True}
