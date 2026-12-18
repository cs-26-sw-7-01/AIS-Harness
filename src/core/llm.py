"""All LLM calls go through `prompt_llm`.

Every supported provider has an OpenAI-compatible chat completions endpoint, so one small
function covers them all. Pick the provider with LLM_PROVIDER in .env.
"""

import json
import os
import re
import time
from dataclasses import dataclass

import httpx

from benchmark.report import record_llm_call


@dataclass
class Provider:
    api_url: str
    default_model: str
    needs_api_key: bool = True


PROVIDERS = {
    "groq": Provider("https://api.groq.com/openai/v1/chat/completions", "openai/gpt-oss-20b"),
    "gemini": Provider("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "gemini-3.5-flash-lite"),
    "xai": Provider("https://api.x.ai/v1/chat/completions", "grok-4.7"),
    "cerebras": Provider("https://api.cerebras.ai/v1/chat/completions", "gpt-oss-120b"),
    # Runs locally, so it needs no key. Pull the model first: `ollama pull gemma4:e4b`.
    "ollama": Provider("http://localhost:11434/v1/chat/completions", "gemma4:e4b", needs_api_key=False),
    "openrouter": Provider("https://openrouter.ai/api/v1/chat/completions", "openai/gpt-oss-20b"),
    # Anthropic's OpenAI-compatible endpoint, so Claude needs no code of its own here.
    "claude": Provider("https://api.anthropic.com/v1/chat/completions", "claude-sonnet-5-5"),
}
DEFAULT_PROVIDER = "groq"

# One client for the whole process, so connections are reused between calls.
http = httpx.Client()


def env(name: str) -> str:
    """An empty value in .env counts as not set."""
    return os.getenv(name, "").strip()


def llm_settings() -> tuple[str, str, str]:
    """The API URL, model and API key to use, from LLM_PROVIDER, LLM_MODEL and LLM_API_KEY.

    LLM_API_URL sends the calls to another address with the same API, for example an Ollama on
    another machine, or on the host when the backend runs in a container.
    """
    name = (env("LLM_PROVIDER") or DEFAULT_PROVIDER).lower()
    if name not in PROVIDERS:
        raise ValueError(f"Unknown LLM_PROVIDER '{name}', expected one of: {', '.join(PROVIDERS)}")
    provider = PROVIDERS[name]

    api_key = env("LLM_API_KEY")
    if provider.needs_api_key and not api_key:
        raise ValueError(f"LLM_API_KEY must be set when LLM_PROVIDER is {name}")
    return env("LLM_API_URL") or provider.api_url, env("LLM_MODEL") or provider.default_model, api_key


def prompt_llm(prompt: str, instruction: str | None = None, *, purpose: str = "", timeout: float = 120) -> str:
    """Sends the prompt (and an optional system instruction) and returns the model's reply.

    `purpose` names the call in the report, e.g. "generate_plan". Every call is recorded
    there with its duration and token counts, also when it fails.
    """
    started = time.perf_counter()
    try:
        reply, usage = send(prompt, instruction, timeout)
    except Exception:
        record_llm_call(purpose, elapsed_ms(started), ok=False)
        raise
    record_llm_call(purpose, elapsed_ms(started), True, usage.get("prompt_tokens"), usage.get("completion_tokens"))
    return reply


def send(prompt: str, instruction: str | None, timeout: float) -> tuple[str, dict]:
    """The HTTP call itself. Returns the reply and the provider's token usage ({} when it gives none)."""
    api_url, model, api_key = llm_settings()

    messages = [{"role": "user", "content": prompt}]
    if instruction:
        messages.insert(0, {"role": "system", "content": instruction})
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    response = http.post(api_url, json={"model": model, "messages": messages}, headers=headers, timeout=timeout)
    if not response.is_success:
        raise RuntimeError(f"LLM API error from {api_url}: {response.status_code} - {response.text}")
    body = response.json()
    if not body.get("choices"):
        raise RuntimeError("LLM API returned no choices")
    return body["choices"][0]["message"]["content"], body.get("usage") or {}


def elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000


def extract_json(reply: str) -> str:
    """The first complete JSON object in a reply.

    Models sometimes wrap the object in ```json fences, write a sentence before or after it,
    or repeat it, even when told to return JSON only. A trailing comma before } or ] is
    dropped. Other broken JSON is returned from its "{" on, so the caller's parser reports
    what is wrong with it.
    """
    start = reply.find("{")
    if start == -1:
        return reply.strip()
    for text in (reply[start:], re.sub(r",\s*([}\]])", r"\1", reply[start:])):
        try:
            _, end = json.JSONDecoder().raw_decode(text)
            return text[:end]
        except json.JSONDecodeError:
            pass
    return reply[start:].strip()
