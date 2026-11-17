"""All LLM calls go through `prompt_llm`.

Every supported provider has an OpenAI-compatible chat completions endpoint, so one small
function covers them all. Pick the provider with LLM_PROVIDER in .env.
"""

import os
from dataclasses import dataclass

import httpx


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
}
DEFAULT_PROVIDER = "groq"

# One client for the whole process, so connections are reused between calls.
http = httpx.Client(timeout=120)


def env(name: str) -> str:
    """An empty value in .env counts as not set."""
    return os.getenv(name, "").strip()


def llm_settings() -> tuple[str, str, str]:
    """The API URL, model and API key to use, from LLM_PROVIDER, LLM_MODEL and LLM_API_KEY."""
    name = (env("LLM_PROVIDER") or DEFAULT_PROVIDER).lower()
    if name not in PROVIDERS:
        raise ValueError(f"Unknown LLM_PROVIDER '{name}', expected one of: {', '.join(PROVIDERS)}")
    provider = PROVIDERS[name]

    api_key = env("LLM_API_KEY")
    if provider.needs_api_key and not api_key:
        raise ValueError(f"LLM_API_KEY must be set when LLM_PROVIDER is {name}")
    return provider.api_url, env("LLM_MODEL") or provider.default_model, api_key


def prompt_llm(prompt: str, instruction: str | None = None) -> str:
    """Sends the prompt (and an optional system instruction) and returns the model's reply."""
    api_url, model, api_key = llm_settings()

    messages = [{"role": "user", "content": prompt}]
    if instruction:
        messages.insert(0, {"role": "system", "content": instruction})
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    response = http.post(api_url, json={"model": model, "messages": messages}, headers=headers)
    if not response.is_success:
        raise RuntimeError(f"LLM API error from {api_url}: {response.status_code} - {response.text}")
    return response.json()["choices"][0]["message"]["content"]


def strip_code_fences(reply: str) -> str:
    """Some models wrap their JSON answer in ```json fences, even when told not to."""
    return reply.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
