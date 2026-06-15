"""LLM calls via OpenRouter API."""

from __future__ import annotations

import requests

from config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, OPENROUTER_MODEL, REQUEST_TIMEOUT


class LLMError(Exception):
    pass


def call_llm(prompt: str, model: str | None = None, system: str | None = None) -> str:
    if not OPENROUTER_API_KEY:
        raise LLMError(
            "OpenRouter API key is missing. Add OPENROUTER_API_KEY to your .env file."
        )

    model = model or OPENROUTER_MODEL
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    response = requests.post(
        f"{OPENROUTER_BASE_URL}/chat/completions",
        headers={
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/professor-finder",
            "X-Title": "Professor Finder",
        },
        json={
            "model": model,
            "messages": messages,
            "temperature": 0.2,
        },
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    data = response.json()
    choices = data.get("choices") or []
    if not choices:
        raise LLMError("OpenRouter returned no response.")
    return choices[0]["message"]["content"]
