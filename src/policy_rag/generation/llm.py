"""LLM client abstraction.

``ClaudeClient`` wraps the Anthropic Messages API. Everything else in the
platform depends only on the tiny ``LLMClient`` protocol, so tests can inject
a fake and CI can run fully offline.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Protocol

log = logging.getLogger(__name__)


class LLMClient(Protocol):
    name: str

    def complete(self, system: str, messages: list[dict], max_tokens: int = 800,
                 temperature: float = 0.0, model: str | None = None) -> str: ...


class ClaudeClient:
    def __init__(self, model: str = "claude-sonnet-5-5", api_key: str | None = None, max_retries: int = 3):
        import anthropic  # lazy import so offline mode needs no SDK

        self.model = model
        self.name = f"anthropic:{model}"
        self.client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self.max_retries = max_retries
        self._anthropic = anthropic

    def complete(self, system: str, messages: list[dict], max_tokens: int = 800,
                 temperature: float = 0.0, model: str | None = None) -> str:
        delay = 1.0
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self.client.messages.create(
                    model=model or self.model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    system=system,
                    messages=messages,
                )
                return "".join(block.text for block in resp.content if getattr(block, "type", "") == "text").strip()
            except (self._anthropic.RateLimitError, self._anthropic.APIConnectionError,
                    self._anthropic.InternalServerError) as exc:
                if attempt == self.max_retries:
                    raise
                log.warning("Claude call failed (%s), retry %d in %.1fs", exc, attempt, delay)
                time.sleep(delay)
                delay *= 2
        raise RuntimeError("unreachable")


def build_llm(provider: str = "auto", model: str = "claude-sonnet-5-5") -> LLMClient | None:
    """Return a Claude client, or ``None`` for offline/extractive mode."""
    provider = (provider or "auto").lower()
    if provider == "offline":
        return None
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    try:
        if provider == "anthropic" or (provider == "auto" and has_key):
            if not has_key:
                raise RuntimeError("ANTHROPIC_API_KEY is not set")
            return ClaudeClient(model=model)
    except ImportError:
        if provider == "anthropic":
            raise
        log.info("anthropic SDK not installed; running in offline mode")
    return None
