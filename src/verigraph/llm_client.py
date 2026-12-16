"""Async Chat Completions client implementing official google-research/ple model rules."""

from __future__ import annotations

import asyncio
import os
import httpx

from .memory import CONTEXT_FULL_RE, shorten_oldest_tool_results

MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
RETRY_WAITS = (5, 15, 30, 60, 120)


def resolve_reasoning_effort(model_name: str, override: str | None = None) -> str:
    if override:
        return override
    low = model_name.lower()
    return "max" if any(tok in low for tok in MAX_EFFORT_MODELS) else "high"


def mark_claude_cache(messages: list[dict], model_name: str) -> list[dict]:
    """Marks system prompt and newest message with cache_control for Claude models per docs/models.md."""
    if "claude" not in model_name.lower() or not messages:
        return messages
    out = list(messages)
    cache_tag = {"type": "ephemeral"}
    for idx in {0, len(out) - 1}:
        m = out[idx]
        content = m.get("content")
        if isinstance(content, str) and content:
            out[idx] = {**m, "content": [{"type": "text", "text": content, "cache_control": cache_tag}]}
        else:
            out[idx] = {**m, "cache_control": cache_tag}
    return out


def build_chat_payload(
    model_name: str,
    messages: list[dict],
    tools: list[dict],
    tool_choice: str,
    max_completion_tokens: int,
    reasoning_effort: str,
) -> dict:
    """Builds a compliant request payload avoiding forbidden Claude/Argon fields."""
    payload: dict = {
        "model": model_name,
        "messages": mark_claude_cache(messages, model_name),
        "tools": tools,
        "tool_choice": tool_choice,
        "max_completion_tokens": max_completion_tokens,
    }
    # Pass reasoning_effort cleanly (Argon accepts low/medium/high; Claude accepts max/high).
    # Deliberately omit temperature, top_p, thinkingBudget, and provider web search tools.
    payload["reasoning_effort"] = reasoning_effort
    return payload


class PLEChatClient:
    """Lightweight OpenAI-compatible Async HTTP client reading MODEL_*/OPENAI_* env vars."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model_name: str | None = None,
        timeout_sec: float = 1800.0,
    ):
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or os.environ.get("MODEL_BASE_URL") or "").rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("MODEL_API_KEY") or ""
        self.model_name = model_name or os.environ.get("MODEL_NAME") or "claude-opus-5-5"
        self.effort = resolve_reasoning_effort(self.model_name, os.environ.get("REASONING_EFFORT"))
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(timeout_sec, connect=30.0))

    async def aclose(self) -> None:
        await self.client.aclose()

    async def chat_with_recovery(
        self,
        session: object,
        messages: list[dict],
        tools: list[dict],
        tool_choice: str,
        max_completion_tokens: int,
        until_sec: float,
    ) -> dict:
        waits = iter(RETRY_WAITS)
        endpoint = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

        while True:
            payload = build_chat_payload(
                self.model_name,
                messages,
                tools,
                tool_choice,
                max_completion_tokens,
                self.effort,
            )
            try:
                resp = await self.client.post(endpoint, headers=headers, json=payload)
                if resp.status_code == 200:
                    data = resp.json()
                    if data.get("choices"):
                        return data
                    raise httpx.HTTPStatusError("Missing choices in chat response", request=resp.request, response=resp)

                err_txt = resp.text[:400]
                if resp.status_code == 400 and CONTEXT_FULL_RE.search(err_txt):
                    if shorten_oldest_tool_results(messages) > 0:
                        continue
                if resp.status_code in (408, 409, 429) or resp.status_code >= 500:
                    wait = next(waits, None)
                    if wait is None:
                        resp.raise_for_status()
                    left = session.time_left() if hasattr(session, "time_left") else None
                    if left is not None and left > until_sec:
                        wait = min(wait, max(1.0, left - until_sec))
                    if hasattr(session, "log"):
                        await session.log(f"model HTTP {resp.status_code}: retrying in {wait:.0f}s")
                    await asyncio.sleep(wait)
                    continue
                resp.raise_for_status()
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                wait = next(waits, None)
                if wait is None:
                    raise
                if hasattr(session, "log"):
                    await session.log(f"model transport error ({str(exc)[:160]}): retrying in {wait:.0f}s")
                await asyncio.sleep(wait)
