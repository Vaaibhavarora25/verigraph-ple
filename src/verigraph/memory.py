"""Pareto cost-aware working memory, output clipping, and token ledger."""

from __future__ import annotations

from dataclasses import dataclass
import re

CONTEXT_FULL_RE = re.compile(
    r"context.?(length|window)|prompt is too long|maximum prompt length|exceed[^.]{0,40}(token|context)",
    re.I,
)


def clip_text(text: str, max_chars: int = 20_000) -> str:
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return f"{text[:half]}\n[... {len(text) - max_chars} characters cut ...]\n{text[-half:]}"


def shorten_oldest_tool_results(messages: list[dict], cut_keep: int = 1000) -> int:
    long_indices = [
        idx for idx, m in enumerate(messages) if m.get("role") == "tool" and len(str(m.get("content") or "")) > 2 * cut_keep
    ]
    if not long_indices:
        return 0
    to_cut = long_indices[: max(1, len(long_indices) // 2)]
    for idx in to_cut:
        content = str(messages[idx].get("content") or "")
        messages[idx]["content"] = content[:cut_keep] + "\n[... truncated to stay within context window ...]"
    return len(to_cut)


@dataclass
class CostLedger:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    calls: int = 0

    def add(self, input_tokens: int, output_tokens: int, cache_read_tokens: int = 0) -> None:
        self.input_tokens += max(0, int(input_tokens))
        self.output_tokens += max(0, int(output_tokens))
        self.cache_read_tokens += max(0, int(cache_read_tokens))
        self.calls += 1

    def format_summary(self) -> str:
        uncached = max(0, self.input_tokens - self.cache_read_tokens)
        return (
            f"calls={self.calls} input_tokens={self.input_tokens} "
            f"(uncached={uncached}, cached={self.cache_read_tokens}) output_tokens={self.output_tokens}"
        )
