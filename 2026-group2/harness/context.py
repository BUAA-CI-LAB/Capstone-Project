"""Prefix-cache-friendly context truncation and history compaction."""

from __future__ import annotations

import copy
import json
from typing import Any, Callable


def truncate_text(text: str, max_chars: int = 8000) -> str:
    """Keep head and tail of oversized tool output while preserving error cues."""
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    removed = len(text) - max_chars
    return f"{text[:half]}\n... [truncated {removed} chars] ...\n{text[-half:]}"


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """Estimate token count (~2.9 chars/token for mixed code + JSON + Chinese)."""
    return int(len(json.dumps(messages, ensure_ascii=False, default=str)) / 2.9)


def _find_safe_split(messages: list[dict[str, Any]], start_idx: int, min_keep_tail: int) -> int:
    """Find a split index >= start_idx that never cuts between assistant tool_calls and tool results."""
    target = max(start_idx, len(messages) - min_keep_tail)
    while target < len(messages) and messages[target].get("role") == "tool":
        target += 1
    return target


def compact_messages(
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 24000,
    keep_recent_tools: int = 6,
    summarizer: Callable[[list[dict[str, Any]]], str] | None = None,
) -> list[dict[str, Any]]:
    """Compact context only when exceeding max_tokens to protect vLLM prefix cache."""
    if estimate_tokens(messages) <= max_tokens:
        return messages

    msgs = copy.deepcopy(messages)
    tool_indices = [i for i, m in enumerate(msgs) if m.get("role") == "tool"]
    for idx in tool_indices[:-keep_recent_tools] if len(tool_indices) > keep_recent_tools else []:
        content = str(msgs[idx].get("content", ""))
        if len(content) > 200:
            msgs[idx]["content"] = f"[Compressed earlier tool output ({len(content)} chars)]"

    if estimate_tokens(msgs) <= max_tokens or summarizer is None:
        return msgs

    head_end = 2 if len(msgs) >= 2 and msgs[0].get("role") == "system" else 1
    split = _find_safe_split(msgs, head_end, min_keep_tail=6)
    if split <= head_end:
        return msgs

    summary_text = summarizer(msgs[head_end:split])
    summary_msg = {"role": "user", "content": f"[Context Summary]\n{summary_text}"}
    return msgs[:head_end] + [summary_msg] + msgs[split:]
