"""Dependency-free chunked keyword memory for long dialogue / API retrieval."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Any

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+")

MEMORY_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_memory",
        "description": "Search relevant chunks from multi-day chat history or long reference records.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}},
            "required": ["query"],
        },
    },
}


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for seg in _TOKEN_RE.findall(text.lower()):
        if seg[0].isascii():
            tokens.append(seg)
        else:
            tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1)) if len(seg) > 1 else tokens.append(seg)
    return tokens


class KeywordChunkMemory:
    """Indexes text or dialogue records into chunks and ranks by IDF-weighted overlap."""

    def __init__(self, source: str | list[Any], chunk_chars: int = 400) -> None:
        self.chunks: list[str] = []
        if isinstance(source, list):
            for idx, item in enumerate(source, start=1):
                line = item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)
                for off in range(0, max(1, len(line)), chunk_chars):
                    self.chunks.append(f"[{idx}] {line[off:off + chunk_chars]}")
        else:
            text = str(source)
            for off in range(0, max(1, len(text)), chunk_chars):
                self.chunks.append(text[off : off + chunk_chars])
        self._chunk_tf = [Counter(_tokenize(c)) for c in self.chunks]
        df: Counter[str] = Counter()
        for tf in self._chunk_tf:
            df.update(tf.keys())
        n_docs = max(1, len(self.chunks))
        self._idf = {tok: math.log((n_docs + 1) / (cnt + 1)) + 1.0 for tok, cnt in df.items()}

    def search(self, query: str, top_k: int = 5) -> str:
        if not self.chunks:
            return "(memory is empty)"
        q_tokens = _tokenize(query)
        if not q_tokens:
            return "\n---\n".join(self.chunks[:top_k])
        scored: list[tuple[float, int]] = []
        for idx, tf in enumerate(self._chunk_tf):
            score = sum(self._idf.get(tok, 1.0) * min(tf[tok], 3) for tok in q_tokens if tok in tf)
            if score > 0:
                scored.append((score, idx))
        if not scored:
            return "\n---\n".join(self.chunks[: min(2, len(self.chunks))])
        scored.sort(key=lambda x: (-x[0], x[1]))
        return "\n---\n".join(self.chunks[idx] for _, idx in scored[:top_k])
