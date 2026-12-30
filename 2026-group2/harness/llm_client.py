"""OpenAI-compatible streaming client with TTFT/TPOT tracking for local vLLM."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from harness.tracer import build_opener, now_iso, real_monotonic


@dataclass
class LLMResponse:
    request_id: str
    message: dict[str, Any]
    content: str
    reasoning: str
    tool_calls: list[dict[str, Any]]
    usage: dict[str, int]
    ttft_ms: float | None
    tpot_ms: float | None
    e2e_ms: float
    start_iso: str
    end_iso: str


def _merge_tool_call_deltas(acc: dict[int, dict[str, Any]], deltas: list[dict[str, Any]]) -> None:
    for tc in deltas:
        idx = int(tc.get("index", 0))
        slot = acc.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
        if tc.get("id"):
            slot["id"] = tc["id"]
        fn = tc.get("function") or {}
        if fn.get("name"):
            slot["function"]["name"] += fn["name"]
        if fn.get("arguments"):
            slot["function"]["arguments"] += fn["arguments"]


_XML_TC_RE = re.compile(r"<tool_call>\s*<function=([^>\s]+)>\s*(.*?)\s*</function>\s*</tool_call>", re.DOTALL)
_XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.DOTALL)


def _parse_qwen_xml_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Fallback parser for Qwen3.8 XML <tool_call><function=...> outputs."""
    calls: list[dict[str, Any]] = []
    for idx, match in enumerate(_XML_TC_RE.finditer(text)):
        fn_name, body = match.group(1).strip(), match.group(2)
        args: dict[str, Any] = {}
        for pm in _XML_PARAM_RE.finditer(body):
            key, val = pm.group(1).strip(), pm.group(2)
            try:
                args[key] = json.loads(val)
            except Exception:
                args[key] = val
        calls.append({
            "id": f"call_xml_{idx + 1}",
            "type": "function",
            "function": {"name": fn_name, "arguments": json.dumps(args, ensure_ascii=False)},
        })
    cleaned = _XML_TC_RE.sub("", text).strip()
    return cleaned, calls


class OpenAIStreamClient:
    """Streams /chat/completions via stdlib urllib, bypassing proxy for localhost."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout: int = 180,
        enable_thinking: bool | None = False,
    ) -> None:
        self.base_url = (base_url or os.environ.get("HARNESS_BASE_URL", "http://127.0.0.1:8102/v1")).rstrip("/")
        self.model = model or os.environ.get("HARNESS_MODEL", "qwen3.8-27b")
        self.api_key = api_key or os.environ.get("HARNESS_API_KEY", "EMPTY")
        self.timeout = timeout
        self.enable_thinking = enable_thinking

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if self.enable_thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": self.enable_thinking}

        url = f"{self.base_url}/chat/completions"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        start_iso, t0 = now_iso(), real_monotonic()
        request_id, content_parts, reason_parts, tc_acc, usage = "", [], [], {}, {}
        token_times: list[float] = []

        try:
            resp_ctx = build_opener(url).open(req, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                pass
            raise RuntimeError(f"HTTP {exc.code} {exc.reason}: {body}") from exc

        with resp_ctx as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                request_id = chunk.get("id") or request_id
                if chunk.get("usage"):
                    usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                tcs = delta.get("tool_calls") or []
                if c or r or tcs:
                    token_times.append(real_monotonic())
                if c:
                    content_parts.append(c)
                if r:
                    reason_parts.append(r)
                if tcs:
                    _merge_tool_call_deltas(tc_acc, tcs)

        end_iso, end_t = now_iso(), real_monotonic()
        e2e_s = end_t - t0
        ttft_s = (token_times[0] - t0) if token_times else None
        comp_toks = int(usage.get("completion_tokens") or len(token_times))
        tpot_ms = round((e2e_s - ttft_s) / (comp_toks - 1) * 1000, 2) if (ttft_s is not None and comp_toks > 1) else None
        content, reasoning = "".join(content_parts), "".join(reason_parts)
        tool_calls = [tc_acc[i] for i in sorted(tc_acc)]
        if not tool_calls and "<tool_call>" in content:
            content, tool_calls = _parse_qwen_xml_tool_calls(content)
        msg: dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        return LLMResponse(
            request_id=request_id or "chatcmpl-unknown", message=msg, content=content, reasoning=reasoning,
            tool_calls=tool_calls, usage=usage,
            ttft_ms=round(ttft_s * 1000, 2) if ttft_s is not None else None,
            tpot_ms=tpot_ms, e2e_ms=round(e2e_s * 1000, 2), start_iso=start_iso, end_iso=end_iso,
        )
