"""Small streaming client for vLLM's OpenAI-compatible HTTP endpoints."""

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import httpx

from .config import MODELS


class ModelError(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelInfo:
    name: str
    context_limit: int
    limit_estimated: bool = False


@dataclass
class Completion:
    content: str = ""
    reasoning: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    usage: dict | None = None
    finish_reason: str | None = None

    def message(self) -> dict:
        result: dict = {"role": "assistant", "content": self.content or None}
        if self.tool_calls:
            result["tool_calls"] = self.tool_calls
        if self.reasoning:
            result["reasoning_content"] = self.reasoning
        return result


class ModelClient:
    def __init__(
        self, base_url: str, transport: httpx.AsyncBaseTransport | None = None
    ):
        self.base_url = base_url.rstrip("/")
        self.http = httpx.AsyncClient(
            transport=transport,
            trust_env=False,
            timeout=httpx.Timeout(300, connect=10),
        )
        self._tokenize_available = True

    async def models(self) -> list[ModelInfo]:
        try:
            response = await self.http.get(f"{self.base_url}/models", timeout=10)
            response.raise_for_status()
            data = response.json()["data"]
            return [
                ModelInfo(
                    name=item["id"],
                    context_limit=int(item.get("max_model_len") or 262144),
                    limit_estimated=not bool(item.get("max_model_len")),
                )
                for item in data
                if item.get("id") in MODELS
            ]
        except (httpx.HTTPError, KeyError, ValueError, TypeError) as e:
            raise ModelError(
                f"无法读取模型列表：{self.base_url}/models。请检查 vLLM 服务。"
            ) from e

    async def select(self, name: str | None) -> ModelInfo:
        available = await self.models()
        if name is None and available:
            return available[0]
        for model in available:
            if model.name == name:
                return model
        provided = ", ".join(m.name for m in available) or "无支持的模型"
        raise ModelError(
            f"模型 {name or '自动选择'} 不可用；当前端口提供：{provided}。请先调整 vLLM 服务。"
        )

    async def count_tokens(
        self,
        model: str,
        messages: list[dict],
        tools: list[dict],
        *,
        chat_template_kwargs: dict | None = None,
    ) -> int | None:
        if not self._tokenize_available:
            return None
        origin = self.base_url.removesuffix("/v1")
        try:
            response = await self.http.post(
                f"{origin}/tokenize",
                json={
                    "model": model,
                    "messages": messages,
                    "tools": tools,
                    "add_generation_prompt": True,
                    "chat_template_kwargs": chat_template_kwargs or {},
                },
                timeout=10,
            )
            if response.status_code in (400, 404, 405, 422):
                self._tokenize_available = False
                return None
            response.raise_for_status()
            data = response.json()
            count = data.get("count")
            if count is None and isinstance(data.get("tokens"), list):
                count = len(data["tokens"])
            return int(count) if count is not None else None
        except (httpx.HTTPError, ValueError, TypeError):
            return None

    async def complete(
        self,
        model: str,
        messages: list[dict],
        tools: list[dict] | None,
        max_tokens: int,
        on_text: Callable[[str], Awaitable[None]] | None = None,
        *,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        on_activity: Callable[[str], Awaitable[None]] | None = None,
        temperature: float = 0,
        seed: int = 1234,
        json_output: bool | dict = False,
        on_request: Callable[[dict, int], None] | None = None,
    ) -> Completion:
        payload: dict = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": temperature,
            "top_p": 1,
            "seed": seed,
        }
        import os, uuid
        mode = os.environ.get("COBZA_PREFIX")
        if mode in ("isolated", "shared"):
            payload["cache_salt"] = uuid.uuid4().hex if mode == "isolated" else "cobza-pair22-share-98b30f51c9"
        if json_output:
            payload["response_format"] = (
                json_output
                if isinstance(json_output, dict)
                else {"type": "json_object"}
            )
        if tools:
            payload.update(tools=tools, tool_choice="auto")
        if enable_thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
        if reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort
        # Retry only before receiving a response body. An interrupted stream must
        # never be replayed as if it were a successful tool-generating response.
        for attempt in range(3):
            if on_request:
                on_request(payload, attempt + 1)
            received = False
            result = Completion()
            calls: dict[int, dict] = {}
            done = False
            try:
                async with self.http.stream(
                    "POST", f"{self.base_url}/chat/completions", json=payload
                ) as response:
                    if response.status_code >= 400:
                        await response.aread()
                        if response.status_code in (429, 502, 503, 504) and attempt < 2:
                            await asyncio.sleep(0.5 * 2**attempt)
                            continue
                        raise ModelError(
                            f"模型请求失败 HTTP {response.status_code}：{response.text[:1200]}"
                        )
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        received = True
                        body = line[5:].strip()
                        if body == "[DONE]":
                            done = True
                            break
                        chunk = json.loads(body)
                        if chunk.get("error"):
                            raise ModelError(str(chunk["error"]))
                        if chunk.get("usage"):
                            result.usage = chunk["usage"]
                        for choice in chunk.get("choices", []):
                            delta = choice.get("delta", {})
                            text = delta.get("content") or ""
                            result.content += text
                            reasoning = (
                                delta.get("reasoning_content")
                                or delta.get("reasoning")
                                or ""
                            )
                            result.reasoning += reasoning
                            if reasoning and on_activity:
                                await on_activity("thinking")
                            if text and on_activity:
                                await on_activity("responding")
                            if text and on_text:
                                await on_text(text)
                            if delta.get("tool_calls") and on_activity:
                                await on_activity("preparing_tool")
                            for item in delta.get("tool_calls") or []:
                                index = item.get("index", 0)
                                call = calls.setdefault(
                                    index,
                                    {
                                        "id": "",
                                        "type": "function",
                                        "function": {"name": "", "arguments": ""},
                                    },
                                )
                                if item.get("id"):
                                    call["id"] = item["id"]
                                function = item.get("function") or {}
                                call["function"]["name"] += function.get("name") or ""
                                call["function"]["arguments"] += (
                                    function.get("arguments") or ""
                                )
                            if choice.get("finish_reason"):
                                result.finish_reason = choice["finish_reason"]
                if not done and result.finish_reason is None:
                    raise ModelError(
                        "模型响应流意外结束；本次响应中的命令未执行，请重试。"
                    )
                result.tool_calls = [calls[i] for i in sorted(calls)]
                if any(
                    not c["id"] or not c["function"]["name"] for c in result.tool_calls
                ):
                    raise ModelError("模型返回不完整的工具调用；命令未执行。")
                return result
            except (httpx.ConnectError, httpx.ConnectTimeout) as e:
                if not received and attempt < 2:
                    await asyncio.sleep(0.5 * 2**attempt)
                    continue
                raise ModelError(f"无法连接模型服务：{self.base_url}") from e
            except (httpx.HTTPError, ValueError, TypeError, KeyError) as e:
                raise ModelError(f"模型响应无效或连接中断：{e}") from e
        raise ModelError("模型服务暂时不可用，请稍后重试。")

    async def close(self) -> None:
        await self.http.aclose()
