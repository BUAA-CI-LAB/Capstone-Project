"""Minimal OdysseyBench adapter wrapping OfficeAgentEnv with TraceLogger."""

from __future__ import annotations

import contextlib, io, json
from typing import Any

from eval.memory_rag import MEMORY_TOOL_SCHEMA, KeywordChunkMemory
from harness.context import compact_messages, truncate_text
from harness.llm_client import OpenAIStreamClient
from harness.tools import TodoManager, _schema
from harness.tracer import TraceLogger, real_monotonic

_ALLOWED_TASK_KEYS = ("query_sentence", "username", "date", "weekday", "time")
ODYSSEY_SYSTEM = (
    "You are an office automation agent. Plan with todo_write, retrieve multi-day chat context via "
    "search_memory when needed, perform calculations with calc_python, and execute office actions via office_action."
)
ODYSSEY_SCHEMAS = [
    _schema("todo_write", "Update structured step checklist.", {
        "items": {"type": "array", "items": {"type": "object"}},
    }, ["items"]),
    MEMORY_TOOL_SCHEMA,
    _schema("office_action", "Execute one OfficeAgentEnv JSON action via env.step().", {
        "action": {"type": "object"},
    }, ["action"]),
    _schema("calc_python", "Run pure Python calculation (e.g., median/sums) and print result.", {
        "code": {"type": "string"},
    }, ["code"]),
]


def sanitize_odyssey_task(raw_task: dict[str, Any]) -> dict[str, Any]:
    """Strip task/ground_truth_memory/evaluation fields per assignment rule."""
    return {k: raw_task[k] for k in _ALLOWED_TASK_KEYS if k in raw_task}


class OdysseyBenchRunner:
    """Runs one OdysseyBench task through the unified OpenAIStreamClient + TraceLogger."""

    def __init__(self, client: OpenAIStreamClient, tracer: TraceLogger, max_steps: int = 25) -> None:
        self.client, self.tracer, self.max_steps = client, tracer, max_steps

    def run(self, raw_task: dict[str, Any], chat_history: list[Any] | str, env: Any) -> dict[str, Any]:
        safe_task = sanitize_odyssey_task(raw_task)
        memory, todo = KeywordChunkMemory(chat_history), TodoManager()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": ODYSSEY_SYSTEM},
            {"role": "user", "content": json.dumps(safe_task, ensure_ascii=False, indent=2)},
        ]
        t0, p_toks, c_toks, step = real_monotonic(), 0, 0, 0
        while step < self.max_steps:
            step += 1
            messages = compact_messages(messages, max_tokens=24000)
            resp = self.client.chat(messages, tools=ODYSSEY_SCHEMAS)
            p_toks += int(resp.usage.get("prompt_tokens") or 0)
            c_toks += int(resp.usage.get("completion_tokens") or 0)
            self.tracer.log_llm(
                step=step, request_id=resp.request_id, start=resp.start_iso, end=resp.end_iso,
                messages=messages, tools=ODYSSEY_SCHEMAS, output=resp.message, usage=resp.usage,
                ttft_ms=resp.ttft_ms, tpot_ms=resp.tpot_ms, e2e_ms=resp.e2e_ms,
            )
            messages.append(resp.message)
            if not resp.tool_calls:
                self.tracer.log_finish(status="completed", reason="model_finished", steps=step, prompt_tokens=p_toks,
                                       completion_tokens=c_toks, duration_ms=int((real_monotonic() - t0) * 1000))
                return {"status": "completed", "steps": step, "answer": resp.content}
            for tc in resp.tool_calls:
                fn = tc.get("function") or {}
                name, raw_args = fn.get("name", ""), fn.get("arguments", "{}")
                t_call = real_monotonic()
                out, rc, done = self._exec_tool(name, raw_args, todo, memory, env)
                self.tracer.log_tool(
                    step=step, tool=name, args=json.loads(raw_args) if isinstance(raw_args, str) else raw_args,
                    result=out, exit_code=rc, duration_ms=int((real_monotonic() - t_call) * 1000), files_changed=[],
                )
                messages.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": out})
                if done:
                    self.tracer.log_finish(status="completed", reason="env_done", steps=step, prompt_tokens=p_toks,
                                           completion_tokens=c_toks, duration_ms=int((real_monotonic() - t0) * 1000))
                    return {"status": "completed", "steps": step, "answer": out}
        self.tracer.log_finish(status="failed", reason="max_steps_exceeded", steps=step, prompt_tokens=p_toks,
                               completion_tokens=c_toks, duration_ms=int((real_monotonic() - t0) * 1000))
        return {"status": "failed", "steps": step, "reason": "max_steps_exceeded"}

    @staticmethod
    def _exec_tool(name: str, raw_args: str | dict, todo: TodoManager, mem: KeywordChunkMemory, env: Any) -> tuple[str, int, bool]:
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
            if name == "todo_write":
                return todo.update(args.get("items", [])), 0, False
            if name == "search_memory":
                return mem.search(args.get("query", ""), int(args.get("top_k", 5))), 0, False
            if name == "calc_python":
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    exec(args.get("code", ""), {"__builtins__": __builtins__}, {})
                return truncate_text(buf.getvalue() or "(no stdout)"), 0, False
            if name == "office_action":
                res = env.step(args.get("action", {}))
                done = isinstance(res, dict) and bool(res.get("done") or res.get("terminated"))
                return truncate_text(json.dumps(res, ensure_ascii=False, default=str)), 0, done
            return f"Unknown tool: {name}", 1, False
        except Exception as exc:
            return f"Error ({type(exc).__name__}): {exc}", 1, False
