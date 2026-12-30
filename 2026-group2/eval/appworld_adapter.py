"""Minimal AppWorld adapter executing Python code via world.execute()."""

from __future__ import annotations

import json
from typing import Any

from harness.context import compact_messages, truncate_text
from harness.llm_client import OpenAIStreamClient
from harness.tools import TOOL_SCHEMAS, TodoManager, _schema
from harness.tracer import TraceLogger, real_monotonic

APPWORLD_SYSTEM = (
    "You are an autonomous coding agent operating in the AppWorld Python REPL environment.\n"
    "Rules:\n"
    "1. Call todo_write first to plan your steps.\n"
    "2. `apis` is pre-injected into the REPL; NEVER run `import apis`. Use print(...) to inspect outputs concisely.\n"
    "3. Before calling any app API, inspect its exact signature/parameters via apis.api_docs:\n"
    "   - print(apis.api_docs.show_app_descriptions())\n"
    "   - print(apis.api_docs.show_api_descriptions(app_name='...'))\n"
    "   - print(apis.api_docs.show_api_doc(app_name='...', api_name='...'))\n"
    "4. Fetch credentials/profile via apis.supervisor APIs when needed and paginate carefully.\n"
    "5. Keep print() outputs compact (select only needed fields; avoid dumping huge raw objects).\n"
    "6. Final submission via apis.supervisor.complete_task():\n"
    "   - Check apis.api_docs.show_api_doc(app_name='supervisor', api_name='complete_task') if unsure of its signature.\n"
    "   - If the instruction only requests actions and does not ask a question, call apis.supervisor.complete_task() with no answer argument.\n"
    "   - If the instruction explicitly asks for an answer, pass only the concise raw answer value to answer= (no formatting symbols, units, or extra prose)."
)
APPWORLD_SCHEMAS = [
    TOOL_SCHEMAS[0],
    _schema("execute_python", "Execute Python code inside the stateful AppWorld environment.", {
        "code": {"type": "string"},
    }, ["code"]),
]


class AppWorldRunner:
    """Runs one AppWorld task through OpenAIStreamClient + TraceLogger."""

    def __init__(
        self,
        client: OpenAIStreamClient,
        tracer: TraceLogger,
        max_steps: int = 35,
        max_tool_chars: int = 4500,
        context_max_tokens: int = 20000,
        max_tokens: int = 4096,
    ) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        self.max_tokens = max_tokens
        self.client, self.tracer, self.max_steps = client, tracer, max_steps
        self.max_tool_chars, self.context_max_tokens = max_tool_chars, context_max_tokens

    def _finish_run(
        self, status: str, reason: str, step: int, p_toks: int, c_toks: int, t0: float,
        answer: str, ttfts: list[float], tpots: list[float], llm_wall_s: float,
    ) -> dict[str, Any]:
        dur_ms = int((real_monotonic() - t0) * 1000)
        self.tracer.log_finish(
            status=status, reason=reason, steps=step, prompt_tokens=p_toks,
            completion_tokens=c_toks, duration_ms=dur_ms,
        )
        return {
            "status": status, "reason": reason, "steps": step, "answer": answer,
            "prompt_tokens": p_toks, "completion_tokens": c_toks, "duration_ms": dur_ms,
            "ttft_ms_list": ttfts, "tpot_ms_list": tpots, "llm_wall_s": round(llm_wall_s, 4),
        }

    def run(self, world: Any) -> dict[str, Any]:
        sup = getattr(world.task, "supervisor", {})
        sup_data = dict(sup) if isinstance(sup, dict) else sup
        dt = getattr(world.task, "datetime", None)
        task_prompt = (
            f"Instruction: {world.task.instruction}\n"
            f"Current Datetime: {dt}\n"
            f"Supervisor: {json.dumps(sup_data, ensure_ascii=False, default=str)}"
        )
        todo = TodoManager()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": APPWORLD_SYSTEM},
            {"role": "user", "content": task_prompt},
        ]
        t0, p_toks, c_toks, step, remind_cnt = real_monotonic(), 0, 0, 0, 0
        ttfts: list[float] = []
        tpots: list[float] = []
        llm_wall_s = 0.0
        while step < self.max_steps:
            step += 1
            messages = compact_messages(messages, max_tokens=self.context_max_tokens)
            resp = self.client.chat(messages, tools=APPWORLD_SCHEMAS, max_tokens=self.max_tokens)
            p_toks += int(resp.usage.get("prompt_tokens") or 0)
            c_toks += int(resp.usage.get("completion_tokens") or 0)
            llm_wall_s += resp.e2e_ms / 1000.0
            if resp.ttft_ms is not None:
                ttfts.append(resp.ttft_ms)
            if resp.tpot_ms is not None:
                tpots.append(resp.tpot_ms)
            self.tracer.log_llm(
                step=step, request_id=resp.request_id, start=resp.start_iso, end=resp.end_iso,
                messages=messages, tools=APPWORLD_SCHEMAS, output=resp.message, usage=resp.usage,
                ttft_ms=resp.ttft_ms, tpot_ms=resp.tpot_ms, e2e_ms=resp.e2e_ms,
            )
            messages.append(resp.message)
            if not resp.tool_calls:
                is_done = callable(getattr(world, "task_completed", None)) and world.task_completed()
                if not is_done and remind_cnt < 2:
                    remind_cnt += 1
                    messages.append({
                        "role": "user",
                        "content": "You have not called apis.supervisor.complete_task(...) yet. Continue using execute_python and call complete_task when finished.",
                    })
                    continue
                return self._finish_run("completed", "model_finished", step, p_toks, c_toks, t0, resp.content, ttfts, tpots, llm_wall_s)
            for tc in resp.tool_calls:
                fn = tc.get("function") or {}
                name, raw_args = fn.get("name", ""), fn.get("arguments", "{}")
                t_call = real_monotonic()
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
                    if name == "todo_write":
                        out, rc = todo.update(args.get("items", [])), 0
                    elif name == "execute_python":
                        raw_out = str(world.execute(args.get("code", "")))
                        out = truncate_text(raw_out, max_chars=self.max_tool_chars)
                        rc = 1 if out.lstrip().startswith("Execution failed.") else 0
                    else:
                        out, rc = f"Unknown tool: {name}", 1
                except Exception as exc:
                    args, out, rc = {"raw": raw_args}, f"Error ({type(exc).__name__}): {exc}", 1
                self.tracer.log_tool(
                    step=step, tool=name, args=args, result=out, exit_code=rc,
                    duration_ms=int((real_monotonic() - t_call) * 1000), files_changed=[],
                )
                messages.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": out})
                if callable(getattr(world, "task_completed", None)) and world.task_completed():
                    return self._finish_run("completed", "task_completed", step, p_toks, c_toks, t0, out, ttfts, tpots, llm_wall_s)
        return self._finish_run("failed", "max_steps_exceeded", step, p_toks, c_toks, t0, "", ttfts, tpots, llm_wall_s)
