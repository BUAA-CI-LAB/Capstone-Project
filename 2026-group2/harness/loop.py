"""Main planning-coding-verification-repair loop for the coding harness."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from harness.context import compact_messages, estimate_tokens, truncate_text
from harness.git_ops import auto_commit_product
from harness.llm_client import OpenAIStreamClient
from harness.sandbox import WorkspaceSandbox
from harness.tools import ToolRegistry
from harness.tracer import TraceLogger, real_monotonic, now_iso
from harness.vlm_critic import VLMVisualCritic

DEFAULT_SYSTEM_PROMPT = (
    "You are an autonomous coding agent running in a local sandbox.\n"
    "Workflow:\n"
    "1. Call todo_write first to break down the task into concise steps.\n"
    "2. Read specs or existing files with list_dir and read_file before editing.\n"
    "3. Write or edit files ONLY inside product/. Prefer edit_file (SEARCH/REPLACE) for incremental updates.\n"
    "4. Verify your code using run_shell or inspect_page, and fix any reported errors before finishing.\n"
    "5. Provide a concise summary once all checks pass."
)


@dataclass
class RunConfig:
    module: str = "default"
    max_steps: int = 25
    max_tokens: int = 200000
    max_wall_time_s: int = 600
    context_max_tokens: int = 22000
    max_output_tokens: int = 8192
    model_max_len: int = 32768
    verify_timeout_s: int = 120
    verify_cmd: str | None = None
    auto_commit: bool = True
    enable_vlm_review: bool = False
    observation_dir: Path | None = None


def output_budget(config: RunConfig, messages: list[dict[str, Any]], last_total: int) -> int:
    """Leave room for Qwen's tool template and code-heavy turns."""
    # Mixed JavaScript and JSON tool arguments can tokenize more densely than
    # the average prose used in estimate_tokens. Use measured usage too, since
    # the previous completion becomes part of this request.
    predicted = max(estimate_tokens(messages) * 6 // 5 + 1400, last_total + 600)
    remaining = config.model_max_len - predicted - 512
    return min(config.max_output_tokens, max(1024, remaining))


def next_observation(folder: Path | None, number: int) -> str | None:
    """Read one optional, numbered desktop QA note from outside the worktree."""
    if folder is None:
        return None
    path = folder / f"{number:04d}.txt"
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 8192:
            return None
        note = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return None
    if not note or len(note) > 2400:
        return None
    return f"[Desktop QA observation {number}]\n{note}"


class CodingAgentLoop:
    """Executes the plan-code-verify-fix loop with hard limits and two-layer tracing."""

    def __init__(
        self,
        *,
        client: OpenAIStreamClient,
        sandbox: WorkspaceSandbox,
        tracer: TraceLogger,
        config: RunConfig,
        tools: ToolRegistry | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        self.client = client
        self.sandbox = sandbox
        self.tracer = tracer
        self.config = config
        vlm_critic = VLMVisualCritic(client, tracer=tracer) if config.enable_vlm_review else None
        self.tools = tools or ToolRegistry(
            sandbox,
            shots_dir=tracer.run_dir / "shots",
            vlm_critic=vlm_critic,
            auto_vlm_review=config.enable_vlm_review,
        )
        self.system_prompt = system_prompt

    def _summarize(self, middle_msgs: list[dict[str, Any]]) -> str:
        snippet = truncate_text(json.dumps(middle_msgs, ensure_ascii=False, default=str), max_chars=6000)
        prompt = f"Summarize key files edited, tool outcomes, and remaining issues concisely:\n{snippet}"
        messages = [{"role": "user", "content": prompt}]
        started = now_iso()
        try:
            resp = self.client.chat(messages, tools=None, max_tokens=512)
            self.tracer.log_llm(step=self.tools.current_step, request_id=resp.request_id,
                start=resp.start_iso, end=resp.end_iso, messages=messages, tools=None,
                output=resp.message, usage=resp.usage, ttft_ms=resp.ttft_ms,
                tpot_ms=resp.tpot_ms, e2e_ms=resp.e2e_ms)
            return resp.content or "Earlier turns compressed."
        except Exception as exc:
            self.tracer.log_llm(step=self.tools.current_step, request_id="", start=started, end=now_iso(),
                messages=messages, tools=None, output=None, usage={}, ttft_ms=None, error=str(exc))
            return "Earlier turns compressed."

    def _usage(self) -> tuple[int, int]:
        # Includes context compression and image reviews on the same endpoint.
        return tuple(sum(int((r.get("usage") or {}).get(key) or 0) for r in self.tracer.requests)
                     for key in ("prompt_tokens", "completion_tokens"))

    def _finish(
        self, status: str, reason: str, step: int, prompt_toks: int, comp_toks: int, t0: float,
        answer: str = "", git_info: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        prompt_toks, comp_toks = self._usage()
        dur_ms = int((real_monotonic() - t0) * 1000)
        svc = self.tracer.log_finish(
            status=status, reason=reason, steps=step, prompt_tokens=prompt_toks,
            completion_tokens=comp_toks, duration_ms=dur_ms,
        )
        return {
            "run_id": self.tracer.run_id, "module": self.config.module, "status": status,
            "reason": reason, "steps": step, "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks, "duration_ms": dur_ms,
            "prefix_cache_hit_rate": svc.get("prefix_cache_hit_rate"),
            "git": git_info, "answer": answer, "trace_path": str(self.tracer.trace_path),
        }

    def run(self, task_prompt: str) -> dict[str, Any]:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": task_prompt},
        ]
        t0, prompt_toks, comp_toks, step = real_monotonic(), 0, 0, 0
        last_total = 0
        seen_calls: dict[str, int] = {}
        applied_changes: dict[bytes, int] = {}
        recent_writes: list[bytes] = []
        touched: set[str] = set()
        last_feedback = ""
        restarts = 0
        steps_without_write = 0
        has_written_any = False
        pending_check = ""
        failed_verification = ""
        observations = 0
        capture_timeouts = 0
        full_schemas = self.tools.schemas
        # Each SDK study has exactly one writable file. Once it exists, present
        # the local model with the patch tool for further changes. Re-sending an
        # entire module for a one-line fix caused identical multi-minute writes.
        patch_schemas = [s for s in full_schemas if s["function"]["name"] != "write_file"] if self.sandbox.allow_sdk else None

        while step < self.config.max_steps:
            if real_monotonic() - t0 >= self.config.max_wall_time_s:
                return self._finish("failed", "wall_time_exceeded", step, prompt_toks, comp_toks, t0)
            if sum(self._usage()) >= self.config.max_tokens:
                return self._finish("failed", "token_budget_exceeded", step, prompt_toks, comp_toks, t0)

            step += 1
            self.tools.current_step = step
            prev_len = len(messages)
            messages = compact_messages(
                messages, max_tokens=self.config.context_max_tokens, keep_recent_tools=10, summarizer=self._summarize,
            )
            if len(messages) < prev_len:
                last_total = 0
                if touched:
                    # The text summarizer only sees a small excerpt. The list
                    # of successful edits is exact, even after multiple summaries.
                    messages.append({"role": "user", "content": (
                        "[Workspace after compaction] Files changed so far: "
                        + ", ".join(sorted(touched)) + ". Check existing interfaces before editing."
                        + ("\nUnresolved feedback:\n" + pending_check if pending_check else "")
                    )})
            remaining = self.config.max_steps - step + 1
            if self.config.max_steps >= 25 and remaining in (9, 3):
                messages.append({"role": "user", "content": (
                    f"[Harness budget] {remaining} model turns left, including this one. "
                    "Finish critical repairs, review the latest output, and reserve a final "
                    "answer without tool calls to trigger the verifier."
                )})
            schemas = patch_schemas if has_written_any and patch_schemas else full_schemas
            # Repeated directory searches used 34 turns before a single edit
            # on a district pass. Offer one turn to implement or inspect, then
            # restore normal source access, including after a failed edit.
            if (self.config.enable_vlm_review and not self.sandbox.allow_sdk
                    and steps_without_write >= 10 and steps_without_write % 5 == 0):
                actions = [s for s in schemas if s["function"]["name"] in
                           {"edit_file", "write_file", "inspect_page"}]
                if actions:
                    schemas = actions
                    messages.append({"role": "user", "content": (
                        "[Harness] Use the evidence already collected for one small edit or browser check. "
                        "Source lookup tools return on the next turn."
                    )})
            # Keep a new desktop note as the last message in its first request,
            # including when a budget reminder or focused tool set is active.
            # audit_trace uses that position to identify each note exactly once.
            if step > 1:
                note = next_observation(self.config.observation_dir, observations + 1)
                if note is not None:
                    observations += 1
                    messages.append({"role": "user", "content": note})
            turn_max_tokens = output_budget(self.config, messages, last_total)
            started = now_iso()
            try:
                resp = self.client.chat(messages, tools=schemas, max_tokens=turn_max_tokens)
            except Exception as exc:
                self.tracer.log_llm(
                    step=step, request_id="", start=started, end=now_iso(), messages=messages,
                    tools=schemas, output=None, usage={}, ttft_ms=None, error=str(exc),
                )
                return self._finish("failed", f"llm_error: {exc}", step, prompt_toks, comp_toks, t0)

            last_prompt_toks = int(resp.usage.get("prompt_tokens") or 0)
            last_total = last_prompt_toks + int(resp.usage.get("completion_tokens") or 0)
            prompt_toks += last_prompt_toks
            comp_toks += int(resp.usage.get("completion_tokens") or 0)
            self.tracer.log_llm(
                step=step, request_id=resp.request_id, start=resp.start_iso, end=resp.end_iso,
                messages=messages, tools=schemas, output=resp.message, usage=resp.usage,
                ttft_ms=resp.ttft_ms, tpot_ms=resp.tpot_ms, e2e_ms=resp.e2e_ms,
            )
            assistant_pos = len(messages)
            messages.append(resp.message)

            if resp.tool_calls:
                step_wrote = False
                for tc in resp.tool_calls:
                    fn = tc.get("function") or {}
                    name, raw_args = fn.get("name", ""), fn.get("arguments", "{}")
                    out, rc, changed, dur_ms = self.tools.execute(name, raw_args)
                    if name in ("write_file", "edit_file") and rc == 0:
                        step_wrote = True
                        capture_timeouts = 0
                        has_written_any = True
                        pending_check = ""
                        failed_verification = ""
                    elif name == "inspect_page":
                        if rc and "Page.screenshot: Timeout" in out:
                            capture_timeouts += 1
                        else:
                            capture_timeouts = 0
                        pending_check = truncate_text(out, max_chars=720) if rc or not self.tools.reviewed else ""
                        last_feedback = truncate_text(out, max_chars=2200)
                    elif name in ("write_file", "edit_file") and rc:
                        pending_check = truncate_text(out, max_chars=720)
                        last_feedback = truncate_text(out, max_chars=2200)
                    try:
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    except Exception:
                        parsed_args = {"raw": raw_args}
                    self.tracer.log_tool(
                        step=step, tool=name, args=parsed_args, result=out,
                        exit_code=rc, duration_ms=dur_ms, files_changed=changed,
                    )
                    if name == "inspect_page" and capture_timeouts >= 2:
                        out += ("\n[Harness] Repeated slow software rendering. Inspect triangle counts and "
                                "instance counts, and reduce repeated geometry before another desktop capture. "
                                "Changing the camera to avoid the subject cannot resolve this performance issue.")
                    if failed_verification and name in ("inspect_page", "edit_file", "write_file"):
                        # New screenshots and failed edits leave the same product
                        # on disk. Preserve measurements across visual reviews.
                        last_feedback = failed_verification
                        pending_check = truncate_text(last_feedback, max_chars=1000)
                        out += ("\n[Harness] No successful edit since the verifier failed. "
                                "Check which source lines explain this measurement.\n" + pending_check)
                    if name in ("write_file", "edit_file") and not rc:
                        signature = hashlib.sha256(json.dumps(
                            [name, parsed_args], sort_keys=True, ensure_ascii=False
                        ).encode()).digest()
                        earlier = applied_changes.get(signature)
                        if earlier is not None:
                            out += (f"\n[Harness] This exact change already succeeded in step {earlier}. "
                                    "The current code may be oscillating between two failed solutions. "
                                    "Inspect the result, identify the invariant both versions violate, "
                                    "then try a different construction. Avoid reverting again.")
                        applied_changes[signature] = step
                        touched.update(changed)
                        recent_writes = [*recent_writes[-3:], signature]
                        if patch_schemas and name == "write_file":
                            out += ("\n[Harness] Your single component file now exists. Check the live geometry "
                                    "with inspect_page. For any repair, use edit_file to replace only the "
                                    "affected lines. Look for the smallest cause of a failed measurement.")
                    if name in ("read_file", "run_shell", "list_dir"):
                        sig = f"{name}:{json.dumps(parsed_args, sort_keys=True, ensure_ascii=False)}"
                        seen_calls[sig] = seen_calls.get(sig, 0) + 1
                        if seen_calls[sig] >= 2:
                            out = f"{out}\n\n[Harness Guard: You already ran this exact {name} call {seen_calls[sig]} times. Do NOT repeat it — move directly to write_file, edit_file, or inspect_page.]"
                    messages.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": out})
                    if (rc and isinstance(parsed_args, dict) and "raw" in parsed_args
                            and int(resp.usage.get("completion_tokens") or 0) >= turn_max_tokens - 1):
                        # Keep the full failed call in Trace. Avoid sending a malformed
                        # tool argument to the API next turn, preserving sibling results.
                        old = messages[assistant_pos]
                        messages[assistant_pos] = {**old, "tool_calls": [
                            {**call, "function": {**call["function"], "arguments": "{}"}}
                            if call.get("id") == tc.get("id") else call
                            for call in old["tool_calls"]]}
                        messages[-1]["content"] = (
                            f"{name} exceeded {turn_max_tokens} tokens. This write failed. "
                            "First create a short working version (<1800 tokens), then expand one "
                            "function at a time via edit_file. Avoid long comments and repetition.")
                if step_wrote and len(recent_writes) == 4 and recent_writes[:2] == recent_writes[2:]:
                    # An A/B/A/B edit sequence persists even with advisory tool feedback.
                    # Keep the real workspace and full Trace, remove the repeated examples
                    # from the next prompt so greedy decoding can follow a new approach.
                    restarts += 1
                    if restarts > 2:
                        return self._finish("failed", "repair_cycle_limit", step, prompt_toks, comp_toks, t0)
                    messages = [*messages[:2], {"role": "user", "content": (
                        "[Replanning after repeated edits] The previous attempts alternated the same two "
                        "file changes twice without solving the problem. Existing files are preserved. "
                        f"Changed files: {', '.join(sorted(touched))}. "
                        "Inspect the current result, read the relevant section and choose another approach. "
                        "Do not toggle the same changes again. Prefer built-in library geometry over custom "
                        "index calculations. Check each independent cause. Last available feedback:\n" + last_feedback
                    )}]
                    recent_writes.clear()
                    last_total = 0
                if capture_timeouts >= 4:
                    # All tool results have been recorded, so a new attempt can
                    # verify the closed checkpoint and resume from these bytes.
                    return self._finish("failed", "repair_cycle_limit", step, prompt_toks, comp_toks, t0)
                if step_wrote or any((tc.get("function") or {}).get("name") == "inspect_page" for tc in resp.tool_calls):
                    steps_without_write = 0
                else:
                    steps_without_write += 1
                    if steps_without_write >= 8 and pending_check and last_feedback and touched:
                        # After a failed inspection, the model sometimes spends
                        # all remaining turns re-reading unrelated tests. Keep
                        # the original task, workspace, diagnostics and Trace.
                        messages = [*messages[:2], {"role": "user", "content": (
                            "[Resume repair] Inspection or validation is still failing. Files changed: "
                            + ", ".join(sorted(touched))
                            + ". Read the relevant product source, fix the measured failure there with "
                            "edit_file, and inspect_page again. Re-reading test code has not helped. "
                            "Address geometry or runtime errors before visual suggestions.\n"
                            + last_feedback
                        )}]
                        steps_without_write = 0
                        last_total = 0
                        continue
                    if steps_without_write >= 4:
                        if not has_written_any:
                            action = "Implement the requested change now using write_file or edit_file."
                        elif pending_check:
                            action = ("Address the latest failure in product/ with edit_file, then inspect_page. "
                                      "Do not search for more files, tools or tests. Latest feedback:\n" + pending_check)
                        elif self.tools.reviewed:
                            action = "If the brief is met, reply briefly without a tool call to run acceptance."
                        else:
                            action = "Continue implementation or call inspect_page on the latest changes now."
                        messages.append({
                            "role": "user",
                            "content": (
                                f"[Harness Progress Gate] You have spent {steps_without_write} consecutive steps "
                                "without a successful write or browser inspection. " + action
                            ),
                        })
                continue

            if self.config.enable_vlm_review and not self.tools.reviewed:
                messages.append({"role": "user", "content":
                    "The latest files need a successful visual review. Fix flagged issues, "
                    "then call inspect_page with vlm_review=true before finishing."})
                continue
            if self.config.verify_cmd:
                v = self.sandbox.run_verifier(
                    self.config.verify_cmd, cwd=self.sandbox.root_dir, timeout=self.config.verify_timeout_s,
                )
                self.tracer.log_tool(
                    step=step, tool="verify_cmd", args={"command": self.config.verify_cmd},
                    result=v.output, exit_code=v.returncode, duration_ms=v.duration_ms, files_changed=[],
                )
                if v.returncode != 0:
                    pending_check = truncate_text(v.output, max_chars=1000)
                    last_feedback = truncate_text(v.output, max_chars=2200)
                    failed_verification = last_feedback
                    messages.append({
                        "role": "user",
                        "content": f"Verification failed (exit={v.returncode}):\n{v.output}\nFix the issues and verify again.",
                    })
                    continue

            git_info = (
                auto_commit_product(self.sandbox.root_dir, module=self.config.module, run_id=self.tracer.run_id)
                if self.config.auto_commit else None
            )
            if git_info and not git_info.get("committed") and git_info.get("reason") != "no_changes":
                return self._finish("failed", f"git_error: {git_info.get('reason')}", step, prompt_toks, comp_toks, t0)
            return self._finish("completed", "verified_and_done", step, prompt_toks, comp_toks, t0, resp.content, git_info)

        return self._finish("failed", "max_steps_exceeded", step, prompt_toks, comp_toks, t0)
