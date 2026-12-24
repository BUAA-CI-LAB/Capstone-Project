"""Command-line entrypoint for the minimal coding agent harness."""

from __future__ import annotations

import argparse
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from harness.llm_client import OpenAIStreamClient
from harness.loop import CodingAgentLoop, DEFAULT_SYSTEM_PROMPT, RunConfig
from harness.prompts_3d import BUILDER_3D_SYSTEM_PROMPT
from harness.sandbox import SDK_STUDIES, WorkspaceSandbox
from harness.tracer import TraceLogger


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Group2 minimal coding agent harness")
    p.add_argument("--workspace", default=".", help="Workspace root containing tasks/ and product/")
    p.add_argument("--module", default="default", help="Module name for Trace and Git commit")
    p.add_argument("--task", default="", help="Inline task description")
    p.add_argument("--task-file", help="Path to module task specification file")
    p.add_argument("--verify-cmd", help="Shell command run after completion to verify acceptance")
    p.add_argument("--run-id", help="Custom run ID (default: timestamp + short uuid)")
    p.add_argument("--traces-root", help="External trace directory for isolated worktrees")
    p.add_argument("--observation-dir", type=Path,
                   help="Optional per-run operator observations in 0001.txt, 0002.txt, etc.")
    p.add_argument("--base-url", help="OpenAI-compatible vLLM base URL (default: http://127.0.0.1:8102/v1)")
    p.add_argument("--model", help="Served model name (default: qwen3.8-27b)")
    p.add_argument("--max-steps", type=int, default=25)
    p.add_argument("--max-tokens", type=int, default=200000)
    p.add_argument("--max-output-tokens", type=int, default=8192, help="Max output tokens per LLM turn")
    p.add_argument("--max-time", type=int, default=600, help="Wall-clock timeout in seconds")
    p.add_argument("--verify-timeout", type=int, default=120, help="Acceptance command timeout in seconds")
    p.add_argument("--mode", choices=["general", "3d", "sdk"], default="general", help="Prompt profile: general or 3d architectural builder")
    p.add_argument("--vlm-review", action="store_true", help="Enable native multimodal VLM visual self-check on rendered screenshots")
    p.add_argument("--enable-thinking", action="store_true", help="Enable Qwen3 thinking mode")
    p.add_argument("--no-commit", action="store_true", help="Disable auto git commit on pass")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    ws = Path(args.workspace).resolve()
    parts: list[str] = []
    if args.task_file:
        tf = Path(args.task_file)
        if not tf.is_absolute():
            tf = (ws / tf).resolve()
        parts.append(f"Module spec ({tf.name}):\n{tf.read_text(encoding='utf-8')}")
    if args.task:
        parts.append(args.task)
    if not parts:
        raise SystemExit("Error: provide --task or --task-file")
    if args.verify_cmd:
        parts.append(f"Acceptance command (will be checked automatically): {args.verify_cmd}")

    run_id = args.run_id or f"{args.module}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    client = OpenAIStreamClient(
        base_url=args.base_url,
        model=args.model,
        enable_thinking=True if args.enable_thinking else False,
    )
    study = SDK_STUDIES.get(args.module.split("-")[0].removeprefix("m")) if args.mode == "sdk" else None
    sandbox = WorkspaceSandbox(ws, allow_sdk=args.mode == "sdk", sdk_part=study)
    tracer = TraceLogger(args.traces_root or ws / "traces", run_id=run_id, module=args.module, base_url=client.base_url)
    cfg = RunConfig(
        module=args.module, max_steps=args.max_steps, max_tokens=args.max_tokens,
        max_output_tokens=args.max_output_tokens, max_wall_time_s=args.max_time,
        verify_timeout_s=args.verify_timeout, verify_cmd=args.verify_cmd,
        auto_commit=not args.no_commit, enable_vlm_review=bool(args.vlm_review),
        observation_dir=args.observation_dir,
    )
    sys_prompt = BUILDER_3D_SYSTEM_PROMPT if args.mode == "3d" else DEFAULT_SYSTEM_PROMPT
    if args.mode == "sdk":
        target = f"product/vendor/arch/{study}.js" if study else "product/vendor/arch_sdk.js"
        if (ws / target).is_file():
            first = f"Start with todo_write and read_file {target}. Use small edit_file patches unless the task specifically requests a full replacement."
        else:
            first = ("Start with todo_write and list_dir of product/vendor. Use write_file once for the single "
                     "file, then small edit_file patches. Keep the first write below 5000 tokens.")
        sys_prompt += (
            "\nImplement only the specified architecture study. You already have the full spec. "
            f"{first} Use one tool call per turn. Keep the specified built-in geometry during repairs. "
            "Only after writing, inspect_page with no arguments loads two read-only gallery views and "
            "returns a visual review and numerical app_state.errors. Fix defects via edit_file, then review again. "
            "When clean give one brief final reply without tools to trigger acceptance."
        )
    summary = CodingAgentLoop(
        client=client, sandbox=sandbox, tracer=tracer, config=cfg, system_prompt=sys_prompt,
    ).run("\n\n".join(parts))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["status"] == "completed" else 1
