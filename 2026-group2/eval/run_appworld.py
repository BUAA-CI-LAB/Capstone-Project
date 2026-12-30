"""Batch runner and official evaluator for the 5 fixed AppWorld benchmark tasks."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.appworld_adapter import AppWorldRunner
from harness.llm_client import OpenAIStreamClient
from harness.tracer import TraceLogger, scrape_vllm_metrics, summarize_vllm_metrics

FIXED_APPWORLD_TASKS = ["21abae1_1", "afc4005_1", "29a7b7e_1", "d194965_1", "3aa1a22_1"]


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(q / 100.0 * (len(ordered) - 1))))
    return round(ordered[idx], 2)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run and evaluate the 5 fixed AppWorld tasks.")
    ap.add_argument("--appworld-root", default=str(ROOT / "appworld_data"))
    ap.add_argument("--experiment-name", default="group2_qwen38_27b_opt")
    ap.add_argument("--base-url", default="http://127.0.0.1:8102/v1")
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--max-tokens", type=int, default=4096, help="Maximum generated tokens per request")
    ap.add_argument("--max-steps", type=int, default=35)
    ap.add_argument("--max-tool-chars", type=int, default=4500)
    ap.add_argument("--task-ids", default=",".join(FIXED_APPWORLD_TASKS))
    ap.add_argument("--enable-thinking", action="store_true")
    args = ap.parse_args()
    if args.max_tokens <= 0:
        ap.error("--max-tokens must be positive")
    task_ids = [t.strip() for t in args.task_ids.split(",") if t.strip()]

    from appworld import AppWorld, evaluate_tasks, update_root

    update_root(str(Path(args.appworld_root).resolve()))
    client = OpenAIStreamClient(
        base_url=args.base_url, model=args.model, enable_thinking=True if args.enable_thinking else False,
    )
    metrics_before = scrape_vllm_metrics(args.base_url)
    results: list[dict[str, Any]] = []
    all_ttfts: list[float] = []
    all_tpots: list[float] = []
    total_llm_s = 0.0

    for idx, tid in enumerate(task_ids, start=1):
        run_id = f"{args.experiment_name}_{tid}"
        tracer = TraceLogger(ROOT / "traces", run_id=run_id, module=tid, base_url=args.base_url)
        with AppWorld(
            task_id=tid, experiment_name=args.experiment_name, max_interactions=max(100, args.max_steps * 2),
        ) as world:
            run_res = AppWorldRunner(
                client, tracer, max_steps=args.max_steps, max_tool_chars=args.max_tool_chars,
                max_tokens=args.max_tokens,
            ).run(world)
            ev = world.evaluate(suppress_errors=True)
            passed = bool(getattr(ev, "success", False))
            pass_cnt = int(getattr(ev, "pass_count", 0))
            total_cnt = int(getattr(ev, "total_count", 0))
            task_completed = bool(world.task_completed())
        all_ttfts.extend(run_res.get("ttft_ms_list") or [])
        all_tpots.extend(run_res.get("tpot_ms_list") or [])
        total_llm_s += float(run_res.get("llm_wall_s") or 0.0)
        row = {
            "task_id": tid, "passed": passed, "task_completed": task_completed,
            "tests_passed": pass_cnt, "tests_total": total_cnt, "steps": run_res.get("steps", 0),
            "prompt_tokens": run_res.get("prompt_tokens", 0), "completion_tokens": run_res.get("completion_tokens", 0),
            "duration_ms": run_res.get("duration_ms", 0), "run_id": run_id,
        }
        results.append(row)
        print(f"[{idx}/{len(task_ids)}] {tid} | pass={passed} ({pass_cnt}/{total_cnt}) | steps={row['steps']} | "
              f"tok={row['prompt_tokens']}+{row['completion_tokens']} | {row['duration_ms']/1000:.1f}s", flush=True)

    metrics_after = scrape_vllm_metrics(args.base_url)
    svc_summary = summarize_vllm_metrics(metrics_before, metrics_after)
    official_eval = evaluate_tasks(task_ids=task_ids, experiment_name=args.experiment_name, include_details=True, save_reports=True)
    total_comp = sum(r["completion_tokens"] for r in results)
    total_prompt = sum(r["prompt_tokens"] for r in results)
    pass_num = sum(1 for r in results if r["passed"])
    summary = {
        "experiment_name": args.experiment_name,
        "model": args.model,
        "base_url": args.base_url,
        "max_tokens": args.max_tokens,
        "agent_metrics": {
            "tasks_passed": pass_num, "tasks_total": len(results),
            "success_rate": round(pass_num / max(1, len(results)), 4),
            "avg_steps": round(statistics.mean(r["steps"] for r in results), 2),
            "avg_prompt_tokens": round(total_prompt / max(1, len(results)), 1),
            "avg_completion_tokens": round(total_comp / max(1, len(results)), 1),
        },
        "service_metrics": {
            "ttft_ms_p50": _percentile(all_ttfts, 50), "ttft_ms_p95": _percentile(all_ttfts, 95),
            "tpot_ms_p50": _percentile(all_tpots, 50), "tpot_ms_p95": _percentile(all_tpots, 95),
            "client_output_throughput_tok_per_s": round(total_comp / total_llm_s, 2) if total_llm_s > 0 else None,
            "server_mean_ttft_ms": svc_summary["mean_ttft_ms"],
            "server_mean_tpot_ms": svc_summary["mean_tpot_ms"],
            "server_mean_e2e_ms": svc_summary["mean_e2e_ms"],
            "server_output_throughput_tok_per_s": svc_summary["output_throughput_tok_per_s"],
            "prefix_cache_hit_rate": svc_summary["prefix_cache_hit_rate"],
            "prefix_cache_hits": svc_summary["prefix_cache_hits"],
            "prefix_cache_queries": svc_summary["prefix_cache_queries"],
            "prefill_kv_computed_tokens": svc_summary["prefill_kv_computed_tokens"],
            "vllm_metrics_delta": svc_summary["delta"],
        },
        "official_evaluate_tasks": official_eval,
        "per_task": results,
    }
    out_path = ROOT / "eval/results" / f"appworld_{args.experiment_name}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
