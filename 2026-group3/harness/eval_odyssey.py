"""Run prepared tasks; official judge is invoked separately after Agent completion."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

from .office_agent import run_task, load_task
from .run_d01 import prepare_git
from .stream_client import distribution
from .trace import Trace, utc_now


def evaluate(args, runner=run_task, code_version=prepare_git):
    workspace, output = args.workspace.resolve(), args.output.resolve()
    if not workspace.is_dir() or workspace.is_symlink():
        raise ValueError('prepared workspace missing or symlinked')
    if output == workspace or output.is_relative_to(workspace):
        raise ValueError('Agent traces belong outside prepared workspaces')
    task_dirs = sorted(path.parent for path in workspace.glob('*/task.json'))
    if not task_dirs:
        raise ValueError('no prepared task.json files; run prepare_odyssey first')
    if args.task_id:
        task_dirs = [path for path in task_dirs if load_task(path)['id'] == args.task_id]
    if args.limit:
        task_dirs = task_dirs[:args.limit]
    if not task_dirs:
        raise ValueError('task selection empty')
    # Check all locks before creating any new run artifacts.
    if any((path / '.agent-run.lock').exists() for path in task_dirs):
        raise ValueError('selected workspace already attempted; prepare a new label, never reuse outputs')
    source_commit = code_version()
    output.mkdir(parents=True, exist_ok=False)
    started, utc = time.monotonic(), utc_now()
    rows = []
    for task_dir in task_dirs:
        if task_dir.is_symlink():
            raise ValueError('symlinked task directory')
        trace = Trace(output / 'traces' / task_dir.name)
        print('Trace:', trace.root, flush=True)
        row = runner(task_dir, trace, args, source_commit)
        row['trace'] = str(trace.root.relative_to(output))
        rows.append(row)
        with (output / 'tasks.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(row.get('task_id'), row['status'], '模型请求', row['llm_calls'], '工具', row['tool_calls'], flush=True)
        if row['status'] == 'interrupted':
            break
    elapsed = time.monotonic() - started
    requests = [request for row in rows for request in row['model_request_metrics']]
    output_counts = [request['output_tokens'] for request in requests]
    full_output_usage = bool(output_counts) and all(type(value) is int for value in output_counts)
    totals = [row['total_tokens'] for row in rows]
    summary = {'source_commit': source_commit, 'model': args.model, 'base_url': args.base_url,
               'profile': getattr(args, 'profile', 'baseline'),
               'workspace': str(workspace), 'started_utc': utc, 'ended_utc': utc_now(), 'wall_s': elapsed,
               'tasks_attempted': len(rows), 'status_counts': dict(Counter(row['status'] for row in rows)),
               'official_score': None, 'llm_calls': sum(row['llm_calls'] for row in rows),
               'tool_calls': sum(row['tool_calls'] for row in rows),
               'harness_tool_calls': sum(row.get('harness_tool_calls', 0) for row in rows),
               'model_tool_calls': sum(row.get('model_tool_calls', row['tool_calls']) for row in rows),
               'planner_fallbacks': sum(row.get('planner_fallbacks', 0) for row in rows),
               'total_tokens': sum(totals) if all(type(value) is int for value in totals) else None,
               'ttft_s': distribution([r['ttft_s'] for r in requests if r['ttft_s'] is not None]),
               'tpot_s': distribution([r['tpot_s'] for r in requests if r['tpot_s'] is not None]),
               'request_latency_s': distribution([r['latency_s'] for r in requests]),
               'agent_output_tok_per_s': sum(output_counts) / elapsed if full_output_usage and elapsed > 0 else None,
               'output_usage_coverage': {'available': sum(type(v) is int for v in output_counts), 'requests': len(requests)},
               'note': 'model_completed means execution finished, NOT official pass. Metrics are client streaming arrival; task wall time includes tools/preflight/monitoring. Grade separately on unchanged workspaces.'}
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--base-url', default='http://127.0.0.1:8103/v1')
    parser.add_argument('--model', default='group3-desktop-fp8')
    parser.add_argument('--profile', choices=('baseline', 'optimized'), default='baseline',
                        help='baseline preserves original strategy; optimized adds bounded contextual retrieval and persistent evidence')
    parser.add_argument('--task-id')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--max-calls', type=int, default=24)
    parser.add_argument('--max-tools', type=int, default=48)
    parser.add_argument('--max-seconds', type=float, default=2400)
    parser.add_argument('--request-timeout', type=float, default=600)
    parser.add_argument('--max-output-tokens', type=int, default=2048)
    args = parser.parse_args()
    if (args.max_calls < 2 or args.max_tools < 1 or args.max_seconds <= 0 or args.request_timeout <= 0
            or args.max_output_tokens < 1 or (args.limit is not None and args.limit < 1)):
        parser.error('invalid budgets')
    summary = evaluate(args)
    return 0 if all(status == 'model_completed' for status in summary['status_counts']) else 1


if __name__ == '__main__':
    raise SystemExit(main())
