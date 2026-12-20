"""Run the course's fixed five tasks through the local Harness, in fresh worlds."""
import argparse
from collections import Counter
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import shutil
import time

from evaluation.prepare_appworld import CONFIG, check, development_subset
from .appworld_agent import run_task
from .coding_tools import REPO
from .run_d01 import prepare_git
from .stream_client import distribution
from .trace import Trace, utc_now


def evaluate(args):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', args.label):
        raise ValueError('Use a simple new experiment label')
    check(args.root)
    dataset, task_ids = (development_subset(args.root, args.dev_count, distinct=args.dataset=='dev-mix')
                         if args.dataset != 'course' else (CONFIG['dataset'], CONFIG['task_ids']))
    official = args.root / 'experiments/outputs' / args.label
    output = REPO / 'runs' / args.label
    if official.exists() or output.exists():
        raise FileExistsError('Run label already exists; select a new label to retain previous results')
    source_commit = prepare_git()
    output.mkdir(parents=True, exist_ok=False)
    # Official AppWorld initialization replaces its task output directory;
    # reserve a new experiment name before launching any workers.
    official.mkdir(parents=True, exist_ok=False)
    shutil.copytree(REPO / 'harness', output / 'source/harness', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    started, start_utc = time.monotonic(), utc_now()
    rows = []
    for task_id in task_ids:
        trace = Trace(output / 'agent/traces' / task_id)
        print('Trace:', trace.root, flush=True)
        row = run_task(args, task_id, trace, source_commit)
        row['trace'] = trace.root.relative_to(output).as_posix()
        rows.append(row)
        with (output / 'tasks.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(task_id, row['status'], 'request count', row['llm_calls'], 'tools', row['tool_calls'], flush=True)
        if row['status'] == 'interrupted':
            break
    elapsed = time.monotonic() - started
    requests = [r for row in rows for r in row['model_request_metrics']]
    counts = [r['output_tokens'] for r in requests]
    totals = [row['total_tokens'] for row in rows]
    summary = {'dataset': dataset, 'task_ids': task_ids, 'label': args.label,
        'profile': args.profile, 'source_commit': source_commit, 'model': args.model, 'base_url': args.base_url,
        'appworld_version': version('appworld'), 'python': os.sys.version.split()[0],
        'started_utc': start_utc, 'ended_utc': utc_now(), 'wall_s': elapsed,
        'tasks_attempted': len(rows), 'status_counts': dict(Counter(row['status'] for row in rows)),
        'official_score': None, 'llm_calls': sum(row['llm_calls'] for row in rows),
        'tool_calls': sum(row['tool_calls'] for row in rows), 'execute_calls': sum(row['execute_calls'] for row in rows),
        'total_tokens': sum(totals) if all(type(t) is int for t in totals) else None,
        'ttft_s': distribution([r['ttft_s'] for r in requests if r['ttft_s'] is not None]),
        'tpot_s': distribution([r['tpot_s'] for r in requests if r['tpot_s'] is not None]),
        'request_latency_s': distribution([r['latency_s'] for r in requests]),
        'agent_output_tok_per_s': sum(counts)/elapsed if counts and all(type(c) is int for c in counts) and elapsed>0 else None,
        'limits': {k: getattr(args,k) for k in ('max_calls','max_tools','max_seconds','request_timeout','max_output_tokens')},
        'temperature': 0, 'thinking': False, 'observation_page_chars': 10000 if args.profile=='baseline' else 3500,
        'note': 'Official grading is separate. Client arrival latency; tool count counts Python cells and observation pages, not individual app API calls.'}
    if args.profile in ('guarded', 'adaptive', 'documented'):
        summary['guard_counts'] = {k: sum(row[k] for row in rows) for k in
                                   ('repeat_warnings', 'deferred_calls', 'submission_reviews', 'tool_errors')}
        summary['note'] = ('Official grading is separate. Tools include reviews and deferred calls. '
                           'Deferred attempts are not counted as execution errors. Reviews validate references only.')
    if args.profile in ('adaptive', 'documented'):
        summary['adaptive_counts'] = {k: sum(row[k] for row in rows) for k in
                                      ('budget_phases', 'truncated_requests', 'resumed_after_length', 'combined_submissions')}
        summary['note'] += (' A combined submission counts as one model tool call and includes a review and '
                            'one Python execution attempt. Recovery means a subsequent successful cell, not a grade.')
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--label', required=True)
    parser.add_argument('--profile', choices=('baseline', 'optimized', 'accuracy', 'guarded', 'adaptive', 'documented'), required=True)
    parser.add_argument('--dataset', choices=('course', 'dev', 'dev-mix'), default='course')
    parser.add_argument('--dev-count', type=int, default=2)
    parser.add_argument('--base-url', default='http://127.0.0.1:8103/v1')
    parser.add_argument('--model', default='group3-desktop-fp8')
    parser.add_argument('--max-calls', type=int, default=24)
    parser.add_argument('--max-tools', type=int, default=48)
    parser.add_argument('--max-seconds', type=float, default=2400)
    parser.add_argument('--request-timeout', type=float, default=600)
    parser.add_argument('--max-output-tokens', type=int, default=2048)
    args = parser.parse_args(); args.root = args.root.resolve()
    if min(args.max_calls,args.max_tools,args.max_seconds,args.request_timeout,args.max_output_tokens,args.dev_count) <= 0:
        parser.error('Budgets must be positive')
    summary = evaluate(args)
    return 0 if summary['tasks_attempted'] == len(summary['task_ids']) else 1


if __name__ == '__main__':
    raise SystemExit(main())
