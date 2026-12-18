"""Operator-only comparison of independent execution and official grading files."""
import argparse
import json
from pathlib import Path


def load_run(root):
    root = Path(root)
    summary = json.loads((root / 'agent/summary.json').read_text(encoding='utf-8'))
    official = json.loads((root / 'official-results.json').read_text(encoding='utf-8'))
    rows = [json.loads(line) for line in (root / 'agent/tasks.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    tasks = {}
    for row in rows:
        trace = (root / 'agent' / row['trace']).resolve()
        if not trace.is_relative_to((root / 'agent/traces').resolve()):
            raise ValueError('trace path outside expected run')
        manifest = json.loads((trace / 'manifest.json').read_text(encoding='utf-8'))
        task = json.loads((trace / 'task-input.json').read_text(encoding='utf-8'))
        if row['task_id'] != task['id'] or task['id'] in tasks:
            raise ValueError('task identity mismatch or duplicate')
        tasks[task['id']] = {'row': row, 'input': task, 'manifest': manifest}
    grades = {row['id']: row['passed'] for row in official['results']}
    if (len(rows) != summary['tasks_attempted'] or set(grades) != set(tasks)
            or len(grades) != official['total'] or sum(v is True for v in grades.values()) != official['passed']):
        raise ValueError('execution/grading counts or task IDs disagree')
    return {'summary': summary, 'official': official, 'tasks': tasks, 'grades': grades}


def compare(baseline, optimized):
    base, opt = load_run(baseline), load_run(optimized)
    fixed = []
    if set(base['tasks']) != set(opt['tasks']):
        fixed.append('task set differs')
    for task_id in sorted(set(base['tasks']) & set(opt['tasks'])):
        before, after = base['tasks'][task_id], opt['tasks'][task_id]
        if before['input'] != after['input']:
            fixed.append(task_id + ': prepared task metadata differs')
        for field in ('model', 'base_url', 'limits', 'history_sha256', 'initial_file_hashes'):
            if before['manifest'].get(field) != after['manifest'].get(field):
                fixed.append(task_id + ': ' + field + ' differs')
    result = {'fixed_conditions_match': not fixed, 'differences': fixed,
              'comparison_scope': 'Combined Harness retrieval/memory/execution optimization; not a single-component causal experiment.',
              'runs': {}, 'tasks': [],
              'limitations': 'Single run per configuration on a shared service; server startup settings and competing load require separate operator records. Different output lengths or completion rates affect latency; do not call incomplete/shorter answers a speedup.'}
    for name, run in (('baseline', base), ('optimized', opt)):
        summary, official = run['summary'], run['official']
        result['runs'][name] = {'source_commit': summary['source_commit'], 'profile': summary.get('profile', 'baseline'),
            'passed': official['passed'], 'total': official['total'], 'accuracy': official['passed'] / official['total'] if official['total'] else None,
            **{field: summary[field] for field in ('status_counts', 'wall_s', 'llm_calls', 'tool_calls', 'total_tokens', 'ttft_s', 'tpot_s')},
            'harness_tool_calls': sum(task['row'].get('harness_tool_calls', 0) for task in run['tasks'].values()),
            'model_tool_calls': sum(task['row'].get('model_tool_calls', task['row']['tool_calls']) for task in run['tasks'].values())}
    for task_id in sorted(set(base['tasks']) & set(opt['tasks'])):
        row = {'task_id': task_id}
        for name, run in (('baseline', base), ('optimized', opt)):
            record = run['tasks'][task_id]['row']
            row[name] = {'official_pass': run['grades'][task_id],
                         **{key: record[key] for key in ('status', 'latency_s', 'llm_calls', 'tool_calls', 'total_tokens')},
                         'trace': record['trace']}
        result['tasks'].append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--optimized', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.baseline, args.optimized)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['fixed_conditions_match'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
