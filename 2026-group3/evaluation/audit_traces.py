"""Produce a metadata-only inventory of original local traces and their artifacts."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess


def audit(root):
    runs=[]
    for base in ('traces','runs'):
        for path in sorted((root/base).rglob('events.jsonl')):
            # source snapshots and exported metadata are separate from raw runs.
            if any(part=='source' or part.endswith('-export') for part in path.relative_to(root).parts):
                continue
            parent=path.parent
            issues=[]
            events=[]
            for number,line in enumerate(path.read_text(encoding='utf8').splitlines(),1):
                if not line.strip():
                    continue
                try:
                    item=json.loads(line)
                    if not isinstance(item,dict):
                        raise ValueError()
                    events.append(item)
                except ValueError:
                    issues.append(f'invalid JSON line {number}')
            counts=Counter(e.get('kind') for e in events)
            for event in events:
                for field in ('request_file','response_file','error_file'):
                    if field in event:
                        value=event[field]
                        candidate=(parent/value).resolve() if isinstance(value,str) else None
                        if candidate is None or not candidate.is_relative_to(parent.resolve()) or not candidate.is_file():
                            issues.append(f'missing or invalid {field} at step {event.get("step")}')
            summary={}
            for name in ('manifest.json','summary.json'):
                try:
                    data=json.loads((parent/name).read_text(encoding='utf8'))
                    if name=='summary.json':
                        summary=data
                except (OSError,ValueError):
                    issues.append('missing or invalid '+name)
            requested=counts['llm_request']
            responses=counts['llm_result']+counts['llm_error']
            if requested!=responses:
                issues.append('model request/terminal event counts differ')
            if type(summary.get('llm_calls')) is int and summary['llm_calls']!=requested:
                issues.append('summary model calls differ from events')
            if type(summary.get('tool_calls')) is int and summary['tool_calls']!=counts['tool']:
                issues.append('summary tool count differs from terminal tool events')
            runs.append({'path':str(parent.relative_to(root)),'status':summary.get('status'),
                         'model_requests':requested,'model_terminal_events':responses,
                         'tool_events':counts['tool'],'request_ids':sum(bool(e.get('request_id')) for e in events if e.get('kind')=='llm_result'),
                         'metrics_snapshots':counts['metrics_snapshot'],
                         'metrics_samples':len(list((parent/'metrics').glob('sample-*.txt'))),
                         'issues':issues})
    official=[]
    for p in sorted((root/'runs').glob('*/official-results.json')):
        try:
            score=json.loads(p.read_text(encoding='utf8'))
            official.append({'path':str(p.relative_to(root)),'passed':score.get('passed'),'total':score.get('total')})
        except ValueError:
            official.append({'path':str(p.relative_to(root)),'error':'invalid JSON'})
    history=subprocess.run(['git','log','--format=%h %aI','--','product'],cwd=root,capture_output=True,text=True)
    log_files=[{'path':str(p.relative_to(root)),'bytes':p.stat().st_size}
               for p in sorted((root/'serving/logs').glob('*')) if p.is_file()]
    return {'runs':runs,'raw_run_count':len(runs),'runs_with_inventory_issues':sum(bool(r['issues']) for r in runs),
            'official_result_exports':official,'product_commit_history':history.stdout.splitlines(),
            'serving_logs':log_files,
            'note':'Missing fields in old or interrupted runs require review; this inventory does not certify provenance, grader correctness or secrecy.'}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path.cwd())
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=audit(args.root.resolve())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf8') as f:
        json.dump(result,f,indent=2,ensure_ascii=False)
    print(json.dumps({k:result[k] for k in ('raw_run_count','runs_with_inventory_issues')},indent=2))
