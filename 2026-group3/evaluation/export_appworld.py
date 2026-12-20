"""Operator-only results export; keep decrypted benchmark material in the local AppWorld root."""
import argparse
from pathlib import Path
import json
import re
import shutil

from .prepare_appworld import CONFIG
from harness.coding_tools import REPO


TASK_FIELDS = ('task_id','run_id','profile','status','completed_api','official_score','latency_s','llm_calls',
               'tokenize_calls','tool_calls','execute_calls','tool_errors','total_tokens','model_request_metrics',
               'truncated_requests','request_errors','metrics_sampler','trace','repeat_warnings','deferred_calls','submission_reviews',
               'budget_phases','resumed_after_length','combined_submissions')
EVENT_FIELDS = ('kind','run_id','utc','monotonic_s','step','status','name','origin','tool_number',
                'latency_s','timeout_s','max_output_tokens','request_id','finish_reason','usage','ttft_s','ttft_content_s',
                'ttft_tool_s','tpot_s','itl_chunk_s','output_tokens','meaningful_chunks','output_tok_per_s','prompt_tokens',
                'max_model_len','output_reserve','phase','kept_rounds','retained_observations','http_status','streaming','period',
                'calls_left','tools_left')


def export(root, label, target, repo=REPO):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}',label): raise ValueError('Invalid label')
    run=repo/'runs'/label
    summary=json.loads((run/'summary.json').read_text(encoding='utf-8'))
    dataset=summary.get('dataset', CONFIG['dataset'])
    task_ids=summary.get('task_ids', CONFIG['task_ids'])
    if dataset==CONFIG['dataset']:
        if task_ids!=CONFIG['task_ids']: raise ValueError('Unexpected course task list')
    elif re.fullmatch(r'capstone_group3_dev(?:mix)?[1-9][0-9]*',dataset):
        registered=(root/'data/datasets'/(dataset+'.txt')).read_text(encoding='utf-8').splitlines()
        if registered!=task_ids or set(task_ids)&set(CONFIG['task_ids']): raise ValueError('Unexpected development task list')
    else:
        raise ValueError('Unknown evaluation dataset')
    judge=root/'experiments/outputs'/label/'evaluations'/(dataset+'.json')
    # Only success booleans and aggregate metrics are extracted. Detailed
    # evaluation conditions, stack traces and task database state stay local.
    official=json.loads(judge.read_text(encoding='utf-8'))
    individual=official['individual']
    if set(individual)!=set(task_ids): raise ValueError('Official grade task set differs')
    grades=[]
    for task in task_ids:
        value=individual[task].get('success',individual[task].get('passes_fully'))
        if type(value) is not bool: raise ValueError('Missing official success flag for '+task)
        grades.append({'task_id':task,'passed':value})
    target.mkdir(parents=True,exist_ok=False)
    (target/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    result={'passed':sum(g['passed'] for g in grades),'total':len(grades),'results':grades,'aggregate':official['aggregate']}
    (target/'official-results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    rows=[]
    for line in (run/'tasks.jsonl').read_text(encoding='utf-8').splitlines():
        row=json.loads(line); rows.append({k:row[k] for k in TASK_FIELDS if k in row})
        trace=(run/row['trace']).resolve()
        if not trace.is_relative_to((run/'agent/traces').resolve()): raise ValueError('Invalid trace path')
        out=target/row['trace']; out.mkdir(parents=True)
        shutil.copyfile(trace/'manifest.json',out/'manifest.json')
        with (out/'events-metadata.jsonl').open('x',encoding='utf-8') as stream:
            for event_line in (trace/'events.jsonl').read_text(encoding='utf-8').splitlines():
                event=json.loads(event_line)
                stream.write(json.dumps({k:event[k] for k in EVENT_FIELDS if k in event},ensure_ascii=False)+'\n')
        for file in trace.glob('metrics-*.txt'):
            shutil.copyfile(file,out/file.name)
        if (trace/'metrics').is_dir():
            shutil.copytree(trace/'metrics',out/'metrics')
        for file in trace.glob('llm-*.metrics.json'):
            shutil.copyfile(file,out/file.name)
    (target/'tasks.jsonl').write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows),encoding='utf-8')
    (target/'README.txt').write_text('Export contains official success flags and execution/metric metadata. Raw prompts, Python cells, observations, app DBs and detailed grader outputs are retained on the DGX under the original runs and AppWorld root. This export omits them to protect benchmark data and account credentials.\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--label',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); export(args.root.resolve(),args.label,args.output.resolve())


if __name__=='__main__': main()
