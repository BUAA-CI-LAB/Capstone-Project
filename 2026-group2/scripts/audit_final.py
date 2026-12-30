"""Audit a single GPU queue batch. No model, test inputs or network required."""
import argparse
import csv
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OD = {"3-1/neo/0", "3-66/neo/8", "2-23/neo/9", "3-97/neo/3", "2-24/neo/4"}
AW = {"21abae1_1", "afc4005_1", "29a7b7e_1", "d194965_1", "3aa1a22_1"}


def require(condition, context):
    if not condition:
        raise ValueError(str(context))


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def counter(path, name):
    values = [float(row.split()[-1]) for row in path.read_text().splitlines()
              if re.match(r'^vllm:' + name + r'(?:\{|\s)', row)]
    require(values, (path, name))
    return sum(values)


def inspect(folder, info, pid):
    agent = lines(folder / 'trace.jsonl')
    service = lines(folder / 'service.jsonl')
    met = read(folder / 'service_metrics.json')
    req = [r for r in agent if 'request_id' in r]
    srv = [r for r in service if 'request_id' in r]
    require(met['server_pid'] == pid and met['run_id'] == folder.name, folder)
    require(agent[-1]['type'] == 'finish' and service[-1]['type'] == 'run', folder)
    require(len(req) == len(srv) == info['steps'] > 0, folder)
    for a, b in zip(req, srv):
        require(a['run_id'] == folder.name and a['request_id'].startswith('chatcmpl-')
                and a['request_id'] != 'chatcmpl-unknown' and not a.get('error'), folder)
        for key in ('request_id','run_id','step','usage','ttft_ms','tpot_ms','e2e_ms'):
            require(a[key] == b[key], (folder, key))
        require((folder.parent.parent / a['messages']).is_file(), (folder, 'messages'))
        require(a['ttft_ms'] > 0 and a['e2e_ms'] >= a['ttft_ms'], folder)
        if a['usage']['completion_tokens'] > 1:
            require(a['tpot_ms'] > 0, folder)
    for name in ('prompt_tokens','completion_tokens'):
        require(sum(r['usage'][name] for r in req) == info[name] == agent[-1][name], (folder, name))
    require(agent[-1]['duration_ms'] == info['duration_ms'], folder)
    samples = lines(folder / 'memory.jsonl')
    require(len(samples) == met['memory_samples'] > 0, folder)
    peak = max(s['engine_gpu_mib'] or 0 for s in samples)
    require(peak == met['peak_engine_gpu_mib'] and peak > 0, folder)
    for phase in ('before','after'):
        require((folder / f'metrics_{phase}.prom').stat().st_size > 0, folder)
    return req, peak, met['request_count_matches']


def aggregate(rows, req, windows):
    def delta(key):
        return sum(counter(end, key) - counter(start, key) for start, end in windows)
    def pct(key, q):
        values = sorted(r[key] for r in req if r[key] is not None)
        return values[math.ceil(len(values)*q/100)-1]
    seconds = delta('e2e_request_latency_seconds_sum')
    output = sum(row['completion_tokens'] for row in rows)
    hits, queries = (delta('prefix_cache_'+name+'_total') for name in ('hits','queries'))
    require(delta('request_success_total') == len(req), 'request count vs vLLM')
    require(delta('generation_tokens_total') == output, 'output tokens vs vLLM')
    require(0 <= hits <= queries and queries > 0, 'cache')
    ms = sum(r['duration_ms'] for r in rows)
    return dict(passed=sum(row['passed'] for row in rows), tasks=len(rows), requests=len(req),
                avg_steps=len(req)/len(rows), prompt_tokens=sum(r['prompt_tokens'] for r in rows),
                completion_tokens=output, duration_ms=ms, service_seconds=seconds,
                service_output_tok_s=output/seconds, task_output_tok_s=output*1000/ms,
                cache_hits=hits, cache_queries=queries, cache_frac=hits/queries,
                peak_engine_gpu_mib=max(row['gpu_mib'] for row in rows),
                **{f'{key}_p{q}':pct(key,q) for key in ('ttft_ms','tpot_ms') for q in (50,95)})


def audit(run):
    pid = int((run/'service/pid').read_text())
    batch = 'group2_' + run.name
    require((run/'experiment').read_text().strip() == batch, batch)
    od = read(run/'results.json')
    aw = read(run/'appworld.json')
    require(aw == read(ROOT/f'eval/results/appworld_{batch}.json'), 'AppWorld result copy')
    require(aw['experiment_name'] == batch and aw['max_tokens'] == 3072, batch)
    a = aw['official_evaluate_tasks']['individual']
    o = {r['id']:r['passed'] for r in od['results']}
    require(set(a)==AW and set(o)==OD and len(od['results'])==5, 'official IDs')
    require(sum(o.values()) == od['passed'], 'Odyssey score')
    require(sum(v['success'] for v in a.values()) == aw['agent_metrics']['tasks_passed'], 'AppWorld score')
    rows, requests, windows, summary = [], [], [], {}
    for suite, cases, prefix in [('OdysseyBench',lines(run/'cases.jsonl'),''),
                                 ('AppWorld',aw['per_task'],'appworld_')]:
        subset, calls = [], []
        for c in cases:
            if suite=='OdysseyBench':
                tid=c['id']
                passed=o[tid]
                folder=run/'traces'/(run.name+'_'+tid.replace('/','_'))
                report=run/'results.json'
            else:
                tid=c['task_id']
                passed=a[tid]['success']
                folder=ROOT/'traces'/(batch+'_'+tid)
                report=ROOT/'appworld_data/experiments/outputs'/batch/'tasks'/tid/'evaluation/report.md'
                fails=int(re.search(r'Num Failed Tests\s*:\s*(\d+)',report.read_text())[1])
                require((fails==0) == passed == c['passed'] and fails==len(a[tid]['failures']),tid)
            require(c['run_id']==folder.name,folder)
            req, peak, match = inspect(folder,c,pid)
            calls.extend(req)
            subset.append(dict(suite=suite, task=tid, passed=passed, steps=c['steps'],
                prompt_tokens=c['prompt_tokens'],completion_tokens=c['completion_tokens'],
                duration_ms=c['duration_ms'], gpu_mib=peak, count_matches=match, run_id=folder.name,
                trace_dir=str(folder.relative_to(ROOT)), judge=str(report.relative_to(ROOT))))
        require(len(subset)==5 and {r['task'] for r in subset}==(OD if not prefix else AW),suite)
        window=[run/'service'/f'{prefix}{phase}.prom' for phase in ('initial','final')]
        summary[suite]=aggregate(subset,calls,[window])
        rows.extend(subset)
        requests.extend(calls)
        windows.append(window)
    require(len({r['request_id'] for r in requests})==len(requests),'duplicate request')
    summary['all']=aggregate(rows,requests,windows)
    return rows,summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--csv',type=Path)
    args=parser.parse_args()
    rows,summary=audit(args.run.resolve())
    if args.csv:
        with args.csv.open('x',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(summary,indent=2))
