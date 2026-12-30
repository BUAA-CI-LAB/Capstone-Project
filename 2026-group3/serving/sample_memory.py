"""Sample the owned vLLM process tree on Linux/DGX, without changing it."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time


def owned_tree(pid):
    processes = {}
    for line in subprocess.check_output(['ps','-eo','pid=,ppid=,uid=,rss='], text=True).splitlines():
        p, parent, uid, rss = map(int, line.split())
        if uid == os.getuid():
            processes[p] = (parent, rss)
    if pid not in processes:
        return {}
    selected = {pid}
    while True:
        children = {p for p, (parent, _) in processes.items() if parent in selected}
        if children <= selected:
            break
        selected.update(children)
    return {p: processes[p][1] for p in selected}


def sample(pid):
    tree = owned_tree(pid)
    if not tree:
        raise RuntimeError('Service PID is no longer an owned running process')
    data = {'utc': datetime.now(timezone.utc).isoformat(), 'pids': sorted(tree),
            'rss_sum_mib': sum(tree.values())/1024, 'gpu_process_memory_mib': None}
    # RSS can count shared mappings more than once. PSS apportions shared pages.
    pss = []
    for p in tree:
        try:
            for line in Path(f'/proc/{p}/smaps_rollup').read_text().splitlines():
                if line.startswith('Pss:'):
                    pss.append(int(line.split()[1]))
                    break
        except OSError:
            pass
    data['pss_sum_mib'] = sum(pss)/1024 if len(pss)==len(tree) else None
    try:
        result = subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory',
                                 '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5)
        if result.returncode:
            raise ValueError('nvidia-smi query unavailable')
        values = []
        for row in csv.reader(result.stdout.splitlines()):
            if len(row)==2 and row[0].strip().isdigit() and int(row[0]) in tree:
                values.append(float(row[1].strip()))
        data['gpu_process_memory_mib'] = sum(values) if values else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        data['gpu_query_unavailable'] = True
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pid',type=int,required=True)
    parser.add_argument('--seconds',type=float,default=60)
    parser.add_argument('--interval',type=float,default=2)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if min(args.seconds,args.interval,args.pid)<=0:
        parser.error('Positive PID, seconds and interval required')
    if not owned_tree(args.pid):
        parser.error('PID must belong to current user')
    args.output.mkdir(parents=True,exist_ok=False)
    rows=[]
    started=time.monotonic()
    stop='duration_elapsed'
    try:
        with (args.output/'memory.jsonl').open('x',encoding='utf8') as stream:
            while time.monotonic()-started < args.seconds:
                row=sample(args.pid)
                rows.append(row)
                stream.write(json.dumps(row)+'\n')
                stream.flush()
                time.sleep(min(args.interval,max(0,args.seconds-(time.monotonic()-started))))
    except KeyboardInterrupt:
        stop='operator_stopped'
    except RuntimeError:
        stop='service_exited'
    summary={'root_pid':args.pid,'samples':len(rows),'stop':stop,'interval_s':args.interval,
             'note':'Sample maxima only. DGX unified memory and process RSS/PSS are distinct from GPU allocation. RSS can double count shared pages.'}
    for key in ('rss_sum_mib','pss_sum_mib','gpu_process_memory_mib'):
        summary['max_'+key]=max((r[key] for r in rows if r[key] is not None),default=None)
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
