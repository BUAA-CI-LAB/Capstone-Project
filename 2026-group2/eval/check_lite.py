"""Read-only, independent audit of a completed run. Print JSON to stdout."""
import collections, hashlib, json, math, re, statistics, sys
from pathlib import Path
run = Path(sys.argv[1])
def jsonlines(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def load(p): return json.loads(p.read_text())
def percentiles(reqs):
    result={}
    for k in ("ttft_ms","tpot_ms"):
        values=sorted(r[k] for r in reqs if r[k] and r[k]>0)
        for q in (50,95):
            result[k+"_p"+str(q)] = values[math.ceil(q*len(values)/100)-1] if values else None
    return result
def counters(path):
    count=collections.defaultdict(float)
    for line in path.read_text().splitlines():
        m=re.match(r'^(vllm:[a-zA-Z0-9_]+)(?:\{[^}]*\})?\s+([-+]?[.eE\d+-]+)',line)
        if m:
            count[m.group(1)]+=float(m.group(2))
    return count
cases=jsonlines(run/'cases.jsonl')
if len(cases)!=5 or len({r['id'] for r in cases})!=5:
    raise ValueError("Five different cases required")
rows=[]
requests=[]
for case in cases:
    path=run/"traces"/case["run_id"]
    tr=jsonlines(path/"trace.jsonl")
    sv=jsonlines(path/"service.jsonl")
    met=load(path/"service_metrics.json")
    llms=[r for r in tr if r["type"]=="llm"]
    tools=[r for r in tr if r["type"]=="tool"]
    req_ids=[r["request_id"] for r in llms]
    assert req_ids==[r["request_id"] for r in sv if r["type"]=="llm"]
    assert len(llms)==case["steps"] and tr[-1]["type"]=="finish"
    assert all((run/r["messages"]).is_file() for r in llms)
    assert all((path/f).stat().st_size>0 for f in ["metrics_before.prom","metrics_after.prom","memory.jsonl"])
    assert all(sum(r['usage'].get(k,0) for r in llms)==case[k] for k in ('prompt_tokens','completion_tokens'))
    bed=run/'workspace'/case['id'].replace('/','_')/'testbed'
    assert case['after']=={p.relative_to(bed).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in bed.rglob("*") if p.is_file()}
    changed=sorted(k for k in set(case["before"])|set(case["after"]) if case["before"].get(k)!=case["after"].get(k))
    rows.append({k:v for k,v in case.items() if k not in ("before","after")} | dict(
        changed=changed, tools=len(tools),errors=sum(r["exit_code"]!=0 for r in tools),
        cache=met["prefix_cache_hit_rate"], engine_gpu_mib=met["peak_engine_gpu_mib"],
        engine_rss_mib=met["peak_engine_rss_mib"],system_used_mib=met["peak_system_used_mib"],
        server_requests=met["requests"],memory_samples=met["memory_samples"],**percentiles(llms)))
    requests.extend(llms)
ids=set(r["request_id"] for r in requests)
assert len(ids)==len(requests) and not ids.intersection({"","chatcmpl-unknown"})
a,b=(counters(run/'service'/f) for f in ('initial.prom','final.prom'))
delta=lambda k: b["vllm:"+k]-a["vllm:"+k]
def ratio(n,d):
    return round(delta(n)/delta(d),6) if delta(d)>0 else None
total=dict(requests=len(requests),unique_ids=len(ids),server_requests=delta("request_success_total"),
           steps_per_task=len(requests)/len(cases),wall_s=sum(r["duration_ms"] for r in rows)/1000,
           prompt_tokens=sum(r["prompt_tokens"] for r in rows),completion_tokens=sum(r["completion_tokens"] for r in rows),
           cache_hits=delta("prefix_cache_hits_total"),cache_queries=delta("prefix_cache_queries_total"),
           cache=ratio("prefix_cache_hits_total","prefix_cache_queries_total"),
           output_tokens_per_s=ratio("generation_tokens_total","e2e_request_latency_seconds_sum"),
           generation_tokens=delta("generation_tokens_total"),server_request_time_s=delta("e2e_request_latency_seconds_sum"),
           **percentiles(requests))
for k in ("engine_gpu_mib","engine_rss_mib","system_used_mib"):
    total["peak_"+k]=max((r[k] for r in rows if r[k] is not None),default=None)
print(json.dumps(dict(total=total,cases=rows),ensure_ascii=False,indent=2))
