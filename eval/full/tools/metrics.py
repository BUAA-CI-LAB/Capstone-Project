"""Export numeric fields only. Exclude probes from inference timings."""

import sys, json, statistics as st
from pathlib import Path

tag, mode = sys.argv[1:]
run = Path("private") / tag / (tag + "-" + mode)
scores = json.loads((run / "official.json").read_text())
requests = []
tasks = []
for tid, passed in scores.items():
    d = run / "traces" / tid.replace("/", "_")
    rows = [json.loads(x) for x in (d / "agent.jsonl").read_text().splitlines()]
    service = {
        r["request_id"]: r
        for r in map(json.loads, (d / "serving.jsonl").read_text().splitlines())
    }
    records = []
    for row in rows:
        if row["type"] != "llm":
            continue
        r = service[row["request_id"]]
        u = row["usage"]
        records.append(
            dict(
                task=tid,
                step=row["step"],
                id=row["request_id"],
                prompt=u["prompt_tokens"],
                output=u["completion_tokens"],
                ttft_ms=r["ttft_ms"],
                tpot_ms=r["tpot_ms"],
                elapsed_s=r["elapsed_s"],
            )
        )
    tasks.append(
        dict(
            task=tid,
            passed=passed,
            requests=len(records),
            duration_s=rows[-1]["duration_s"],
            tokens=sum(r["prompt"] + r["output"] for r in records),
        )
    )
    requests += records
assert len(scores) == len(tasks) == 10
assert len({r["id"] for r in requests}) == len(requests)


def median(k):
    return round(st.median(r[k] for r in requests if r[k] is not None), 3)


def delta(key):
    def value(p):
        return sum(float(x.split()[-1]) for x in p.read_text().splitlines() if x.startswith('vllm:'+key+'_total{'))
    return int(sum(value(d/'after.prom')-value(d/'before.prom') for d in (run/'traces').iterdir()))
def p95(key):
    v=sorted(r[key] for r in requests if r[key] is not None)
    return round(v[(95*len(v)-1)//100],3) if v else None
hits=delta('prefix_cache_hits')
queries=delta('prefix_cache_queries')
summary = dict(
    p95_ttft_ms=p95('ttft_ms'),p95_tpot_ms=p95('tpot_ms'),
    prefix_hits=hits, prefix_queries=queries,
    prefix_hit_rate=hits/queries if queries else None,
    passed=sum(scores.values()),
    requests=len(requests),
    mean_steps=len(requests) / 10,
    median_ttft_ms=median("ttft_ms"),
    median_tpot_ms=median("tpot_ms"),
    output_tokens_per_request_second=round(
        sum(r["output"] for r in requests) / sum(r["elapsed_s"] for r in requests), 3
    ),
    prefix_cache="enabled",
    sampled_engine_peak_MiB=max(
        int(l.split(",")[2]) for l in (run / "memory.csv").read_text().splitlines()
    ),
)
print(json.dumps(dict(summary=summary, tasks=tasks, requests=requests), indent=2))
