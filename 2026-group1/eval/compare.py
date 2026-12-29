import json,hashlib
from pathlib import Path
def read(p):return json.loads(Path(p).read_text())
groups={}
for mode in ['isolated','shared']:
    tag='prefix22-'+mode
    d=Path('private',tag)
    r=d/(tag+'-bf16')
    m=read(tag+'.metrics.json')
    cfg=read(r/'config.json')
    files={str(f.relative_to(r)):hashlib.sha256(f.read_bytes()).hexdigest() for f in (r/'workspace').rglob('*.json') if f.name in ('task.json','chat_history.json')}
    signature=[read(d/'sources.json'),read(d/'course.json'),cfg['gen'],cfg['order'],cfg['service']['pid'],files]
    if groups:assert sig==signature
    sig=signature
    calls=[json.loads(line) for p in (r/'traces').glob('*/agent.jsonl') for line in p.read_text().splitlines() if json.loads(line)['type']=='llm']
    assert len(m['tasks'])==10 and len(calls)==m['summary']['requests'] and all(c['complete'] for c in calls)
    assert len({c['input']['cache_salt'] for c in calls})==(len(calls) if mode=='isolated' else 1)
    groups[mode]={**m['summary'],'duration_s':sum(a['duration_s'] for a in m['tasks']),'tokens':sum(a['tokens'] for a in m['tasks'])}
groups['observed_isolation']=groups['isolated']['prefix_hits']==0 and groups['shared']['prefix_hits']>0
with open('comparison.json','x') as out:json.dump(groups,out,indent=2)
print(groups)
