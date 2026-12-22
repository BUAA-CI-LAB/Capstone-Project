"""Offline check of committed web output, request references and browser test reports."""
from pathlib import Path
import hashlib,json,subprocess as sp
root=Path(__file__).resolve().parents[1]
def git(*args):return sp.check_output(['git','-C',str(root),*args])
def lines(p):return [json.loads(t) for t in p.read_text('utf8').splitlines()]
def sha(b):return hashlib.sha256(b).hexdigest()
import sys
external=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else root.parent/"traces"
notes=sorted((root/"dev-log").glob("M1?-*.json"))
if "--museum" in sys.argv:
    notes=[f for f in notes if f.name[:3] in ("M18","M19")]
    assert len(notes)==2
elif "--studio" in sys.argv:
    notes=[f for f in notes if f.name[:3] in ("M15","M16","M17")]
    assert len(notes)==3
else:
    notes=[f for f in notes if f.name[:3] in ("M12","M13","M14")]
assert notes, "missing manifests"
for f in notes:
    note=json.loads(f.read_text('utf8'))
    folder=external/note['run']
    agent=lines(folder/'agent.jsonl')
    client=lines(folder/'serving.jsonl') if agent[0]['type']!='replay' else []
    model=[r for r in agent if r['type']=='llm']
    assert [x['request_id'] for x in model]==[x['request_id'] for x in client]
    if agent[0]['type']=='replay':
        source=folder.parent/agent[0]['source']
        model=[x for x in lines(source/'agent.jsonl') if x['type']=='llm' and x['request_id']==note['request']]
        assert len(model)==1 and sha((source/model[0]['output_sse']).read_bytes())==agent[0]['sha256']
        assert any(x['request_id']==note['request'] for x in lines(source/'serving.jsonl'))
    else:source=folder
    commit=next(r['result'] for r in agent if r.get('name')=='git_commit')
    assert git('rev-parse',commit+'^').decode().strip()==note['base']
    assert git('show',commit+':dev-log/'+f.name)==f.read_bytes()
    files={n:git('show',note['base']+':product/'+n).decode('utf8') for n in note['artifacts']}
    for r in model:
        sse=(source/r['output_sse']).read_bytes().decode('utf8')
        chunks=[json.loads(x[6:]) for x in sse.splitlines() if x.startswith('data: {')]
        assert r['complete'] and '[DONE]' in sse and {c['id'] for c in chunks}=={r['request_id']}
        assert any(x.get('usage')==r['usage'] for x in chunks)
        write=next((x for x in agent if x.get('name')=='write_file' and x['step']==r['step'] and x['exit_code']==0),None)
        if write:
            text=''.join(choice['delta'].get('content') or '' for c in chunks for choice in c['choices'])
            reply=json.loads(text)
            if note['module'] in ('M15','M16','M17','M18','M19'):
                files={n:git('show',note['base']+':product/'+n).decode('utf8') for n in note['artifacts']}
                spec=json.loads(git('show',note['base']+':tasks/'+note['module']+'.json'))
                if agent[0]['type'] in ('source_css','source_patch','source_field'):
                    src=external/agent[0]['source']
                    event=next(e for e in lines(src/'agent.jsonl') if e['type']=='llm' and e['request_id']==agent[0]['request'])
                    assert event['complete'] and any(e['request_id']==event['request_id'] for e in lines(src/'serving.jsonl'))
                    saved=(src/event['output_sse']).read_bytes()
                    assert sha(saved)==agent[0]['sha256'] and b'[DONE]' in saved
                    chain=[json.loads(z[6:]) for z in saved.splitlines() if z.startswith(b'data: {')]
                    assert {z['id'] for z in chain}=={event['request_id']}
                    body=''.join(k['delta'].get('content') or '' for z in chain for k in z['choices'])
                    if agent[0]['type']=='source_field':
                        assert body.lstrip().startswith('{"interaction":')
                        recovered,_=json.JSONDecoder().raw_decode(body.split(':',1)[1].lstrip())
                        reply['interaction']=recovered+'\n'+reply['interaction']
                        reply['plan']=write['args']['plan']
                    else:
                        first=json.loads(body)
                        for field in reply:first[field]+='\n'+reply[field]
                        reply=first
                assert reply['plan']==write['args']['plan']
                assert len(spec)==len(write['args']['edits'])
                for (key,(name,start,end)),edit in zip(spec.items(),write['args']['edits']):
                    assert edit['file']==name and edit['text']==reply[key]
                    assert edit['op']==('replace' if start else 'append')
                    part=files[name]
                    pos=part.index(start)
                    stop=part.index(end,pos+len(start)) if end else pos+len(start)
                    assert edit['find']==part[pos:stop]
            else:
                assert reply==write['args']
            for edit in write['args']['edits']:
                n=edit['file']
                if edit['op']=='append': files[n]+='\n'+edit['text']+'\n'
                else:
                    assert files[n].count(edit['find'])==1
                    files[n]=files[n].replace(edit['find'],edit['text'],1)
    for n,h in note['artifacts'].items():
        assert sha(files[n].encode())==sha(git('show',commit+':product/'+n))==h,n
    assert model[-1]['request_id']==note['request'] and agent[-1]['status']=='passed'
    for name,h in note['tests'].items():
        b=(folder/str(model[-1]['step'])/name/'report.json').read_bytes()
        assert sha(b)==h and json.loads(b)['passed']
    print(f.stem,len(model),note['request'],commit,'OK')
