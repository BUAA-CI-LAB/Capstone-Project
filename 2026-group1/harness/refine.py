"""Ask Cobza to repair the CSS of a measured M17 candidate. Reuse unchanged model output verbatim."""
from pathlib import Path
from types import SimpleNamespace
import asyncio,json,shutil,time,datetime,sys,httpx
import studio as s

async def refine(src):
    s.a=SimpleNamespace(module='M17',chrome=Path('C:/Program Files/Google/Chrome/Application/chrome.exe'),endpoint='http://127.0.0.1:18371/v1')
    assert not s.git('status','--porcelain')
    base=s.git('rev-parse','HEAD')
    rows=[json.loads(l) for l in (src/'agent.jsonl').read_bytes().splitlines()]
    assert any(r['type']=='validated_context' and not s.git('diff','--name-only',r['commit'],base,'--','product','tasks/M17.json','tasks/M17.md') for r in rows)
    report=json.loads((src/'1/browser/report.json').read_bytes())
    assert not report['passed']
    failed=[v for v in report['review']['layout'] if not v['passed']]
    assert failed
    source=next(r for r in rows if r['type']=='llm' and r['step']==1)
    raw=src/source['output_sse']
    response=json.loads(''.join(c['delta'].get('content') or '' for l in raw.read_bytes().splitlines() if l.startswith(b'data: {') for c in json.loads(l[6:])['choices']))
    prior=next(r['args'] for r in rows if r.get('name')=='write_file' and r['step']==1)
    spec=json.loads((s.root/'tasks/M17.json').read_bytes())
    assert [response[k] for k in spec]==[x['text'] for x in prior['edits']]
    s.trace=t=s.Trace(s.root.parent/'evidence'/('M17-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S')),'M17')
    t.record('agent',type='source_css',source=src.name,request=source['request_id'],sha256=s.digest(raw),failed=failed)
    s.deadline=time.monotonic()+1200
    cli=s.ModelClient(s.a.endpoint,s.RecordedTransport(t))
    cli.http.timeout=httpx.Timeout(900,connect=10)
    status='error'
    start=time.monotonic()
    count=0
    try:
        s.snapshot('before')
        for step in (1,2):
            t.step=step
            path=t.directory/str(step)
            path.mkdir()
            p=path/'product'
            shutil.copytree(s.root/'product',p)
            s.record('read_file',s.files,time.monotonic(),0,{n:s.digest(p/n) for n in s.files})
            msg='Only output extra CSS for the end of style.css. Browser at 3236px wide: left header and right navigation cross the canvas boundary. Only for widths >=1000px AND height >=650px, cap .hero left at min(3vw,48px) and .part-dock right at min(2vw,32px). Both need !important. No other changes. Under 75 tokens. Measured layout '+json.dumps(failed,ensure_ascii=False)
            print('fix',src.name,step,flush=True)
            r=await cli.complete('Qwen3.8-27B',[dict(role='system',content='You are Cobza. Use plain CSS inside field style. Never use fences, URLs or imports.'),dict(role='user',content=msg)],None,180,enable_thinking=False,temperature=0,seed=1234,json_output={'type':'json_schema','json_schema':{'name':'fix','schema':{'type':'object','properties':{'style':{'type':'string'}},'required':['style'],'additionalProperties':False}}})
            req=json.loads((t.directory/'agent.jsonl').read_bytes().splitlines()[-1])['request_id']
            count+=(r.usage or {}).get('completion_tokens',0)
            fix=json.loads(r.content)['style']
            assert fix and '@media' in fix and 'url(' not in fix.lower() and '@import' not in fix.lower()
            data=json.loads(json.dumps(prior))
            next(x for x in data['edits'] if x['file']=='style.css')['text']+='\n'+fix
            failure=s.apply_edits(data,p) or s.test(p,path)
            if not failure:
                print('passed',s.accept(p,path,base,req),flush=True)
                status='passed'
                return
            print('failed',failure[:300],flush=True)
            t.record('agent',type='repair',reason=failure)
    finally:
        t.record('agent',type='run_end',status=status,duration_s=time.monotonic()-start,output_tokens=count)
        await cli.close()
        s.snapshot('after')
if __name__=='__main__':
    asyncio.run(refine(s.root.parent/'evidence'/sys.argv[1]))
