"""Ask Cobza to repair the CSS of a measured M19 candidate. Reuse unchanged model output verbatim."""
from pathlib import Path
from types import SimpleNamespace
import asyncio,json,shutil,time,datetime,sys,httpx
import studio as s

async def refine(src):
    s.a=SimpleNamespace(module='M19',chrome=Path('C:/Program Files/Google/Chrome/Application/chrome.exe'),endpoint='http://127.0.0.1:18371/v1')
    assert not s.git('status','--porcelain')
    base=s.git('rev-parse','HEAD')
    rows=[json.loads(l) for l in (src/'agent.jsonl').read_bytes().splitlines()]
    assert any(r['type']=='context_base' and not s.git('diff','--name-only',r['commit'],base,'--','product','tasks/M19.json','tasks/M19.md') for r in rows)
    failed=next(r['reason'] for r in rows if r['type']=='repair')
    assert 'truncated' in failed
    source=next(r for r in rows if r['type']=='llm' and r['step']==1)
    raw=src/source['output_sse']
    text=''.join(c['delta'].get('content') or '' for l in raw.read_bytes().splitlines() if l.startswith(b'data: {') for c in json.loads(l[6:])['choices'])
    assert text.lstrip().startswith('{"interaction":')
    js,stop=json.JSONDecoder().raw_decode(text.split(':',1)[1].lstrip())
    assert js.rstrip().endswith('})();')
    spec=json.loads((s.root/'tasks/M19.json').read_bytes())
    s.trace=t=s.Trace(s.root.parent/'evidence'/('M19-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S')),'M19')
    t.record('agent',type='source_field',source=src.name,request=source['request_id'],sha256=s.digest(raw),failed=failed)
    s.deadline=time.monotonic()+1200
    cli=s.ModelClient(s.a.endpoint,s.RecordedTransport(t))
    cli.http.timeout=httpx.Timeout(900,connect=10)
    status='error'
    start=time.monotonic()
    count=0
    try:
        s.snapshot('before')
        import subprocess as sp
        monitor=sp.Popen(['ssh','-o','BatchMode=yes','spark', 'while true; do date -u +%FT%TZ; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | grep "^3601740,"; sleep 2; done'], stdout=(t.directory/'engine.log').open('xb'),stderr=sp.DEVNULL)
        for step in (1,2):
            t.step=step
            path=t.directory/str(step)
            path.mkdir()
            p=path/'product'
            shutil.copytree(s.root/'product',p)
            s.record('read_file',s.files,time.monotonic(),0,{n:s.digest(p/n) for n in s.files})
            msg='Your JS field was entirely generated, but the CSS field repeated and truncated. We retained the valid JS field only. Existing .progress-bar has a child .progress-handle and pointer events, keydown and scroll handlers, syncs aria-valuenow. Output two tiny append blocks only: interaction = new standalone JS IIFE that sets role slider, tabIndex 0 and Chinese aria-label 拆解进度 on .progress-bar; style = CSS for .progress-bar relative, touch-action none, overflow visible, pointer cursor; .progress-handle absolute 12px vermilion disc centered at top 50%, JS controls left by percentage, pointer-events none. .progress-bar::before absolute, inset -7px vertically and 0 horizontally for hit area. No extra selectors. No repeated declarations. Under 275 tokens. No more event handlers. Feedback '+failed
            print('fix',src.name,step,flush=True)
            r=await cli.complete('Qwen3.8-27B',[dict(role='system',content='You are Cobza. Return JS in interaction, CSS in style. Never use fences, URLs or imports.'),dict(role='user',content=msg)],None,525,enable_thinking=False,temperature=0,seed=1234,json_output={'type':'json_schema','json_schema':{'name':'fix','schema':{'type':'object','properties':{'interaction':{'type':'string'},'style':{'type':'string'}},'required':['interaction','style'],'additionalProperties':False}}})
            req=json.loads((t.directory/'agent.jsonl').read_bytes().splitlines()[-1])['request_id']
            count+=(r.usage or {}).get('completion_tokens',0)
            fix=json.loads(r.content)
            assert all(0<len(x)<1250 and not any(t in x for t in ('__site','@import','url(', 'addEventListener')) for x in fix.values())
            fix['interaction']=js+'\n'+fix['interaction']
            data={'plan':'Recover complete interaction field and regenerate styling', 'edits':[dict(file=val[0],op='append',find='',text=fix[key]) for key,val in spec.items()]}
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
        if 'monitor' in locals():monitor.terminate();monitor.wait(8)
if __name__=='__main__':
    asyncio.run(refine(s.root.parent/'evidence'/sys.argv[1]))
