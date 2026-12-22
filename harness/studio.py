"""Cobza Ploopy CLI: model edits, bounded checks, browser feedback and automatic commits."""
from pathlib import Path
import argparse,asyncio,json,os,time,subprocess as sp,sys,hashlib,shutil,datetime
import httpx
from run_module_css import Trace,RecordedTransport,ModelClient
root=Path(__file__).resolve().parents[1]
os.chdir(root)
files=['index.html','style.css','main.js']
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def git(*args):
    return sp.check_output(['git',*args],timeout=45).decode().strip()
def record(name,args,start,code,result,changes=None):
    trace.record('agent',type='tool',name=name,args=args,result=result,exit_code=code,
                 duration_ms=round((time.monotonic()-start)*1000,2),files_changed=changes or [])
def run(cmd,folder,limit,kind):
    t=time.monotonic()
    log=folder/(kind+'.log')
    try:
        with log.open('xb') as w:
            r=sp.run(cmd,stdout=w,stderr=sp.STDOUT,timeout=min(limit,max(1,deadline-t)),check=False)
        rc=r.returncode
    except sp.TimeoutExpired:rc=124
    msg=log.read_text(encoding='utf-8',errors='replace')[-1050:]
    record(kind,[str(x) for x in cmd],t,rc,msg)
    return rc,msg
def test(p,folder):
    # The shell receives one fixed syntax check; model text never becomes a shell command.
    t=time.monotonic()
    cmd=['cmd.exe','/d','/c','node --input-type=module --check < main.js'] if os.name=='nt' else ['sh','-c','node --input-type=module --check < main.js']
    c=sp.run(cmd,cwd=p,capture_output=True,timeout=18)
    info=c.stderr.decode(errors='replace')[:700]
    record('shell',cmd,t,c.returncode,info)
    if c.returncode:return info
    extra=[('verify_keys.py','keys',[])]
    for script,sub,opts in extra+[('measure.py','meter',['--mode',a.module]),('check-browser.py','browser',
        '--explode --guide --performance --camera-dock --part-details --chapter-sequence --chapter-cues --isolation --compact-viewports --picking'.split())]:
        cmd=[sys.executable,'-B','tools/'+script,'--product',p,'--chrome',a.chrome,'--output',folder/sub,*opts]
        rc,tail=run(cmd,folder,260,sub)
        report=folder/sub/'report.json'
        if not report.exists():return 'Browser test incomplete: '+tail
        d=json.loads(report.read_text('utf8'))
        if sub=='browser' and d['passed']:
            layouts=d['review']['layout']+d['review']['compact']
            if len(layouts)<6 or not all(v['passed'] and not v['legendVisible'] and
                0<=v['nav'][0]<v['nav'][2]<=v['width'] and
                0<=v['nav'][1]<v['nav'][3]<=v['height'] for v in layouts):
                return 'Dock, navigation bounds or hidden legend violated'
        if rc or not d['passed']:
            if sub=='keys':
                return str(d['errors'][:2])+str([x for x in d['steps'] if not x['passed']][:2])
            if sub=='meter':
                return json.dumps(dict(errors=d['errors'],views=[{k:v for k,v in v.items() if k not in ('draw_ms','raf_ms','renderer')} for v in d['views']]),ensure_ascii=False)[:1300]
            def failed(x):
                if isinstance(x,dict):
                    for k,v in x.items():
                        if k=='passed' and v is False:yield k
                        else:yield from failed(v)
                if isinstance(x,list):
                    for v in x:yield from failed(v)
            return str([v for v in d.get('review',{}).get('layout',[]) if not v['passed']])[:470]+' browser checks failed: '+str(list(failed(d))[:35])+' '+str(d.get('runtime_errors'))[:200]
    return ''
def snapshot(label):
    response=httpx.get(a.endpoint.removesuffix('/v1')+'/metrics',timeout=12,trust_env=False)
    response.raise_for_status()
    (trace.directory/(label+'.prom')).write_bytes(response.content)
def apply_edits(data,p):
    t=time.monotonic()
    texts={n:(p/n).read_bytes().decode('utf8') for n in files}
    changed=[]
    try:
        for e in data['edits']:
            n=e['file']
            if n not in files or (a.module not in ('M17','M18','M19') and n!='main.js'):raise ValueError('not allowed')
            if a.module=='M13' and any(s in e['text'] for s in ['__site','updateSection','stageProgresses','prefersReducedMotion','scrollTo(','init(']):
                raise ValueError('Use DOM only, via existing navigation links and aria-current.')
            old=texts[n]
            if e['op']=='append':texts[n]=old+'\n'+e['text']+'\n'
            elif e['op']=='replace' and e['find'] and old.count(e['find'])==1:
                texts[n]=old.replace(e['find'],e['text'],1)
            else:raise ValueError('Expected exactly one match in '+n+' for '+e['find'][:80])
            if len(texts[n])>35000 or any(x in e['text'].lower() for x in ['http://127.', 'https://','xmlhttprequest','fetch(','eval(','websocket(','document.cookie']):raise ValueError('Unexpected network or unsafe changes')
        for n in files:
            f=p/n
            if f.read_bytes()!=texts[n].encode():
                f.write_bytes(texts[n].encode())
                changed.append({'path':n,'sha256':digest(f)})
        if not changed:raise ValueError('no update')
        record('write_file',data,t,0,'written',changed)
        return ''
    except (KeyError,ValueError,TypeError) as e:
        record('write_file',data,t,1,str(e),changed)
        return str(e)
def accept(p,folder,base,req):
    assert git('rev-parse','HEAD')==base
    assert not git('status','--porcelain','--','product')
    assert not git('diff','--cached','--name-only')
    t=time.monotonic()
    backup=root.parent/'TMP'/trace.directory.name
    backup.mkdir(parents=True)
    for n in files:
        f=root/'product'/n
        if digest(p/n)!=digest(f):
            shutil.copy2(f,backup/n)
            shutil.copy2(p/n,f)
    summary={'module':a.module,'base':base,'run':trace.directory.name,'request':req,
             'artifacts':{n:digest(p/n) for n in files},
             'tests':{s:digest(folder/s/'report.json') for s in (['meter','browser'] if a.module=='M12' else ['keys','meter','browser'])}}
    if a.module in ('M18','M19'):
        summary['brief']='tasks/'+a.module+'.md'
        summary['prompt_sha256']=digest(root/summary['brief'])
        summary['recorded_at']=datetime.datetime.now().astimezone().isoformat()
    note=Path('dev-log')/(trace.directory.name+'.json')
    note.write_text(json.dumps(summary,indent=2),encoding='utf8')
    git('add','--','product',str(note))
    git('-c','user.name=Cobza Harness','-c','user.email=agent@cobza.invalid','commit','-qm',
        'Cobza '+a.module+' | '+trace.directory.name+' | '+req,'--','product',str(note))
    h=git('rev-parse','HEAD')
    record('git_commit',summary,t,0,h)
    return h
async def main():
    if git('status','--porcelain','--','product'):raise RuntimeError('dirty product')
    if a.module=='M19':assert list((root/'dev-log').glob('M18-*.json'))
    base=git('rev-parse','HEAD')
    brief=(root/'tasks'/(a.module+'.md')).read_text(encoding='utf-8')
    cli=ModelClient(a.endpoint,RecordedTransport(trace))
    cli.http.timeout=httpx.Timeout(1800,connect=10)
    status='error'
    count=0
    prev=root/'product'
    feedback=''
    ready=a.module in ('M18','M19')
    try:
        snapshot('before')
        if a.module in ('M18','M19'):
            print('Sampling group engine',flush=True)
            monitor=sp.Popen(['ssh','-o','BatchMode=yes','spark', 'while true; do date -u +%FT%TZ; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | grep "^3601740,"; sleep 2; done'], stdout=(trace.directory/'engine.log').open('xb'),stderr=sp.DEVNULL)
        else:monitor=None
        trace.record('agent',type='context_base',commit=base)
        spec=json.loads((root/'tasks'/(a.module+'.json')).read_text(encoding='utf8'))
        keys=list(spec)+['plan']
        schema={'type':'object','properties':{k:{'type':'string'} for k in keys},'required':keys,'additionalProperties':False}
        for i in range(1,4):
            trace.step=i
            folder=trace.directory/str(i)
            folder.mkdir()
            p=folder/'product'
            shutil.copytree(prev,p)
            t=time.monotonic()
            parts={n:(p/n).read_bytes().decode() for n in files}
            record('read_file',files,t,0,dict((n,digest(p/n)) for n in files))
            blocks={}
            for field,(file,first,last) in spec.items():
                body=parts[file]
                if not first:
                    blocks[field]=''
                    continue
                startat=body.index(first)
                endat=body.index(last,startat+len(first)) if last else startat+len(first)
                blocks[field]=body[startat:endat]
            excerpt=parts['main.js']
            if a.module=='M15':excerpt=excerpt[excerpt.index('function updateScroll'):excerpt.index('function applyScrollCamera')]
            if a.module=='M16':excerpt=excerpt[excerpt.index('function applyScrollCamera'):excerpt.index('function resize()')]
            if a.module in ('M17','M18'):excerpt=parts['index.html']+'\n'+parts['style.css']
            if a.module=='M19':excerpt=parts['index.html'][-1560:]+'\n'+parts['main.js'][-1850:]+'\n'+parts['style.css'][:700]+'\n'+parts['style.css'][-2150:]
            messages=[{'role':'system','content':'You are Cobza. Write concise production code to replace each numbered or named block. An empty block means append to that file. Supply only the replacement text as JSON field, no fences. Give a five word plan. Never edit diagnostics, tests, networking, use imports or external resources.'},
                      {'role':'user','content':brief+'\n'+feedback+'\nFile context:\n'+excerpt+'\nReplace exactly these blocks, keep all surrounding code unchanged:\n'+json.dumps(blocks,ensure_ascii=False)}]
            print('model',i,datetime.datetime.now(),flush=True)
            answer=await asyncio.wait_for(cli.complete('Qwen3.8-27B',messages,None,min(1500,4000-count),enable_thinking=False,
                temperature=0,seed=1234,json_output={'type':'json_schema','json_schema':{'name':'update','schema':schema}}),max(1,deadline-time.monotonic()))
            req=json.loads((trace.directory/'agent.jsonl').read_text('utf8').splitlines()[-1])['request_id']
            count+=(answer.usage or {}).get('completion_tokens',0)
            print('response',req,answer.finish_reason,count,flush=True)
            if not req:raise RuntimeError('missing request id')
            try:
                response=json.loads(answer.content)
                data={'plan':response['plan'],'edits':[dict(file=spec[k][0],op='replace' if v else 'append',find=v,text=response[k]) for k,v in blocks.items()]}
                trace.record('agent',type='blocks',values=blocks)
                trace.record('agent',type='plan',text=data['plan'])
                failure=apply_edits(data,p) if ready or a.module=='M15' else ''
            except (ValueError,KeyError):failure='Malformed or truncated response. Return fewer than 950 tokens, compact edits.'
            if not failure and a.module in ('M16','M17') and not ready:
                # Only evaluate on top of the approved predecessor. Validate every prompt slice again.
                prior='M15' if a.module=='M16' else 'M16'
                print('waiting for',prior,flush=True)
                while not list((root/'dev-log').glob(prior+'-*.json')) or git('status','--porcelain'):
                    if time.monotonic()>deadline:raise TimeoutError(prior)
                    await asyncio.sleep(3)
                base=git('rev-parse','HEAD')
                updated={n:(prev/n).read_bytes().decode() for n in files}
                current=updated['main.js']
                context=(current[current.index('function applyScrollCamera'):current.index('function resize()')]
                         if a.module=='M16' else updated['index.html']+'\n'+updated['style.css'])
                assert context==excerpt
                for n in files:shutil.copy2(prev/n,p/n)
                trace.record('agent',type='validated_context',commit=base,previous=prior)
                ready=True
                failure=apply_edits(data,p)
            if not failure:
                failure=test(p,folder)
            if not failure:
                h=accept(p,folder,base,req)
                print('passed',h,flush=True)
                status='passed'
                return
            print('feedback',failure[:350],flush=True)
            feedback='Browser or tool failure. Retry the complete edit from the original files. Fix:\n'+failure
            trace.record('agent',type='repair',reason=failure)
            if time.monotonic()>=deadline or count>=3900:break
        status='budget_or_test_limit'
        raise RuntimeError(status)
    except Exception as e:
        trace.record('agent',type='run_error',error=str(e)[:1350])
        raise
    finally:
        trace.record('agent',type='run_end',status=status,duration_s=time.monotonic()-start,output_tokens=count)
        await cli.close()
        snapshot('after')
        if 'monitor' in locals() and monitor is not None:monitor.terminate();monitor.wait(8)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('module',choices=['M15','M16','M17','M18','M19'])
    parser.add_argument('--endpoint',default='http://127.0.0.1:18371/v1')
    parser.add_argument('--chrome',type=Path,default=Path('C:/Program Files/Google/Chrome/Application/chrome.exe'))
    a=parser.parse_args()
    start=time.monotonic()
    deadline=start+3000
    trace=Trace(root.parent/'evidence'/(a.module+'-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S')),a.module)
    asyncio.run(main())
