"""Run one local visual audit after functional acceptance. No writes to product."""
from pathlib import Path
import json, datetime, sys, asyncio, time, base64, hashlib, httpx, subprocess as sp
from run_module_css import Trace, RecordedTransport, ModelClient
repo=Path(__file__).resolve().parents[1]
evidence=repo.parent/'evidence'
note=json.loads(next((repo/'dev-log').glob('M19-*.json')).read_bytes())
folder=evidence/note['run']
step=next(r['step'] for r in map(json.loads,(folder/'agent.jsonl').read_bytes().splitlines()) if r.get('request_id')==note['request'])
pic=folder/str(step)/'meter'/'exploded-1440.png'
assert json.loads((pic.parent/'report.json').read_bytes())['passed']
endpoint='http://127.0.0.1:18371/v1'
async def run():
    start=time.monotonic()
    t=Trace(evidence/('V1-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S')),'V1')
    cli=ModelClient(endpoint,RecordedTransport(t))
    t.step=1
    status='error'
    def snapshot(tag):
        r=httpx.get(endpoint[:-3]+'/metrics',timeout=15,trust_env=False)
        r.raise_for_status()
        (t.directory/(tag+'.prom')).write_bytes(r.content)
    try:
        snapshot('before')
        monitor=sp.Popen(['ssh','-o','BatchMode=yes','spark','while true; do date -u +%FT%TZ; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | grep "^3601740,"; sleep 2; done'],stdout=(t.directory/'engine.log').open('xb'),stderr=sp.DEVNULL)
        raw=pic.read_bytes()
        t.record('agent',type='tool',name='read_screenshot',args=[pic.relative_to(evidence).as_posix()],result=hashlib.sha256(raw).hexdigest(),exit_code=0,duration_ms=round((time.monotonic()-start)*1000,2),files_changed=[])
        msg='只看这张网页截图，按图回答。主物体是什么？左右组件是否分离？文字或导航是否遮住主体？给一个可见依据，无法判断的说不确定。限70个汉字。'
        image='data:image/png;base64,'+base64.b64encode(raw).decode()
        messages=[dict(role='user',content=[dict(type='image_url',image_url=dict(url=image)),dict(type='text',text=msg)])]
        r=await asyncio.wait_for(cli.complete('Qwen3.8-27B',messages,None,130,enable_thinking=False),timeout=260)
        t.record('agent',type='assessment',answer=r.content,finish_reason=r.finish_reason)
        status='response'
        print(r.content[:230])
    except Exception as ex:
        print(type(ex).__name__,str(ex)[:190])
        t.record('agent',type='error',reason=str(ex)[:240])
    finally:
        t.record('agent',type='run_end',status=status,duration_s=time.monotonic()-start)
        await cli.close()
        if 'monitor' in locals():monitor.terminate();monitor.wait(5)
        snapshot('after')
if __name__=='__main__':asyncio.run(run())
