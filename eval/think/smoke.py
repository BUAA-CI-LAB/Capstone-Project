import asyncio,json,time
from settings import Session
from pathlib import Path
from run_module_css import Trace
async def smoke():
 t=Trace(Path('private')/('smoke'+str(time.time_ns())), 'test')
 c=Session(t); c.allowed=['finish']
 try:
  r=await c.generate([{'role':'user','content':'Return only a JSON tool call to finish with empty args.'}])
  print('thinking chars',len(r.reasoning),'content chars',len(r.content),'stop',r.finish_reason,flush=True)
  assert r.reasoning and json.loads(r.content)['tool']=='finish'
 finally:await c.close()
asyncio.run(smoke())
