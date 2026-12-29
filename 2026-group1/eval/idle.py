import json,time,socket,urllib.request
from pathlib import Path
def check():
    state=json.loads(Path('../watch27b/status.json').read_text())
    assert state['state']=='READY'
    with socket.socket() as sock:
        assert sock.connect_ex(('127.0.0.1',8188))!=0
    with urllib.request.urlopen('http://127.0.0.1:8000/metrics',timeout=8) as f:
        rows=f.read().decode().splitlines()
    def count(name):
        values=[float(v.split()[-1]) for v in rows if v.startswith('vllm:'+name+'{')]
        assert values
        return sum(values)
    if count('num_requests_running') or count('num_requests_waiting'):return None
    return state['pid'],count('generation_tokens_total')
for attempt in range(45):
    first=check()
    time.sleep(20)
    if first and first==check():break
else:raise SystemExit('service occupied')
