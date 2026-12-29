"""Repeat the two independent judges, verify artifact integrity. Never modify a task directory."""
import sys,json,subprocess,os,hashlib,email,email.policy
from pathlib import Path
from tempfile import TemporaryDirectory
tag=sys.argv[1]
base=Path('private')/tag
AW=Path(os.environ.get('ROOT_AW','../official-20261211')).resolve()
root=Path(os.environ.get('APPWORLD_ROOT',AW/'appworld-official-data'))
lite=Path(os.environ.get('LITE','../odyssey-1220/pkg/odyssey-lite')).resolve()
def read(p):return json.loads(p.read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
for name,h in read(base/'course.json').items():assert sha(lite/name)==h
with TemporaryDirectory() as temp:
 temp=Path(temp)
 subprocess.run([sys.executable,lite/'prepare.py','--workspace',temp/'ref'],check=True,stdout=subprocess.DEVNULL)
 for cache in sys.argv[2:] or ['off','on']:
    d=base/(tag+'-'+cache);work=d/'workspace'
    for f in (temp/'ref').rglob('*.json'):
        if f.name in ('task.json','chat_history.json'):assert sha(f)==sha(work/f.relative_to(temp/'ref'))
    for f in work.rglob('*.eml'):
        msg=email.message_from_bytes(f.read_bytes(),policy=email.policy.default)
        for part in msg.iter_attachments():assert part.get_payload(decode=True)==(f.parents[2]/'data'/part.get_filename()).read_bytes()
    subprocess.run([sys.executable,lite/'judge.py','--workspace',work,'--output',temp/'repeat.json'],check=True,stdout=subprocess.DEVNULL)
    assert read(temp/'repeat.json')==read(d/'results.json')
    subprocess.run([AW/'appworld-venv/bin/appworld','evaluate',d.name,'cobza_course_five','--root',root],check=True,stdout=subprocess.DEVNULL)
    aw=read(root/'experiments/outputs'/d.name/'evaluations/cobza_course_five.json')['individual']
    final={r['id']:r['passed'] for r in read(temp/'repeat.json')['results']}
    final.update({k:v['success'] for k,v in aw.items()})
    assert final==read(d/'official.json')
    print(cache,'verified',sum(final.values()),len(final))
