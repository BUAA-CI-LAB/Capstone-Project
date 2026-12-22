"""Check imported Git trees against their manifest without changing Git state."""
import hashlib,json,subprocess as sp
from pathlib import Path
root=Path(__file__).resolve().parents[1]
def git(*a):return sp.check_output(['git','-C',str(root),*a])
log=git('log','--reverse','--format=%H %s','--grep=^archive/import-').decode().splitlines()
assert len(log)==31
n=0
for r,line in enumerate(log,1):
    commit,subject=line.split(' ',1)
    assert subject.startswith(f'archive/import-{r:02} ')
    info=json.loads(git('show',f'{commit}:archive/round-{r:02}.json'))
    assert info['round']==r
    paths=git('ls-tree','--name-only',commit+':product').decode().splitlines()
    for name in ['index.html','main.js','style.css']:
        if name not in info['spark_files']:
            assert name not in paths
            continue
        assert hashlib.sha256(git('show',commit+':product/'+name)).hexdigest()==info['spark_files'][name]
        n+=1
    print(r,info['module'],commit,info['passed'])
print('verified',len(log),'imports,',n,'files')