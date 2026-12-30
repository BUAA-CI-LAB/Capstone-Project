"""Run, grade and export one fresh AppWorld batch from the AppWorld venv."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
from urllib.request import urlopen

from harness.coding_tools import REPO
from .prepare_appworld import CONFIG
from .export_appworld import export


def logged(command, log):
    with subprocess.Popen(command, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding='utf-8', errors='replace') as process:
        for line in process.stdout:
            log.write(line)
            log.flush()
            print(line, end='', flush=True)
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)


def batch(stage, root, trial, profile='guarded'):
    if profile not in ('guarded', 'adaptive', 'documented'):
        raise ValueError('Unknown AppWorld profile')
    if stage not in ('dev', 'course') or not re.fullmatch(r'r[1-9][0-9]{0,3}', trial):
        raise ValueError('Use dev or course, and a fresh trial such as r1 or r2')
    dev = stage == 'dev'
    dataset = 'capstone_group3_devmix3' if dev else CONFIG['dataset']
    label = f'appworld-{profile}-' + ('dev-' if dev else '') + trial
    run = REPO/'runs'/label
    target = REPO/'runs'/(label+'-export')
    archive = REPO/(label+'-results.tar.gz')
    console = REPO/'traces/console'/(label+'.log')
    for path in (run, target, archive, console, root/'experiments/outputs'/label):
        if path.exists():
            raise FileExistsError(f'Preserving {path}. Inspect prior run or choose another --trial.')
    cli = shutil.which('appworld')
    if not cli:
        raise RuntimeError('Activate the appworld-capstone virtual environment first.')
    with urlopen('http://127.0.0.1:8103/v1/models', timeout=10) as response:
        if not any(m.get('id')=='group3-desktop-fp8' for m in json.load(response)['data']):
            raise RuntimeError('Expected group3-desktop-fp8 on local port 8103')
    console.parent.mkdir(parents=True, exist_ok=True)
    with console.open('x', encoding='utf-8') as log:
        calls, tools = ('64','96') if profile == 'documented' else ('48','72')
        logged([sys.executable,'-u','-m','harness.eval_appworld','--root',str(root),'--label',label,
                '--profile',profile,'--dataset','dev-mix' if dev else 'course','--dev-count','3',
                '--max-calls',calls,'--max-tools',tools,'--max-seconds','3600',
                '--request-timeout','600','--max-output-tokens','2048'], log)
        summary = json.loads((run/'summary.json').read_text(encoding='utf-8'))
        if (summary['dataset']!=dataset or summary['tasks_attempted']!=(3 if dev else len(CONFIG['task_ids']))
                or summary['status_counts'].get('interrupted')):
            raise RuntimeError('Incomplete run. Keep traces and check the console log before grading.')
        logged([cli,'evaluate',label,dataset,'--root',str(root)], log)
    score = export(root, label, target, repo=REPO)
    with tarfile.open(archive,'x:gz') as package:
        package.add(target, arcname='runs/'+target.name)
    print(f"Official {stage}: {score['passed']}/{score['total']}", flush=True)
    print('Return archive:', archive, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('dev','course'))
    parser.add_argument('--root', type=Path, default=Path.home()/'appworld-capstone')
    parser.add_argument('--trial', default='r1')
    parser.add_argument('--profile', choices=('guarded', 'adaptive', 'documented'), default='guarded')
    args = parser.parse_args()
    batch(args.stage, args.root.resolve(), args.trial, args.profile)
