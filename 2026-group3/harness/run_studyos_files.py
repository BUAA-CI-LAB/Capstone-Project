"""Run the three S03 tasks in order, stopping on the first failure."""
import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

from .coding_tools import REPO

ORDER = ('file-move', 'file-text', 'file-media')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', choices=ORDER, default=ORDER[0])
    parser.add_argument('--only', action='store_true', help='只运行选定阶段')
    args = parser.parse_args()
    with urlopen('http://127.0.0.1:8103/v1/models', timeout=10) as response:
        if 'group3-desktop-fp8' not in [m['id'] for m in json.load(response)['data']]:
            raise SystemExit('请检查本组 8103 模型名称')
    folder = REPO / 'traces' / 'console'
    folder.mkdir(parents=True, exist_ok=True)
    stages = (args.start,) if args.only else ORDER[ORDER.index(args.start):]
    for stage in stages:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
        log = folder / f's03-{stage}-{stamp}.log'
        print('正在运行', stage, '日志', log, flush=True)
        command = [sys.executable, '-u', '-m', 'harness.run_task', '--stage', stage,
                   '--request-timeout', '600', '--max-output-tokens', '1536',
                   '--max-calls', '20', '--max-tools', '50', '--max-seconds', '3600']
        with log.open('x', encoding='utf-8') as stream, subprocess.Popen(
                command, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', errors='replace') as child:
            for line in child.stdout:
                print(line, end='', flush=True)
                stream.write(line)
                stream.flush()
            if child.wait():
                print('本阶段未通过，已停止后续任务。请保留 Trace 和日志。')
                return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
