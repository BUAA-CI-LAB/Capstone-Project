"""Download a pinned official kit and invoke its preparer; never overwrite a run."""
import argparse
import hashlib
from importlib.metadata import version, PackageNotFoundError
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile
from urllib.parse import quote
from urllib.request import urlopen

from harness.coding_tools import REPO


def dependencies():
    packages = {}
    for name in ('openpyxl', 'python-docx', 'pypdf'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return packages


def blob_sha(data):
    return hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()


def download(kit, manifest):
    kit = Path(kit).resolve()
    if kit.is_symlink():
        raise ValueError('kit may not be symlinked')
    kit.mkdir(parents=True, exist_ok=True)
    for source in manifest['files']:
        relative = PurePosixPath(source['path'])
        if relative.is_absolute() or '..' in relative.parts or '\\' in source['path']:
            raise ValueError('invalid official source path')
        target = kit.joinpath(*relative.parts).resolve()
        if not target.is_relative_to(kit):
            raise ValueError('kit path escape')
        if target.exists():
            if not target.is_file() or blob_sha(target.read_bytes()) != source['sha']:
                raise ValueError('existing kit file differs: ' + source['path'])
            continue
        url = ('https://raw.githubusercontent.com/' + manifest['repository'] + '/' + manifest['revision'] + '/'
               + quote(manifest['prefix'] + '/' + source['path'], safe='/'))
        print('下载课程文件：', source['path'], flush=True)
        with urlopen(url, timeout=90) as response:
            data = response.read(30 * 1024 * 1024)
        if len(data) != source['size'] or blob_sha(data) != source['sha']:
            raise ValueError('official blob verification failed: ' + source['path'])
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(data)
            os.replace(temporary, target)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
    return kit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path)
    parser.add_argument('--kit-dir', type=Path, default=REPO / 'vendor/odyssey-lite')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    installed = dependencies()
    print(json.dumps({'python': sys.version, 'packages': installed}, ensure_ascii=False, indent=2))
    if not all(installed.values()):
        print('缺少办公依赖，请先执行 python -m pip install -r requirements-office.txt')
        return 1
    if args.check:
        return 0
    if args.workspace is None:
        parser.error('--workspace is required unless --check is used')
    workspace = args.workspace.resolve()
    allowed = (REPO / 'runs').resolve()
    if not workspace.is_relative_to(allowed) or workspace == allowed or workspace.parent == allowed:
        parser.error('use runs/<new-label>/workspaces')
    if workspace.parent.exists():
        raise ValueError('run label already exists; use a new label, never overwrite/reuse')
    manifest = json.loads((REPO / 'config/odyssey_sources.json').read_text(encoding='utf-8'))
    kit = download(args.kit_dir, manifest)
    workspace.parent.mkdir(parents=True, exist_ok=False)
    result = subprocess.run([sys.executable, str(kit / 'prepare.py'), '--workspace', str(workspace)],
                            cwd=kit, capture_output=True, text=True, encoding='utf-8', timeout=120)
    (workspace.parent / 'prepare.stdout.txt').write_text(result.stdout, encoding='utf-8')
    (workspace.parent / 'prepare.stderr.txt').write_text(result.stderr, encoding='utf-8')
    (workspace.parent / 'kit-version.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(result.stdout)
    if result.returncode:
        print(result.stderr)
        return result.returncode
    print('准备完成：', workspace, '；判定配置留在kit中，不提供给Agent。')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
