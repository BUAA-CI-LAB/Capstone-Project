"""Recheck and publish a recorded local-model workspace without new generation."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import time

from .coding_tools import CodingTools, REPO, replace_once
from .run_d01 import prepare_git, git, commit
from .trace import Trace
from .stages import STAGES, stage_spec, acceptance_timeout


def source_workspace(repo, run_id, trace, stage='two-windows', _visited=None):
    if stage not in STAGES or stage == 'smoke':
        raise ValueError('不支持的收尾阶段')
    if not re.fullmatch(r'[0-9]{8}T[0-9]{12}Z-[0-9a-f]{8}', run_id):
        raise ValueError('source-run必须是已有运行编号，不是路径')
    visited = set(_visited or ())
    if run_id in visited:
        raise ValueError('续修来源链存在循环')
    visited.add(run_id)
    spec = stage_spec(stage)
    parent = repo / 'traces' / spec.trace_dir
    origin = parent / run_id
    if not origin.resolve().is_relative_to(parent.resolve()) or origin.is_symlink():
        raise ValueError('来源运行超出约定目录')
    summary = json.loads((origin / 'summary.json').read_text(encoding='utf-8'))
    manifest = json.loads((origin / 'manifest.json').read_text(encoding='utf-8'))
    if summary.get('run_id') != run_id or summary.get('task') != spec.task_id or manifest.get('stage') != stage:
        raise ValueError('来源运行与所选阶段不符')
    initial = json.loads((origin / 'initial-product-hashes.json').read_text(encoding='utf-8'))
    if not isinstance(initial, dict):
        raise ValueError('缺少起始成品哈希')
    work = origin / 'workspace' / 'product'
    if not work.is_dir() or not work.resolve().is_relative_to(origin.resolve()):
        raise ValueError('缺少来源工作区或路径越界')
    tools = CodingTools(work, trace, stage=stage)
    workspace_initial_file = origin / 'workspace-initial-hashes.json'
    workspace_initial = json.loads(workspace_initial_file.read_text(encoding='utf-8')) if workspace_initial_file.is_file() else initial
    resumed_from = manifest.get('resume_source_run')
    if resumed_from:
        _, _, inherited, _ = source_workspace(repo, resumed_from, trace, stage=stage, _visited=visited)
        if workspace_initial != inherited:
            raise ValueError('续修工作区起始版本与来源运行不符')
    elif workspace_initial != initial:
        raise ValueError('非续修运行的工作区与正式起始版本不符')
    expected = dict(workspace_initial)
    texts = {}
    snapshot = origin / 'initial-workspace'
    if snapshot.exists():
        if snapshot.is_symlink() or not snapshot.resolve().is_relative_to(origin.resolve()):
            raise ValueError('初始源码快照路径越界')
        snapshot_tools = CodingTools(snapshot, trace, stage=stage)
        if snapshot_tools.hashes() != workspace_initial:
            raise ValueError('初始源码快照与记录的哈希不符')
        texts = {path: snapshot_tools.path(path).read_bytes().decode('utf-8') for path in workspace_initial}
    events = (origin / 'events.jsonl').read_text(encoding='utf-8')
    writes = 0
    for line in events.splitlines():
        e = json.loads(line)
        if e.get('kind') == 'tool' and e.get('name') in ('write_file', 'replace_text') and e.get('status') == 'ok':
            args = e['arguments']
            relative = tools.path(args['path']).relative_to(tools.root).as_posix()
            if e['name'] == 'replace_text':
                if relative not in texts or args['expected_sha256'] != expected.get(relative):
                    raise ValueError('局部替换缺少正确版本的前置源码')
                content = replace_once(texts[relative], args['old'], args['new'])
            else:
                content = args['content']
            digest = hashlib.sha256(content.encode('utf-8')).hexdigest()
            if digest != e['result']['sha256']:
                raise ValueError('原写入事件的内容与哈希不符')
            expected[relative] = digest
            texts[relative] = content
            writes += 1
    actual = tools.hashes()
    if (not writes and not resumed_from) or actual != expected:
        raise ValueError('工作区与原始写入记录不符，停止；请保留材料排查，不覆盖或伪造来源')
    return origin, initial, actual, summary


def run(repo, run_id, trace, stage='two-windows'):
    started = time.monotonic()
    result = {'task': stage_spec(stage).task_id + '-finalize', 'run_id': trace.run_id,
              'source_run': run_id, 'status': 'error', 'acceptance_passed': False,
              'published': False, 'needs_manual_review': True,
              'llm_calls': 0, 'total_tokens': 0, 'tool_calls': 0, 'check_runs': 0,
              'note': '人员触发的事后验收与发布，不调用模型；不改原Agent失败状态，不是性能实验。'}
    tools = None
    try:
        origin, initial, hashes, original_summary = source_workspace(repo, run_id, trace, stage=stage)
        base = repo / 'product'
        if not base.is_dir():
            raise ValueError('正式product缺失，请先核对原项目目录')
        base_hashes = CodingTools(base, trace).hashes()
        if base_hashes != initial and base_hashes != hashes:
            raise ValueError('正式product已不是来源运行的起始版本或同一成品，停止避免覆盖后续工作')
        if not set(base_hashes).issubset(hashes):
            raise ValueError('来源工作区缺少正式product文件，拒绝不完整发布')
        source_commit = prepare_git()
        trace.save_json('manifest.json', {'mode': 'assisted-finalization', 'source_run': run_id,
                        'stage': stage, 'original_status': original_summary['status'], 'source_commit': source_commit,
                        'source_product_hashes': hashes, 'previous_product_hashes': base_hashes})
        for name in ('summary.json', 'manifest.json', 'events.jsonl', 'initial-product-hashes.json'):
            shutil.copyfile(origin / name, trace.root / ('origin-' + name))
        for folder in ('harness', 'tasks', 'docs'):
            shutil.copytree(repo / folder, trace.root / 'source' / folder,
                            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        tools = CodingTools(trace.root / 'workspace' / 'product', trace, stage=stage)
        shutil.copytree(origin / 'workspace' / 'product', tools.root, dirs_exist_ok=True)
        if tools.hashes() != hashes:
            raise ValueError('复制期间来源工作区发生变化，停止')
        trace.event('acceptance_checkpoint', origin='harness', reason='人员触发的已有工作区事后验收', source_run=run_id)
        result['tool_calls'] = 1
        checked = tools.call('run_check', {}, timeout=acceptance_timeout(stage), origin='harness')
        if not tools.accepted():
            result['status'] = 'acceptance_failed'
            result['stop_reason'] = checked.get('error') or '验收未通过，不发布'
        else:
            result['acceptance_passed'] = True
            if CodingTools(base, trace).hashes() != base_hashes or git('diff', '--cached', '--quiet', check=False).returncode != 0:
                raise ValueError('验收期间正式product或Git暂存区被修改，停止发布')
            shutil.copytree(base, trace.root / 'previous-product')
            shutil.copytree(tools.root, base, dirs_exist_ok=True)
            if CodingTools(base, trace).hashes() != hashes:
                raise ValueError('发布后文件与验收版本不一致；旧成品备份已保留')
            result['published'] = True
            result['status'] = 'passed_uncommitted'
            git('add', '--', 'product')
            if git('diff', '--cached', '--quiet', check=False).returncode == 1:
                result['product_commit'] = commit('feat: finalize local-model ' + stage_spec(stage).task_id + ' from ' + run_id)
            else:
                result['product_commit'] = git('rev-parse', 'HEAD').stdout.strip()
            result['status'] = 'passed'
            trace.event('module_commit', origin='assisted-finalization', source_run=run_id,
                        commit=result['product_commit'], product_hashes=hashes)
    except Exception as exc:
        result['stop_reason'] = f'{type(exc).__name__}: {exc}'
    finally:
        result.update(latency_s=time.monotonic() - started, check_runs=tools.checks if tools else 0)
        trace.event('run_finished', status=result['status'], stop_reason=result.get('stop_reason'))
        trace.summary(result)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0 if result['status'] == 'passed' else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', required=True)
    parser.add_argument('--stage', choices=tuple(s for s in STAGES if s != 'smoke'), default='two-windows')
    args = parser.parse_args()
    trace = Trace(REPO / 'traces' / 'd01-finalize')
    print('Trace:', trace.root, flush=True)
    return run(REPO, args.source_run, trace, stage=args.stage)


if __name__ == '__main__':
    raise SystemExit(main())
