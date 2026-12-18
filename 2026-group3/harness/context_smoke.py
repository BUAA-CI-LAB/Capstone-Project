"""Check source-memory construction and /tokenize; does not generate product."""
import argparse
import json
import os
from pathlib import Path
import shutil
import time

from .client import ModelClient
from .coding_tools import CodingTools, REPO
from .run_d01 import request_messages
from .trace import Trace
from .stages import STAGES, stage_spec
from .source_policy import source_selection


def inspect_product(product, trace, stage):
    if not product.is_dir():
        raise ValueError('正式product不存在，先核对项目目录')
    tools = CodingTools(trace.root / 'workspace/product', trace, stage=stage)
    shutil.copytree(product, tools.root, dirs_exist_ok=True)
    selection = source_selection(stage, tools.hashes())
    trace.event('source_selection', **selection)
    for path in selection['selected_paths']:
        start = 1
        while True:
            observed = tools.call('read_file', {'path': path, 'start_line': start}, 10, origin='harness')
            if observed.get('error'):
                raise ValueError(observed['error'])
            next_line = observed['next_start_line']
            if next_line is None:
                break
            if next_line <= start:
                raise ValueError('读取未前进')
            start = next_line
    return tools


def inspect_stage(repo, trace, stage, resume_run=None):
    if resume_run:
        from .finalize_d01 import source_workspace
        origin, _, hashes, _ = source_workspace(repo, resume_run, trace, stage=stage)
        tools = inspect_product(origin / 'workspace/product', trace, stage)
        if tools.hashes() != hashes:
            raise ValueError('来源工作区在预检复制期间变化，停止')
        trace.event('preflight_source', stage=stage, resume_source_run=resume_run,
                    path=str(origin / 'workspace/product'), product_hashes=hashes)
        return tools
    return inspect_product(repo / 'product', trace, stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:8103/v1')
    parser.add_argument('--model', default='group3-desktop-fp8')
    parser.add_argument('--stage', choices=tuple(STAGES), default='window-controls')
    parser.add_argument('--resume-run', help='只读预检同阶段来源工作区，包含上轮已生成但未发布的文件')
    args = parser.parse_args()
    if args.resume_run and args.stage == 'smoke':
        parser.error('当前续修入口不支持smoke')
    trace = Trace(REPO / 'traces/context-smoke')
    print('Trace:', trace.root, flush=True)
    started = time.monotonic()
    result = {'task': 'source-context-preflight', 'status': 'error', 'run_id': trace.run_id,
              'llm_calls': 0, 'note': '只读源码及token预检，不生成或发布网页，不是功能验收。'}
    try:
        tools = inspect_stage(REPO, trace, args.stage, args.resume_run)
        result['resume_source_run'] = args.resume_run
        filename = stage_spec(args.stage).task_file
        task = (REPO / 'tasks' / filename).read_text(encoding='utf-8')
        messages = request_messages(task, '基于现有源码增量开发，完成后验收。', tools, [], trace)
        declarations = tools.available_tools()
        client = ModelClient(args.base_url, args.model, trace, os.environ.get('DESKTOP_API_KEY', 'EMPTY'), timeout=30)
        client.check_context({'model': args.model, 'messages': messages, 'tools': declarations,
                              'max_tokens': 1536, 'chat_template_kwargs': {'enable_thinking': False}}, 1)
        tokenized = next(e for e in reversed(trace.events) if e['kind'] == 'tokenize_result')
        result.update(status='context_preflight_pass', source_files=len(tools.sources()),
                      source_paths=[source['path'] for source in tools.sources()],
                      not_preloaded_paths=source_selection(args.stage, tools.hashes())['not_preloaded_paths'],
                      available_tools=[t['function']['name'] for t in declarations],
                      prompt_tokens=tokenized['prompt_tokens'], max_model_len=tokenized['max_model_len'],
                      output_reserve=1536, template_safety_margin=512, tokenize_calls=client.tokenize_calls)
    except Exception as exc:
        result['stop_reason'] = f'{type(exc).__name__}: {exc}'
    result['latency_s'] = time.monotonic() - started
    trace.summary(result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['status'] == 'context_preflight_pass' else 1


if __name__ == '__main__':
    raise SystemExit(main())
