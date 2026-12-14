"""Two model requests and a real read-only tool call; no desktop code generation."""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from .client import ModelClient
from .trace import Trace

PROJECT = Path(__file__).resolve().parents[1]
TOOL = {
    'type': 'function',
    'function': {
        'name': 'list_files',
        'description': '只读列出本项目product目录的直接子项。不会创建、修改或删除文件。',
        'parameters': {'type': 'object', 'properties': {'path': {'type': 'string', 'enum': ['.']}},
                       'required': ['path'], 'additionalProperties': False},
    },
}


def list_files(root, arguments):
    if not isinstance(arguments, dict) or set(arguments) != {'path'} or arguments['path'] != '.':
        raise ValueError('this smoke test permits only list_files(path=".")')
    root = Path(root).resolve(strict=True)
    # Do not follow symlinks or recurse; this test needs only direct names.
    entries = sorted(root.iterdir(), key=lambda p: p.name)
    return {'path': '.', 'total_entries': len(entries), 'shown_entries': min(len(entries), 200),
            'entries': [{'name': p.name, 'type': 'symlink' if p.is_symlink() else 'directory' if p.is_dir() else 'file'}
                        for p in entries[:200]], 'truncated': len(entries) > 200}


def exercise(client, trace, product):
    messages = [
        {'role': 'system', 'content': '你正在进行工具协议测试。先调用list_files查询product目录，然后只根据真实工具结果用中文简短说明子项数量和名称。不要生成代码，不要声称你创建了文件。'},
        {'role': 'user', 'content': '请检查product目录当前有哪些直接子项。'},
    ]
    first = client.chat(messages, tools=[TOOL],
                        tool_choice={'type': 'function', 'function': {'name': 'list_files'}})
    choice = first['choices'][0]
    if choice.get('finish_reason') == 'length':
        raise ValueError('first response was truncated')
    message = choice['message']
    calls = message.get('tool_calls') or []
    if len(calls) != 1 or calls[0].get('type') != 'function':
        raise ValueError('expected exactly one native function call; inspect llm-001.response.body')
    call = calls[0]
    if call.get('function', {}).get('name') != 'list_files' or not call.get('id'):
        raise ValueError('unexpected tool name or missing call id')
    started = time.monotonic()
    raw_args = call['function'].get('arguments', '')
    trace.event('tool_start', step=1, name='list_files', tool_call_id=call['id'], raw_arguments=raw_args)
    try:
        arguments = json.loads(raw_args)
        result = list_files(product, arguments)
    except (ValueError, TypeError, OSError) as exc:
        trace.event('tool', step=1, name='list_files', tool_call_id=call['id'], status='error',
                    error=str(exc), duration_s=time.monotonic() - started, files_changed=[])
        raise
    trace.event('tool', step=1, name='list_files', tool_call_id=call['id'], status='ok',
                arguments=arguments, result=result, duration_s=time.monotonic() - started, files_changed=[])
    # Only retain valid assistant/tool message fields in the second request.
    messages.append({'role': 'assistant', 'content': message.get('content'), 'tool_calls': calls})
    messages.append({'role': 'tool', 'tool_call_id': call['id'], 'content': json.dumps(result, ensure_ascii=False)})
    final = client.chat(messages)
    choice = final['choices'][0]
    answer = choice['message'].get('content')
    if choice.get('finish_reason') != 'stop' or choice['message'].get('tool_calls') or not isinstance(answer, str) or not answer.strip():
        raise ValueError('expected a nonempty, normally finished final answer')
    return {'answer': answer, 'tool_result': result, 'checks': {
        'native_tool_call': True, 'tool_executed': True, 'final_answer_not_truncated': True},
        'needs_manual_review': True}


def git_revision():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=PROJECT,
                              capture_output=True, text=True, timeout=5, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default=os.environ.get('DESKTOP_BASE_URL', 'http://127.0.0.1:8103/v1'))
    parser.add_argument('--model', default=os.environ.get('DESKTOP_MODEL', 'group3-desktop-fp8'))
    parser.add_argument('--timeout', type=float, default=180)
    parser.add_argument('--output', type=Path, default=PROJECT / 'traces' / 'smoke')
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error('--timeout must be positive')
    trace = Trace(args.output)
    started = time.monotonic()
    client = ModelClient(args.base_url, args.model, trace,
                         os.environ.get('DESKTOP_API_KEY', 'EMPTY'), args.timeout)
    trace.event('run_started', task='tool-protocol-smoke', module='bootstrap',
                code_commit=git_revision(), model=args.model, base_url=args.base_url,
                limits={'llm_calls': 2, 'tool_calls': 1, 'per_request_timeout_s': args.timeout})
    print('Trace:', trace.root, flush=True)
    summary = {'run_id': trace.run_id, 'task': 'tool-protocol-smoke', 'status': 'error'}
    try:
        product = PROJECT / 'product'
        product.mkdir(exist_ok=True)
        client.snapshot_metrics('before')
        summary.update(exercise(client, trace, product))
        summary['status'] = 'protocol_pass'
    except KeyboardInterrupt:
        summary['stop_reason'] = 'user_interrupted'
    except Exception as exc:
        summary['stop_reason'] = f'{type(exc).__name__}: {exc}'
    finally:
        client.snapshot_metrics('after')
        summary.update(llm_calls=client.calls,
                       tool_calls=sum(e['kind'] == 'tool' for e in trace.events),
                       total_tokens=client.total_tokens(), latency_s=time.monotonic() - started,
                       ttft_s=None, tpot_s=None,
                       note='Protocol smoke only; non-streaming latency includes snapshot overhead. Not a desktop acceptance or official benchmark score.')
        trace.event('run_finished', status=summary['status'], stop_reason=summary.get('stop_reason'))
        trace.summary(summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0 if summary['status'] == 'protocol_pass' else 1


if __name__ == '__main__':
    raise SystemExit(main())
