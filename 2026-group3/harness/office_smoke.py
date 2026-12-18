"""Two streamed requests with an actual read-only tool, on synthetic data only."""
import argparse
import json
import os
from pathlib import Path
from uuid import uuid4

from .coding_tools import REPO
from .office_history import History
from .office_tools import OfficeTools, OFFICE_TOOLS
from .stream_client import StreamModelClient
from .trace import Trace


def exercise(client, trace):
    task = trace.root / 'fixture'
    (task / 'testbed/data').mkdir(parents=True)
    (task / 'chat_history.json').write_text('[]', encoding='utf-8')
    marker = 'OFFICE-' + uuid4().hex
    (task / 'testbed/data/check.txt').write_text(marker, encoding='utf-8')
    tools = OfficeTools(task, trace, History(task / 'chat_history.json'))
    declaration = next(tool for tool in OFFICE_TOOLS if tool['function']['name'] == 'read_document')
    messages = [{'role': 'user', 'content': 'Call read_document on data/check.txt with offset 0, then reply with its exact file content only.'}]
    response = client.chat(messages, tools=[declaration], tool_choice={'type': 'function', 'function': {'name': 'read_document'}}, max_tokens=256)
    choice = response['choices'][0]
    calls = choice['message'].get('tool_calls') or []
    if choice.get('finish_reason') == 'length' or len(calls) != 1:
        raise ValueError('expected one complete native read_document call')
    call = calls[0]
    arguments = json.loads(call['function']['arguments'])
    if call['function']['name'] != 'read_document' or arguments != {'path': 'data/check.txt', 'offset': 0}:
        raise ValueError('smoke tool arguments mismatch')
    observed = tools.call('read_document', arguments)
    messages.extend([choice['message'], {'role': 'tool', 'tool_call_id': call['id'], 'content': json.dumps(observed, ensure_ascii=False)}])
    final = client.chat(messages, max_tokens=128)
    answer = final['choices'][0]
    if answer.get('finish_reason') != 'stop' or (answer['message'].get('content') or '').strip() != marker:
        raise ValueError('final answer did not faithfully repeat actual tool content')
    return {'status': 'protocol_pass', 'llm_calls': client.calls, 'tool_calls': tools.calls,
            'total_tokens': client.total_tokens(), 'model_request_metrics': client.timings,
            'note': 'Synthetic protocol smoke only; not an Odyssey task or official score.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:8103/v1')
    parser.add_argument('--model', default='group3-desktop-fp8')
    args = parser.parse_args()
    trace = Trace(REPO / 'traces/office-protocol-smoke')
    print('Trace:', trace.root, flush=True)
    client = StreamModelClient(args.base_url, args.model, trace, os.environ.get('DESKTOP_API_KEY', 'EMPTY'), timeout=600)
    client.context_preflight = True
    try:
        result = exercise(client, trace)
    except Exception as exc:
        result = {'status': 'error', 'stop_reason': f'{type(exc).__name__}: {exc}', 'llm_calls': client.calls}
    trace.summary(result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['status'] == 'protocol_pass' else 1


if __name__ == '__main__':
    raise SystemExit(main())
