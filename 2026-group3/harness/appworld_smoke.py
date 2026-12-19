"""Model-to-world protocol check using a development world and synthetic arithmetic."""
import argparse
import json
import os
from pathlib import Path
import secrets

from evaluation.prepare_appworld import check
from .appworld_agent import WorldProcess, TOOLS
from .coding_tools import REPO
from .stream_client import StreamModelClient
from .trace import Trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--base-url', default='http://127.0.0.1:8103/v1')
    parser.add_argument('--model', default='group3-desktop-fp8')
    args = parser.parse_args(); args.root=args.root.resolve()
    ready = check(args.root)
    trace = Trace(REPO / 'traces/appworld-smoke')
    print('Trace:', trace.root, flush=True)
    worker = None
    client = StreamModelClient(args.base_url,args.model,trace,os.environ.get('DESKTOP_API_KEY','EMPTY'),timeout=600)
    client.context_preflight = True
    tool_count=0
    try:
        worker=WorldProcess(args.root, 'smoke-'+trace.run_id, ready['dev_smoke_task_id'], trace, 5)
        if worker.receive(180)['status'] != 'ready': raise ValueError('world did not initialize')
        # An operator-only environment check, not a model-generated action on a course task.
        probe=worker.execute('print(apis.api_docs.show_app_descriptions())',130)
        trace.save_json('api-docs-probe.json',probe)
        if probe['status']!='ok' or not probe['output'].strip(): raise ValueError('API docs probe failed')
        number=secrets.randbelow(900000)+100000
        for step, prompt in enumerate((f'Use execute_python to assign x = {number} and print(x).',
                                       'The Python cell from the preceding request persists. Use execute_python to print(x + 7). Do not assign x again.'),1):
            response=client.chat([{'role':'user','content':prompt}],tools=[TOOLS[0]],
                tool_choice={'type':'function','function':{'name':'execute_python'}},max_tokens=256)
            choice=response['choices'][0]; calls=choice['message'].get('tool_calls') or []
            if choice['finish_reason']=='length' or len(calls)!=1 or calls[0]['function']['name']!='execute_python':
                raise ValueError('Expected one complete native execute_python tool call')
            code=json.loads(calls[0]['function']['arguments'])['code']
            # Only synthetic in-memory arithmetic is authorized by this smoke task.
            import ast
            tree=ast.parse(code)
            if any(isinstance(n,(ast.Attribute,ast.Import,ast.ImportFrom)) or (isinstance(n,ast.Call) and (not isinstance(n.func,ast.Name) or n.func.id!='print')) for n in ast.walk(tree)):
                raise ValueError('Smoke code must use only synthetic arithmetic and print')
            value=worker.execute(code,130); tool_count+=1
            trace.event('tool',name='execute_python',arguments={'code':code},result=value,origin='model')
            expected=number if step==1 else number+7
            if value['status']!='ok' or value['output'].strip()!=str(expected): raise ValueError('Stateful arithmetic check failed')
        result={'status':'protocol_pass','llm_calls':client.calls,'tool_calls':tool_count,'operator_probe_calls':1,
                'total_tokens':client.total_tokens(),'model_request_metrics':client.timings}
    except Exception as exc:
        result={'status':'error','stop_reason':f'{type(exc).__name__}: {exc}','llm_calls':client.calls,'tool_calls':tool_count}
    finally:
        if worker: worker.close()
    trace.summary(result); print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if result['status']=='protocol_pass' else 1


if __name__=='__main__':
    raise SystemExit(main())
