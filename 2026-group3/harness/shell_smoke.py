"""Model-driven shell protocol check in a new independent fixture workspace."""
import json
import os
import time
from .coding_tools import CodingTools, REPO, TOOLS
from .run_d01 import prepare_git
from .service_sampling import MetricsSampler
from .stream_client import StreamModelClient
from .trace import Trace


def main():
    commit=prepare_git()
    trace=Trace(REPO/'traces/shell-smoke')
    print('Trace:',trace.root,flush=True)
    client=StreamModelClient('http://127.0.0.1:8103/v1','group3-desktop-fp8',trace,
                             os.environ.get('DESKTOP_API_KEY','EMPTY'),timeout=180)
    tools=CodingTools(trace.root/'workspace/product',trace)
    trace.save_json('manifest.json',{'task':'shell-smoke','source_commit':commit,'model':client.model,
                                    'base_url':client.base_url,'note':'operator fixture, model chooses the read-only shell command'})
    result={'status':'error','model_completed':False}
    started=time.monotonic()
    sampler=None
    try:
        fixture=tools.call('write_file',{'path':'sample.txt','content':'alpha\nneedle\nomega\n'},5,origin='harness')
        if 'error' in fixture:
            raise RuntimeError('fixture creation failed')
        client.snapshot_metrics('before')
        sampler=MetricsSampler(client,trace.root/'metrics'); sampler.start()
        declaration=next(t for t in TOOLS if t['function']['name']=='run_shell')
        messages=[{'role':'system','content':'Use the shell utility to locate the line containing needle in sample.txt.'},
                  {'role':'user','content':'Use run_shell with grep needle sample.txt and report the real line number.'}]
        response=client.chat(messages,tools=[declaration],tool_choice={'type':'function','function':{'name':'run_shell'}},max_tokens=256)
        choice=response['choices'][0]
        calls=choice['message'].get('tool_calls') or []
        if choice.get('finish_reason')=='length' or len(calls)!=1 or calls[0]['function']['name']!='run_shell':
            raise ValueError('Expected one complete native run_shell call')
        observation=tools.call('run_shell',json.loads(calls[0]['function']['arguments']),15)
        passed=observation.get('exit_code')==0 and '2:needle' in observation.get('stdout','')
        result.update(status='protocol_pass' if passed else 'protocol_failed',tool_result=observation,
                      model_completed=passed)
    except Exception as exc:
        result['stop_reason']=f'{type(exc).__name__}: {exc}'
    finally:
        if sampler:
            result['metrics_sampler']=sampler.stop()
        client.snapshot_metrics('after')
        result.update(llm_calls=client.calls,tool_calls=sum(e['kind']=='tool' for e in trace.events),
                      total_tokens=client.total_tokens(),latency_s=time.monotonic()-started,
                      model_request_metrics=client.timings)
        trace.summary(result)
        print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if result['status']=='protocol_pass' else 1


if __name__=='__main__':
    raise SystemExit(main())
