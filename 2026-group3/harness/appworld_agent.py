"""Own Harness: streamed model calls and stateful AppWorld execution, separate from grading."""
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

from .client import ModelError
from .coding_tools import REPO, schema
from .stream_client import StreamModelClient
from .service_sampling import MetricsSampler
from .appworld_memory import MEMORY_TOOLS, ACCURACY_SYSTEM, ExecutionMemory
from .appworld_guard import ProgressGuard, GUIDANCE, REVIEW
from .appworld_adaptive import BudgetPlan, FINAL_TOOL, LATE_GUIDANCE
from .appworld_documented import PublicDocs, CATALOG, GUIDANCE as DOC_GUIDANCE


TOOLS = [schema('execute_python', 'Execute one Python cell in the stateful AppWorld environment. Print only relevant results.',
                {'code': {'type': 'string'}}),
         schema('read_observation', 'Read a previous Python cell output by its observation_id and character offset.',
                {'observation_id': {'type': 'integer', 'minimum': 1}, 'offset': {'type': 'integer', 'minimum': 0}})]

SYSTEM = '''You solve the current supervisor's task inside the official AppWorld simulated apps.
Use execute_python to run small Python cells. Variables persist across cells; inspect results before changes.
Discover apps with print(apis.api_docs.show_app_descriptions()). Discover an app's APIs with
print(apis.api_docs.show_api_descriptions(app_name='...')). Inspect parameters with
print(apis.api_docs.show_api_doc(app_name='...', api_name='...')). Use direct apis.app.api_name(...) calls.
These are documented discovery methods; choose the relevant apps and calls yourself. No task-specific solutions are supplied.
For authentication, use the simulated supervisor APIs to obtain the necessary account data and store credentials in Python variables.
Do not print passwords or tokens; keep them in variables. Query the API docs before using unfamiliar endpoints or response keys.
Account for pagination, relevant time ranges and user identity. Use the simulated time from datetime.now().
Files and contacts in tasks refer to simulated apps. Use their APIs, never the host filesystem or external network.
Only ordinary in-memory Python computation and documented app APIs are allowed. No OS, shell, internal objects, grading or reference data.
Use print() to return compact listings, counts, selected fields and error information. Long results may be paginated;
read_observation can retrieve exact remaining output from previous cells. Full results are retained locally.
Plan briefly, solve autonomously and verify changes through actual APIs. Avoid repeating a write merely because an old message was omitted.
When done, use the real apis.supervisor.complete_task() API from execute_python. For an answer-seeking task,
provide the requested value via answer=... using the expected type. If unable to solve, report limitations accurately.
Do not claim completion in chat instead of using the API. The Harness checks actual task completion and an independent official grader runs later.'''


class WorldProcess:
    def __init__(self, root, experiment, task_id, trace, max_tools):
        self.lines = queue.Queue()
        self.log = (trace.root / 'worker.stderr.log').open('w', encoding='utf-8')
        env = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ('TOKEN', 'API_KEY', 'PASSWORD', 'SECRET'))}
        env.update(APPWORLD_ROOT=str(root), PYTHONIOENCODING='utf-8')
        command = [sys.executable, str(REPO / 'harness/appworld_worker.py'), '--root', str(root),
                   '--experiment', experiment, '--task-id', task_id, '--max-interactions', str(max_tools)]
        try:
            self.process = subprocess.Popen(command, cwd=root, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=self.log, text=True, encoding='utf-8', bufsize=1)
        except BaseException:
            self.log.close()
            raise
        def receive():
            try:
                for line in self.process.stdout:
                    self.lines.put(line)
            finally:
                self.lines.put(None)
        self.reader = threading.Thread(target=receive, daemon=True)
        self.reader.start()

    def receive(self, timeout):
        try:
            line = self.lines.get(timeout=timeout)
        except queue.Empty as exc:
            raise TimeoutError('AppWorld worker response timed out') from exc
        if line is None:
            raise RuntimeError('AppWorld worker exited; inspect worker.stderr.log')
        body = json.loads(line)
        if body.get('status') == 'worker_error':
            raise RuntimeError('AppWorld worker failed: ' + body.get('error_type', 'unknown'))
        return body

    def execute(self, code, timeout):
        self.process.stdin.write(json.dumps({'action': 'execute', 'code': code}, ensure_ascii=False) + '\n')
        self.process.stdin.flush()
        return self.receive(timeout)

    def close(self):
        try:
            if self.process.poll() is None:
                try:
                    self.process.stdin.write('{"action":"close"}\n'); self.process.stdin.flush()
                    self.process.wait(timeout=15)
                except (OSError, subprocess.TimeoutExpired):
                    self.process.kill(); self.process.wait(timeout=5)
        finally:
            self.process.stdin.close(); self.process.stdout.close()
            self.log.close()


class ObservationStore:
    def __init__(self, trace, profile):
        self.trace = trace
        self.limit = 10000 if profile == 'baseline' else 3500
        self.outputs = {}

    def add(self, output):
        index = len(self.outputs) + 1
        self.outputs[index] = output
        self.trace.save_json(f'observation-{index:03d}.json', {'observation_id': index, 'output': output})
        return self.read(index, 0)

    def read(self, index, offset):
        if type(index) is not int or index not in self.outputs or type(offset) is not int or offset < 0:
            raise ValueError('Invalid observation ID or offset')
        source = self.outputs[index]
        text = source[offset:offset + self.limit]
        end = offset + len(text)
        return {'observation_id': index, 'offset': offset, 'text': text, 'total_chars': len(source),
                'next_offset': end if end < len(source) else None}

    def index(self):
        return [{'observation_id': i, 'total_chars': len(s)} for i, s in self.outputs.items()]


def run_task(args, task_id, trace, source_commit, worker_factory=WorldProcess, client_factory=StreamModelClient):
    started = time.monotonic()
    client = client_factory(args.base_url, args.model, trace, os.environ.get('DESKTOP_API_KEY', 'EMPTY'))
    client.context_preflight = True
    store = ObservationStore(trace, args.profile)
    documented = args.profile == 'documented'
    plan = BudgetPlan(trace) if args.profile in ('adaptive','documented') else None
    if plan:
        client.discard_cut_tools = True
    guarded = args.profile in ('guarded', 'adaptive', 'documented')
    accuracy = guarded or args.profile == 'accuracy'
    memory = ExecutionMemory(store, trace) if accuracy else None
    guard = ProgressGuard(memory, trace) if guarded else None
    result = {'task_id': task_id, 'run_id': trace.run_id, 'profile': args.profile, 'status': 'error',
              'completed_api': False, 'official_score': None}
    worker = sampler = None
    tool_calls = executions = tool_errors = 0
    def remaining():
        seconds = args.max_seconds - (time.monotonic() - started)
        if seconds <= 0:
            raise TimeoutError('task time budget exhausted')
        return seconds
    try:
        trace.save_json('manifest.json', {'source_commit': source_commit, 'task_id': task_id, 'model': args.model,
                         'base_url': args.base_url, 'profile': args.profile, 'experiment': args.label,
                         'observation_page_chars': store.limit, 'temperature': 0, 'thinking': False,
                         'limits': {k: getattr(args, k) for k in ('max_calls', 'max_tools', 'max_seconds', 'request_timeout', 'max_output_tokens')}})
        worker = worker_factory(args.root, args.label, task_id, trace, args.max_tools)
        ready = worker.receive(min(remaining(), 180))
        if ready.get('status') != 'ready':
            raise RuntimeError('AppWorld initialization failed')
        task = ready['task']
        docs = PublicDocs(ready['public_catalog']) if documented else None
        trace.save_json('task-input.json', task)
        client.snapshot_metrics('before')
        sampler = MetricsSampler(client, trace.root / 'metrics'); sampler.start()
        rounds = []
        system = SYSTEM + ACCURACY_SYSTEM if accuracy else SYSTEM
        declarations = TOOLS + MEMORY_TOOLS if accuracy else TOOLS
        if guard:
            system += GUIDANCE
            declarations = declarations + [REVIEW]
        if docs:
            system += DOC_GUIDANCE
            declarations = declarations + [CATALOG]
        empty_replies = 0
        result.update(status='budget_exhausted', stop_reason='model/tool call budget exhausted')
        while client.calls < args.max_calls and tool_calls < args.max_tools:
            keep = min(1 if guard and guard.compact else 6, len(rounds))
            if plan:
                plan.update(args.max_calls-client.calls, args.max_tools-tool_calls, remaining(), client.calls+1)
            late = plan is not None and plan.active
            current_system = system + LATE_GUIDANCE if late else system
            current_tools = declarations + [FINAL_TOOL] if late else declarations
            memory_level = 0
            while True:
                state = {'remaining_model_calls': args.max_calls - client.calls,
                    'remaining_tool_calls': args.max_tools - tool_calls, 'observations': store.index(),
                    'older_rounds_omitted': len(rounds) - keep, 'python_variables_persist': True}
                if guard:
                    state.update(guard.state(memory_level))
                    if late:
                        state['budget_plan'] = plan.instruction(guard, state['remaining_model_calls'],
                                                                state['remaining_tool_calls'], remaining())
                    elif state['remaining_model_calls'] <= 5:
                        state['budget_reminder'] = 'Prioritize verification, review_submission and submission. Never fabricate unresolved results.'
                elif memory:
                    state.update(memory.state(memory_level))
                if docs:
                    state.update(docs.state(memory_level))
                prompt = [{'role': 'system', 'content': current_system}, {'role': 'user', 'content': json.dumps({'task':task,'state':state},ensure_ascii=False)}]
                if keep:
                    prompt.extend(message for group in rounds[-keep:] for message in group)
                client.timeout = min(args.request_timeout, remaining())
                try:
                    response = client.chat(prompt, tools=current_tools, tool_choice='auto', max_tokens=args.max_output_tokens)
                    break
                except ModelError as exc:
                    if 'context_token_limit:' in str(exc) and (keep or (memory and memory_level < 3)):
                        if keep:
                            keep -= 1
                        else:
                            memory_level += 1
                        trace.event('context_compaction', kept_rounds=keep, retained_observations=len(store.outputs), memory_level=memory_level)
                        continue
                    raise
            choice = response['choices'][0]; message = choice['message']
            calls = message.get('tool_calls') or []
            if choice.get('finish_reason') == 'length':
                trace.event('truncated_generation', step=client.calls, tools_not_executed=True)
                reminder = plan.cut() if plan else 'Truncated response. No code executed. Send one shorter complete tool call.'
                rounds.append([{'role': 'user', 'content': reminder}]); continue
            if not calls:
                empty_replies += 1
                trace.event('no_tool_reply', step=client.calls, empty=not bool(message.get('content')))
                if empty_replies >= 3:
                    result.update(status='incomplete', stop_reason='three consecutive replies without a tool call'); break
                rounds.append([{'role': 'user', 'content': 'Task completion API has not been confirmed. Continue with a valid execute_python or read_observation tool call.'}]); continue
            empty_replies = 0
            group = [message]
            if len(calls) + tool_calls > args.max_tools:
                break
            for call in calls:
                remaining(); tool_calls += 1
                name = call['function']['name']; tool_start = time.monotonic()
                args_json = call['function']['arguments']
                trace.event('tool_start', name=name, arguments_json=args_json, origin='model', tool_number=tool_calls)
                status = 'ok'
                full_output = None
                blocked = None
                arguments = None
                action = name
                try:
                    arguments = json.loads(args_json)
                    if plan and name == 'review_and_submit':
                        arguments = plan.validate_final(arguments, guard)
                        action = 'execute_python'
                    if guard:
                        blocked = guard.check(action, arguments)
                        if late and blocked and blocked[0] == 'unreviewed':
                            blocked = ('unreviewed', 'Nothing was submitted. If evidence is complete, call '
                                       'review_and_submit with evidence_ids, checklist and standalone completion code. '
                                       'Otherwise check the missing requirement first.')
                    if blocked:
                        status = 'deferred'
                        observation = guard.denied(*blocked, tool_calls)
                    elif guard and name == 'review_submission' and isinstance(arguments, dict) and set(arguments) == {'evidence_ids', 'checklist'}:
                        observation = guard.review_submission(**arguments)
                    elif action == 'execute_python' and isinstance(arguments, dict) and set(arguments) == {'code'} and isinstance(arguments['code'], str):
                        executions += 1
                        if name == 'review_and_submit':
                            trace.event('combined_submission', step=client.calls, tool_number=tool_calls)
                        raw = worker.execute(arguments['code'], min(remaining(), 130))
                        full_output = raw['output']
                        status = raw['status']
                        observation = {'status': status, **store.add(raw['output']), 'completed': raw['completed']}
                        result['completed_api'] = raw['completed']
                        if memory:
                            memory.record(arguments['code'], status, observation)
                        if docs:
                            docs.record(arguments['code'], status, full_output, observation['observation_id'])
                    elif docs and name == 'list_available_apis' and isinstance(arguments, dict) and set(arguments) == {'app'} and isinstance(arguments['app'], str):
                        observation = docs.list(arguments['app'])
                    elif name == 'read_observation' and isinstance(arguments, dict) and set(arguments) == {'observation_id', 'offset'}:
                        observation = store.read(arguments['observation_id'], arguments['offset'])
                    elif memory and name == 'search_observations' and isinstance(arguments, dict) and set(arguments) == {'query'}:
                        observation = memory.search(arguments['query'])
                    elif memory and name == 'remember_progress' and isinstance(arguments, dict) and set(arguments) == {'notes'}:
                        observation = memory.remember(arguments['notes'])
                    elif guard and name == 'apis.supervisor.complete_task':
                        raise ValueError('Call review_submission first, then execute_python with code containing the standalone completion call.')
                    else:
                        raise ValueError('Unknown tool or malformed arguments')
                except (ValueError, TypeError, KeyError) as exc:
                    status = 'error'; observation = {'error': str(exc)}
                except (TimeoutError, RuntimeError, OSError) as exc:
                    trace.event('tool', name=name, status='error', result={'error_type': type(exc).__name__},
                                latency_s=time.monotonic() - tool_start, tool_number=tool_calls)
                    tool_errors += 1
                    raise
                if guard and not blocked:
                    visible = full_output if full_output is not None else json.dumps(observation, sort_keys=True)
                    guard.observe(action, arguments, status, visible, tool_calls)
                if plan:
                    plan.progress(name, status, client.calls)
                tool_errors += int(status not in ('ok', 'deferred'))
                trace.event('tool', name=name, status=status, result=observation, latency_s=time.monotonic() - tool_start,
                            origin='model', tool_number=tool_calls)
                group.append({'role': 'tool', 'tool_call_id': call['id'], 'content': json.dumps(observation, ensure_ascii=False)})
                print(f'{task_id}: request {client.calls}, tool {tool_calls} {name}, {status}', flush=True)
                if result['completed_api']:
                    break
            rounds.append(group)
            if result['completed_api']:
                result['status'] = 'model_completed'; result.pop('stop_reason', None); break
            if guard and guard.denials >= 3:
                result.update(status='stalled', stop_reason='Three consecutive deferred actions without a different strategy')
                break
    except KeyboardInterrupt:
        result.update(status='interrupted', stop_reason='user_interrupted')
    except Exception as exc:
        result.update(status='timeout' if isinstance(exc, TimeoutError) else 'error',
                      stop_reason=f'{type(exc).__name__}: {exc}')
    finally:
        if sampler:
            result['metrics_sampler'] = sampler.stop()
        if worker:
            try: worker.close()
            except Exception as exc:
                trace.event('worker_close_error', error_type=type(exc).__name__)
                result.update(status='error', stop_reason='AppWorld worker close failed')
        client.snapshot_metrics('after')
        if plan:
            result.update(budget_phases=sum(e['kind']=='budget_phase' for e in trace.events),
                          resumed_after_length=sum(e['kind']=='resume_after_length' for e in trace.events),
                          combined_submissions=sum(e['kind']=='combined_submission' for e in trace.events))
        if guard:
            result.update(repeat_warnings=sum(e['kind']=='repeat_detected' for e in trace.events),
                          deferred_calls=sum(e['kind']=='progress_guard' for e in trace.events),
                          submission_reviews=sum(e['kind']=='submission_review' for e in trace.events))
        result.update(latency_s=time.monotonic()-started, llm_calls=client.calls, tokenize_calls=client.tokenize_calls,
                      tool_calls=tool_calls, execute_calls=executions, tool_errors=tool_errors,
                      total_tokens=client.total_tokens(), model_request_metrics=client.timings,
                      truncated_requests=sum(e['kind']=='truncated_generation' for e in trace.events),
                      request_errors=sum(e['kind']=='llm_error' for e in trace.events))
        trace.summary(result)
    return result
