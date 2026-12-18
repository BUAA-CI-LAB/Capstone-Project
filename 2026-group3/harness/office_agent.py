"""Planning/tool loop for prepared office tasks, independent of grader access."""
import hashlib
from importlib.metadata import version, PackageNotFoundError
import json
import os
import platform
from pathlib import Path
import shutil
import sys
import time

from .client import ModelError
from .coding_tools import REPO
from .office_history import History
from .office_tools import OfficeTools, OFFICE_TOOLS
from .stream_client import StreamModelClient
from .service_sampling import MetricsSampler

SYSTEM = '''You are the group's office-task Agent, using its own Harness and local model.
Complete the CURRENT task using the prepared multi-day history and testbed documents.
Retrieve relevant history using names/project keywords and synonyms. Read surrounding turns when needed;
later user corrections override earlier claims, and old AI suggestions are not established user facts.
Preserve names, subjects and requested language; resolve relative dates using task date/time.
Use the tools to create actual requested files/calendar updates/simulated emails, not merely describe them.
All paths are relative to /testbed: data/, calendar/, emails/. No external paths, Shell or network mail.
An email is an .eml artifact in emails/<recipient name>/ with correct From/To/Subject/body.
Word key facts must be in body paragraphs. Excel uses the active sheet; write computed numeric values.
ICS edits must preserve unrelated events; read original and prefer unique replace_text with actual SHA.
Read outputs back to verify; preserve other existing information. Never invent missing source facts.
Use remember_evidence for concise notes with history indices/file references before older tool rounds disappear.
The notes are your own working notes, not verified facts. Every request includes real file hashes.
Keep tools per round small, preferably <=2. Avoid repeating identical reads without progress.
Do not access labels or scoring criteria. Grading is a separate process after you finish.
When finished, give a concise factual summary of outputs and any unresolved limitations.'''


def load_task(task_dir):
    task_dir = Path(task_dir)
    if task_dir.is_symlink() or not task_dir.is_dir():
        raise ValueError('task directory missing or symlinked')
    allowed = {'id', 'intent', 'user', 'date', 'weekday', 'time', 'chat_history', 'testbed'}
    path = task_dir / 'task.json'
    history = task_dir / 'chat_history.json'
    if path.is_symlink() or history.is_symlink():
        raise ValueError('task/history symlinks forbidden')
    task = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(task, dict) or set(task) - allowed or not all(key in task for key in ('id', 'intent', 'user', 'date')):
        raise ValueError('use only prepare.py-produced task metadata, not raw evaluation fields')
    return task


def messages(task, plan, history, tools, rounds, keep, *, execution_state=None):
    state = {'file_hashes': tools.hashes(), 'history_overview': history.overview(),
             'model_working_notes': tools.notes, 'history_rounds_omitted': max(0, len(rounds) - keep)}
    system = SYSTEM
    if execution_state is not None:
        from .office_optimized import OPTIMIZED_SYSTEM
        system += OPTIMIZED_SYSTEM
        state.update(execution_state)
    return [{'role': 'system', 'content': system},
            {'role': 'user', 'content': json.dumps({'task': task, 'plan': plan, 'state': state}, ensure_ascii=False)}] + [m for group in (rounds[-keep:] if keep else []) for m in group]


def run_task(task_dir, trace, args, source_commit):
    started = time.monotonic()
    task_dir = Path(task_dir).resolve()
    result = {'task': 'Odyssey-lite', 'run_id': trace.run_id, 'status': 'error', 'needs_manual_review': True,
              'score': None, 'note': 'Agent execution only; model_completed is NOT an official pass. Independent judge runs later.'}
    profile = getattr(args, 'profile', 'baseline')
    optimized = profile == 'optimized'
    result['profile'] = profile
    client = StreamModelClient(args.base_url, args.model, trace, os.environ.get('DESKTOP_API_KEY', 'EMPTY'))
    client.context_preflight = True
    tools = None
    sampler = None
    initial = {}
    def remaining():
        value = args.max_seconds - (time.monotonic() - started)
        if value <= 0:
            raise TimeoutError('task_time_budget_exhausted')
        return value
    try:
        task = load_task(task_dir)
        result['task_id'] = task['id']
        with (task_dir / '.agent-run.lock').open('x', encoding='utf-8') as lock:
            lock.write(trace.run_id)
        history = History(task_dir / 'chat_history.json')
        if optimized:
            from .office_optimized import OptimizedOfficeTools
            tools = OptimizedOfficeTools(task_dir, trace, history)
        else:
            tools = OfficeTools(task_dir, trace, history)
        initial = tools.hashes()
        trace.save_json('task-input.json', task)
        shutil.copyfile(task_dir / 'chat_history.json', trace.root / 'chat_history.json')
        shutil.copytree(tools.root, trace.root / 'initial-testbed')
        shutil.copytree(REPO / 'harness', trace.root / 'source/harness', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        packages = {}
        for package in ('openpyxl', 'python-docx', 'pypdf', 'vllm', 'torch', 'transformers'):
            try: packages[package] = version(package)
            except PackageNotFoundError: packages[package] = None
        trace.save_json('manifest.json', {'source_commit': source_commit, 'model': args.model, 'base_url': args.base_url,
                         'task_directory': str(task_dir), 'history_sha256': hashlib.sha256((task_dir / 'chat_history.json').read_bytes()).hexdigest(),
                         'initial_file_hashes': initial, 'packages': packages, 'python': sys.version, 'platform': platform.platform(),
                         'limits': {k: getattr(args, k) for k in ('max_calls', 'max_tools', 'max_seconds', 'request_timeout', 'max_output_tokens')},
                         'profile': profile,
                         'context_policy': ('pre-plan contextual retrieval; exact persistent evidence; <=2 recent tool rounds; bounded retrieval and budget reservation'
                                            if optimized else 'lexical dialogue search; model evidence notes; <=6 complete tool rounds, compact oldest on actual token overflow'),
                         'grade_access': 'No grader/input-label paths exposed; no Shell/Python-exec tool.'})
        client.snapshot_metrics('before')
        sampler = MetricsSampler(client, trace.root / 'metrics')
        sampler.start()
        if optimized:
            tools.bootstrap(task['intent'], args.max_tools)
            trace.event('retrieval_bootstrap', origin='harness', tool_calls=tools.calls,
                        note='Included in the unchanged total tool budget; exact permitted history only.')
        client.timeout = min(args.request_timeout, remaining())
        plan_input = {'task': task, 'files': initial, 'history': history.overview()}
        planner_system = 'Give a <=80-word plan to retrieve evidence, perform the current task with office tools and verify outputs. Do not answer without evidence.'
        if optimized:
            declarations = tools.declarations(args.max_calls - client.calls)
            plan_input.update(tools.state(args.max_calls - client.calls, args.max_tools - tools.calls))
            plan_input['available_tools'] = [{'name': t['function']['name'], 'description': t['function']['description']} for t in declarations]
            planner_system = ('Use only the listed tools and exact retrieved evidence. In <=150 words identify source-cited user constraints '
                              '(paths/format/column order/date/recipient/subject when relevant), then plan source reading, artifact creation and read-back. '
                              'Explicit requested dates override the clock date. Do not invent missing requirements or browse all chat. '
                              'No Shell, pandas, Python or SMTP tool exists. Draft a plan; do not claim the task done.')
        response = client.chat([{'role': 'system', 'content': planner_system},
                                {'role': 'user', 'content': json.dumps(plan_input, ensure_ascii=False)}], max_tokens=384)
        choice = response['choices'][0]
        plan = choice['message'].get('content')
        finish_reason = choice.get('finish_reason')
        if finish_reason == 'length':
            trace.event('truncated_generation', step=client.calls, phase='planner', tools_not_executed=True)
        if finish_reason != 'stop' or not isinstance(plan, str) or not plan.strip():
            if not optimized or finish_reason not in ('stop', 'length'):
                raise ValueError('planner did not finish normally')
            # Empty and truncated planning replies are recoverable: the task,
            # retrieved evidence and tools are already available to the executor.
            # Discard the incomplete plan and use a task-independent procedure.
            trace.event('planner_fallback', step=client.calls, finish_reason=finish_reason,
                        reason='no usable complete planning text', origin='harness')
            plan = ('Use the original task and retrieved evidence to identify user constraints. '
                    'Read the relevant source documents, perform the necessary calculations or edits, '
                    'create the requested artifacts, and read them back. Use focused history queries '
                    'only for missing requirements. Finish with a factual summary of actual results.')
            trace.event('plan', content=plan, origin='harness_fallback')
            print(f'规划回复不可用（{finish_reason}），使用通用执行流程继续。', flush=True)
        else:
            trace.event('plan', content=plan, origin='model')
        rounds, repetitions = [], {}
        result['status'] = 'budget_exhausted'
        result['stop_reason'] = 'model/tool budget exhausted before a final answer'
        while client.calls < args.max_calls and tools.calls < args.max_tools:
            keep = min(2 if optimized else 6, len(rounds))
            while True:
                client.timeout = min(args.request_timeout, remaining())
                declarations = tools.declarations(args.max_calls - client.calls) if optimized else OFFICE_TOOLS
                execution = tools.state(args.max_calls - client.calls, args.max_tools - tools.calls) if optimized else None
                prompt = messages(task, plan, history, tools, rounds, keep, execution_state=execution)
                print(f'模型请求{client.calls + 1}，工具已用{tools.calls}/{args.max_tools}', flush=True)
                try:
                    response = client.chat(prompt, tools=declarations, tool_choice='auto', max_tokens=args.max_output_tokens)
                    break
                except ModelError as exc:
                    if 'context_token_limit:' in str(exc):
                        if keep > (0 if optimized else 1):
                            keep -= 1
                        elif optimized and tools.compact():
                            pass
                        else:
                            raise
                        trace.event('context_compaction', reason='actual token overflow, generation not sent', kept_tool_rounds=keep,
                                    omitted_rounds=len(rounds) - keep, evidence_notes_preserved=True,
                                    evidence_view_level=tools.memory_level if optimized else None)
                        continue
                    raise
            choice = response['choices'][0]
            message = choice['message']
            calls = message.get('tool_calls') or []
            if choice.get('finish_reason') == 'length':
                trace.event('truncated_generation', step=client.calls, tools_not_executed=True)
                rounds.append([{'role': 'user', 'content': 'Output was truncated; no tools executed. Use a smaller complete tool call.'}])
                continue
            if not calls:
                if choice.get('finish_reason') != 'stop' or not isinstance(message.get('content'), str) or not message['content'].strip():
                    raise ValueError('empty or unfinished final answer')
                result.update(status='model_completed', answer=message['content'])
                result.pop('stop_reason', None)
                break
            if tools.calls + len(calls) > args.max_tools:
                raise TimeoutError('tool_call_budget_exhausted')
            group = [message]
            for call in calls:
                remaining()
                try:
                    arguments = json.loads(call['function']['arguments'])
                except (KeyError, ValueError, TypeError) as exc:
                    raise ValueError('invalid native tool JSON') from exc
                name = call['function']['name']
                key = json.dumps([name, arguments, tools.hashes(), tools.notes], sort_keys=True, ensure_ascii=False)
                repetitions[key] = repetitions.get(key, 0) + 1
                if repetitions[key] >= 3:
                    raise ValueError('repeated_tool_without_progress; preserve run and diagnose')
                observation = tools.call(name, arguments)
                print('工具：', name, str(observation)[:140], flush=True)
                group.append({'role': 'tool', 'tool_call_id': call['id'], 'content': json.dumps(observation, ensure_ascii=False)})
            rounds.append(group)
    except KeyboardInterrupt:
        result.update(status='interrupted', stop_reason='user_interrupted')
    except Exception as exc:
        status = ('budget_exhausted' if isinstance(exc, TimeoutError) else
                  'timeout' if isinstance(exc, ModelError) and 'request_timeout:' in str(exc) else
                  'parse_error' if 'invalid native tool JSON' in str(exc) else 'error')
        result.update(status=status, stop_reason=f'{type(exc).__name__}: {exc}')
    finally:
        if sampler:
            result['metrics_sampler'] = sampler.stop()
        client.snapshot_metrics('after')
        try:
            final = tools.hashes() if tools else {}
        except Exception as exc:
            final = {}
            result.update(status='error', stop_reason='final_snapshot_error: ' + str(exc))
        trace.save_json('final-file-hashes.json', final)
        tool_events = [event for event in trace.events if event['kind'] == 'tool']
        result.update(latency_s=time.monotonic() - started, llm_calls=client.calls, tokenize_calls=client.tokenize_calls,
                      tool_calls=tools.calls if tools else 0, total_tokens=client.total_tokens(),
                      harness_tool_calls=sum(e.get('origin') == 'harness' for e in tool_events),
                      model_tool_calls=sum(e.get('origin', 'model') == 'model' for e in tool_events),
                      truncated_requests=sum(event['kind'] == 'truncated_generation' for event in trace.events),
                      planner_fallbacks=sum(event['kind'] == 'planner_fallback' for event in trace.events),
                      request_errors=sum(event['kind'] == 'llm_error' for event in trace.events),
                      changed_files={name: digest for name, digest in final.items() if initial.get(name) != digest},
                      task_directory=str(task_dir), model_request_metrics=client.timings)
        trace.summary(result)
    return result
