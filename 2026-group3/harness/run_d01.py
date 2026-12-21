"""Bounded coding loop for desktop stages. No product code is supplied here."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from .client import ModelClient
from .trace import Trace
from .coding_tools import CodingTools, TOOLS, REPO
from .stages import STAGES, stage_spec, acceptance_timeout
from .source_policy import source_selection, APP_STAGES, UI_STAGES

SYSTEM = '''你是本地Coding Agent。先阅读任务，按计划调用真实工具开发并修复。
你只可修改工具所指的工作区product。需求和验收只读，不得绕过或伪造验收。
工具参数必须严格符合schema。write_file写完整文件，不要Markdown围栏。
小范围修复优先replace_text，用程序状态给出的当前完整SHA256和准确唯一旧片段，只生成需要替换的文本。
尽量每次一个工具、小文件；HTML/CSS/JS适当拆分，避免输出截断。
每次只写一个文件，优先完成最小可用功能，单文件尽量不超过80行。
每轮最多读取两个文件，较长文件用next_start_line续读，避免单轮观察过大。
程序状态中的source_memory包含真实工具已经读取或写入的当前版本源码，请直接使用。
当前所有文件完整提供后，使用write_file/replace_text实际修改或run_check验收，不要再循环读旧文件。
同一版本验收失败后run_check暂时不可用，必须根据具体错误修改代码；文件版本变化后重新开放验收。
代码按可读行书写，不要压缩成一个超长行，以便read_file按行检查。
修改后必须调用run_check，根据真实错误修复；程序以验收结果而非自述判断完成。
历史可能因上下文预算移除，完整原文仍留Trace；文件清单与最近验收状态由程序提供。
程序的写入记录不会因历史裁剪而消失。不要只因看不到早期消息就重写已有文件。
先读已有文件，再增量实现本轮功能；所需文件写好后优先run_check，再根据真实错误修改。
不要使用外网、后端、构建依赖、Python产物或修改测试。'''

CONTEXT_BYTES = 32000
# The history pruning target is not the model's context window. Preserve the
# complete versioned sources across this soft target; /tokenize is authoritative.
SOURCE_MEMORY_BYTES = 128000


class CheckpointPolicy:
    def __init__(self):
        self.pending_write = False
        self.read_rounds = 0
        self.changed_writes = 0

    def observe(self, calls, observations):
        names = [c.get('function', {}).get('name') for c in calls]
        if 'run_check' in names:
            self.checked()
        elif any(name in ('write_file', 'replace_text') and 'error' not in observation and observation.get('changed', True)
                 for name, observation in zip(names, observations)):
            self.pending_write = True
            self.changed_writes += sum(name in ('write_file', 'replace_text') and 'error' not in observation
                                       and observation.get('changed', True) for name, observation in zip(names, observations))
            self.read_rounds = 0
        elif self.pending_write:
            self.read_rounds += 2 if any(name in ('write_file', 'replace_text') for name in names) else 1

    def due(self):
        return self.pending_write and (self.read_rounds >= 2 or self.changed_writes >= 2)

    def checked(self):
        self.pending_write = False
        self.read_rounds = 0
        self.changed_writes = 0


class NoChangeGuard:
    def __init__(self):
        self.repeats = 0

    def observe(self, calls, observations):
        mutations = [o for c, o in zip(calls, observations)
                     if c.get('function', {}).get('name') in ('write_file', 'replace_text')]
        if mutations and all(o.get('changed') is False for o in mutations):
            self.repeats += 1
        else:
            self.repeats = 0
        if self.repeats >= 2:
            raise ValueError('same_content_write_without_progress: 连续两轮提交未变化内容，停止并保留Trace')
        return self.repeats


class ArgumentRecovery:
    """For the UI stages, retry a rejected mutation with its exact native schema."""
    def __init__(self):
        self.tool = None
        self.attempts = 0
        self.feedback = None

    def observe(self, calls, observations):
        failure = next((
            (call.get('function', {}).get('name'), observation)
            for call, observation in zip(calls, observations)
            if call.get('function', {}).get('name') in ('write_file', 'replace_text')
            and observation.get('error_code') == 'tool_argument_schema_mismatch'
        ), None)
        if failure is None:
            self.tool = None
            self.attempts = 0
            self.feedback = None
            return
        name, observation = failure
        self.attempts = self.attempts + 1 if self.tool == name else 1
        self.tool = name
        self.feedback = observation
        if self.attempts >= 3:
            raise ValueError('repeated_tool_argument_error: 三次同一写入工具参数错误，保留Trace；最后错误：'
                             + observation['error'])

    def request(self, messages, available, trace):
        if not self.tool or self.feedback is None:
            return messages, available, 'auto'
        matching = [tool for tool in available if tool['function']['name'] == self.tool]
        if len(matching) != 1:
            raise ValueError('参数修复工具不在当前允许列表')
        fields = ', '.join(self.feedback['expected_fields'])
        prompt = (f'上次{self.tool}未执行，错误为：{self.feedback["error"]}\n'
                  f'本轮重新生成一次{self.tool}调用，只能使用字段 {fields}。'
                  '文件路径、源码或局部替换参数按当前真实需求生成，不要再使用上次错误字段名。')
        trace.event('tool_argument_recovery', tool=self.tool, attempt=self.attempts,
                    expected_fields=self.feedback['expected_fields'],
                    received_fields=self.feedback['received_fields'])
        # Consume this retry even when the server returns no usable tool call.
        self.feedback = None
        return (messages + [{'role': 'user', 'content': prompt}], matching,
                {'type': 'function', 'function': {'name': self.tool}})


def checkpoint(tools, trace, rounds, reason, timeout):
    trace.event('acceptance_checkpoint', origin='harness', reason=reason)
    observation = tools.call('run_check', {}, timeout=timeout, origin='harness')
    # This was not a model tool call: don't fabricate an assistant/tool pair.
    rounds.append([{'role': 'user', 'content':
                   'Harness主动执行了固定验收（不是模型发起）：' + json.dumps(observation, ensure_ascii=False)}])
    print(f'Harness验收检查点：{str(observation)[:250]}', flush=True)
    return observation


class ReadLoopGuard:
    """Detect identical read rounds against the same actual file versions."""
    def __init__(self):
        self.key = None
        self.repeats = 0
        self.counts = {}

    def observe(self, calls, hashes):
        key = None
        if calls and all(c.get('function', {}).get('name') == 'read_file' for c in calls):
            try:
                args = [json.loads(c['function']['arguments']) for c in calls]
                key = json.dumps({'arguments': args, 'hashes': hashes}, sort_keys=True)
            except (KeyError, ValueError, TypeError):
                pass
        if key is None:
            self.counts.clear()
        else:
            self.counts[key] = self.counts.get(key, 0) + 1
        self.repeats = self.counts.get(key, 0)
        self.key = key
        if self.repeats >= 3:
            raise ValueError('repeated_read_without_progress: 相同文件版本和读取范围已重复三次（包含交替循环），停止并保留Trace')
        return self.repeats


def git(*args, check=True):
    return subprocess.run(['git', *args], cwd=REPO, capture_output=True, text=True,
                          encoding='utf-8', errors='replace', timeout=30, check=check)


def commit(message):
    # An explicitly labelled local automation identity, not a member's real email.
    git('-c', 'user.name=group3-harness', '-c', 'user.email=group3-harness@localhost', 'commit', '-m', message)
    return git('rev-parse', 'HEAD').stdout.strip()


def prepare_git():
    if git('diff', '--cached', '--quiet', check=False).returncode != 0:
        raise ValueError('Git暂存区已有改动，先检查处理后再运行，避免混入本次提交')
    if git('status', '--porcelain', '--', 'product').stdout.strip():
        raise ValueError('product有未提交内容；先保留并处理，不覆盖用户改动')
    git('add', '--', 'harness', 'tasks', 'docs', 'tests', 'dev-log', 'README.md', '.gitignore',
        'requirements-browser.txt', 'requirements-office.txt', 'config', 'evaluation', 'serving/observed_deployment.json')
    if (REPO / 'requirements-appworld.txt').exists():
        git('add', '--', 'requirements-appworld.txt')
    if (REPO / 'serving/sample_memory.py').exists():
        git('add', '--', 'serving/sample_memory.py')
    if git('diff', '--cached', '--quiet', check=False).returncode == 1:
        return commit('chore: record harness and acceptance before Agent run')
    return git('rev-parse', 'HEAD').stdout.strip()


def request_messages(task, plan, tools, rounds, trace):
    progress = {'file_progress': tools.progress(), 'latest_check': tools.last_check,
                'latest_check_still_valid': tools.accepted()}
    changed_since_check = tools.last_check_hashes is not None and tools.hashes() != tools.last_check_hashes
    progress['current_files_changed_since_check'] = changed_since_check
    progress['next_action_hint'] = ('当前文件已经不同于上次验收版本，优先验收新版本，不要只因旧报错重复覆盖。'
                                    if changed_since_check else
                                    '按当前真实错误具体修复；相同内容重写不算修改，未验收不能宣称完成。')
    # Include a compact error rather than the browser traceback in live context;
    # the complete result stays in the immutable check artifact.
    if progress['latest_check']:
        progress['latest_check'] = {k: v for k, v in progress['latest_check'].items()
                                    if k in ('passed', 'checks', 'error', 'exit_code', 'current_step', 'traceback_tail')}
    sources = tools.sources()
    declarations = tools.available_tools()
    if sources:
        # Versioned source observations replace chat history, rather than being
        # evicted as whole rounds. Original native messages remain in raw Trace.
        progress['file_progress']['recent_actions'] = progress['file_progress']['recent_actions'][-2:]
        progress['source_memory'] = sources
        feedback = [m['content'] for r in rounds[-2:] for m in r
                    if m.get('role') == 'user' and isinstance(m.get('content'), str)]
        progress['recent_feedback'] = [text[:1500] for text in feedback[-2:]]
        progress['recent_tool_errors'] = []
        for r in rounds[-2:]:
            for message in r:
                if message.get('role') == 'tool':
                    try:
                        observation = json.loads(message.get('content', ''))
                    except (ValueError, TypeError):
                        continue
                    if isinstance(observation, dict) and observation.get('error'):
                        progress['recent_tool_errors'].append(str(observation['error'])[:1200])
        progress['available_tools'] = [t['function']['name'] for t in declarations]
        messages = [{'role': 'system', 'content': SYSTEM},
                    {'role': 'user', 'content': task + '\n初始计划：\n' + plan},
                    {'role': 'user', 'content': '程序当前状态（真实工具观察的版本化记忆）：' + json.dumps(progress, ensure_ascii=False)}]
        size = len(json.dumps({'messages': messages, 'tools': declarations}, ensure_ascii=False).encode('utf-8'))
        if size > SOURCE_MEMORY_BYTES:
            raise ValueError('source_memory_context_overflow: 源码观察超过128000字节客户端防异常上限；未丢弃源码，保留材料后缩小开发范围')
        trace.event('context', mode='versioned_source_memory', kept_rounds=0, omitted_rounds=len(rounds),
                    utf8_bytes=size, limit_bytes=SOURCE_MEMORY_BYTES,
                    history_target_bytes=CONTEXT_BYTES, exceeds_history_target=size > CONTEXT_BYTES,
                    source_files=[s['path'] for s in sources],
                    complete_sources=[s['path'] for s in sources if s['complete']],
                    available_tools=progress['available_tools'],
                    note='32KB仅为历史裁剪目标；源码保留到128KB防异常上限，生成前必须按服务端token数校验容量；原文保留Trace')
        return messages
    prefix = [{'role': 'system', 'content': SYSTEM},
              {'role': 'user', 'content': task + '\n初始计划：\n' + plan},
              {'role': 'user', 'content': '程序当前状态：' + json.dumps(progress, ensure_ascii=False)}]
    kept = list(rounds)
    last_observation = next((i for i in range(len(rounds) - 1, -1, -1)
                             if any(m.get('role') == 'tool' for m in rounds[i])), None)
    minimum_keep = len(rounds) - last_observation if last_observation is not None else min(1, len(rounds))
    def payload_size(messages):
        return len(json.dumps({'messages': messages, 'tools': TOOLS}, ensure_ascii=False).encode('utf-8'))
    # Never silently discard the latest observation round: doing so made the
    # model repeatedly read files that it could no longer see in its context.
    while len(kept) > minimum_keep and payload_size(prefix + [m for r in kept for m in r]) > CONTEXT_BYTES:
        kept.pop(0)
    messages = prefix + [m for r in kept for m in r]
    if payload_size(messages) > CONTEXT_BYTES:
        raise ValueError('latest_round_context_overflow: 任务、状态和最近完整工具结果超出字节预算；未丢弃最新结果，停止并保留Trace')
    trace.event('context', kept_rounds=len(kept), omitted_rounds=len(rounds) - len(kept),
                utf8_bytes=payload_size(messages), limit_bytes=CONTEXT_BYTES,
                latest_round_preserved=bool(kept),
                note='近似字节预算，不是实测token计数；完整请求另存')
    return messages


def run(args, trace):
    stage = getattr(args, 'stage', 'smoke')
    spec = stage_spec(stage)
    task_id, task_file = spec.task_id, spec.task_file
    started = time.monotonic()
    def remaining():
        seconds = args.max_seconds - (time.monotonic() - started)
        if seconds <= 0:
            raise TimeoutError('run_time_budget_exhausted')
        return seconds
    client = ModelClient(args.base_url, args.model, trace, os.environ.get('DESKTOP_API_KEY', 'EMPTY'))
    client.context_preflight = True
    result = {'task': task_id, 'run_id': trace.run_id, 'status': 'error', 'acceptance_passed': False,
              'needs_manual_review': True}
    tools = None
    count = 0
    automatic_checks = 0
    harness_reads = 0
    try:
        source_commit = prepare_git()
        trace.event('run_started', module=task_id, code_commit=source_commit,
                    limits={'max_seconds': args.max_seconds, 'max_calls': args.max_calls,
                            'max_tools': args.max_tools, 'max_tokens_per_generation': args.max_output_tokens,
                            'request_timeout_s': args.request_timeout, 'planner_max_tokens': 256})
        task = (REPO / 'tasks' / task_file).read_text(encoding='utf-8')
        repair_note = getattr(args, 'repair_note', '')
        resume_run = getattr(args, 'resume_run', None)
        if repair_note:
            task += '\n人员提供的故障定位提示（不是已完成修改）：\n' + repair_note
        manifest = {'model': args.model, 'base_url': args.base_url,
                        'task': task, 'task_id': task_id, 'stage': stage, 'source_commit': source_commit, 'mode': 'planning-coding-loop',
                        'resume_source_run': resume_run, 'repair_note': repair_note,
                        'limits': {'request_timeout_s': args.request_timeout,
                                   'max_output_tokens': args.max_output_tokens, 'max_seconds': args.max_seconds},
                        'note': '本地模型开发/续修，非性能对比；保留真实源码版本与来源记录'}
        for name in ('harness', 'tasks', 'docs'):
            shutil.copytree(REPO / name, trace.root / 'source' / name,
                            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        base = REPO / 'product'
        base.mkdir(exist_ok=True)
        tools = CodingTools(trace.root / 'workspace' / 'product', trace, stage=stage)
        base_hashes = CodingTools(base, trace).hashes()
        rounds = []
        if resume_run:
            from .finalize_d01 import source_workspace
            origin, origin_initial, origin_hashes, _ = source_workspace(REPO, resume_run, trace, stage=stage)
            if base_hashes != origin_initial and base_hashes != origin_hashes:
                raise ValueError('正式product已经有后续变化，不从旧工作区续修覆盖')
            shutil.copytree(origin / 'workspace/product', tools.root, dirs_exist_ok=True)
            if tools.hashes() != origin_hashes:
                raise ValueError('复制期间来源工作区变化，停止续修')
            manifest['mode'] = 'resumed-planning-coding-loop'
            manifest['resume_source_hashes'] = origin_hashes
            result['resume_source_run'] = resume_run
            for name in ('summary.json', 'manifest.json', 'events.jsonl', 'initial-product-hashes.json'):
                shutil.copyfile(origin / name, trace.root / ('origin-' + name))
        else:
            shutil.copytree(base, tools.root, dirs_exist_ok=True)
        trace.save_json('manifest.json', manifest)
        trace.save_json('initial-product-hashes.json', base_hashes)
        trace.save_json('workspace-initial-hashes.json', tools.hashes())
        shutil.copytree(tools.root, trace.root / 'initial-workspace')
        client.snapshot_metrics('before')
        if resume_run or stage == 'filesystem' or stage in APP_STAGES:
            # Observe inherited or new-stage source as real Harness actions,
            # so the model can incrementally develop without repeated inspection.
            selection = source_selection(stage, tools.hashes())
            trace.event('source_selection', **selection)
            for path in selection['selected_paths']:
                start_line = 1
                while True:
                    if count >= args.max_tools:
                        raise TimeoutError('tool_call_budget_exhausted')
                    count += 1
                    harness_reads += 1
                    observed = tools.call('read_file', {'path': path, 'start_line': start_line},
                                          min(10, remaining()), origin='harness')
                    if observed.get('error'):
                        raise ValueError(observed['error'])
                    start_line = observed['next_start_line']
                    if start_line is None:
                        break
            if count >= args.max_tools:
                raise TimeoutError('tool_call_budget_exhausted')
            count += 1
            automatic_checks += 1
            reason = '续修前重新验收继承的工作区' if resume_run else '新阶段开始前验收现有成品'
            checkpoint(tools, trace, rounds, reason, min(acceptance_timeout(stage), remaining()))
        client.timeout = min(args.request_timeout, remaining())
        if tools.accepted():
            plan = '继承工作区已由Harness重新验收通过，直接保存并提交。'
        else:
            print('正在生成开发计划……', flush=True)
            plan_task = task
            if tools.last_check:
                plan_task += '\n当前真实验收错误：\n' + str(tools.last_check.get('error'))[:1500]
            response = client.chat([{'role': 'system', 'content': '请用中文给出不超过4步、总计不超过120字的简短编码与验收计划。不要复述需求，只规划，不输出代码。'},
                                    {'role': 'user', 'content': plan_task}], max_tokens=256)
            choice = response['choices'][0]
            plan = choice['message'].get('content')
            if choice.get('finish_reason') != 'stop' or not isinstance(plan, str) or not plan.strip():
                raise ValueError('规划未正常完成，查看llm-001.response.body')
        trace.event('plan', content=plan)
        read_guard = ReadLoopGuard()
        check_policy = CheckpointPolicy()
        no_change_guard = NoChangeGuard()
        argument_recovery = ArgumentRecovery() if stage in UI_STAGES else None
        while client.calls < args.max_calls:
            remaining()
            if tools.accepted():
                break
            if count >= args.max_tools:
                raise TimeoutError('tool_call_budget_exhausted')
            client.timeout = min(args.request_timeout, remaining())
            messages = request_messages(task, plan, tools, rounds, trace)
            available = tools.available_tools()
            tool_choice = 'auto'
            if argument_recovery:
                messages, available, tool_choice = argument_recovery.request(messages, available, trace)
            allowed_names = {t['function']['name'] for t in available}
            print(f'正在请求模型{client.calls + 1}，本次等待上限{client.timeout:.0f}秒，'
                  f'输出上限{args.max_output_tokens} token……', flush=True)
            response = client.chat(messages, tools=available, tool_choice=tool_choice, max_tokens=args.max_output_tokens)
            choice = response['choices'][0]
            message = choice['message']
            if choice.get('finish_reason') == 'length':
                trace.event('truncated_generation', step=client.calls)
                if argument_recovery:
                    print('输出截断，下一轮恢复自动工具选择。', flush=True)
                rounds.append([{'role': 'user', 'content': '上次模型输出被截断，未执行其中工具。请每轮只写一个更小的文件，优先最小功能，不要长篇解释。'}])
                continue
            calls = message.get('tool_calls') or []
            if not calls:
                if argument_recovery:
                    print('本轮没有工具调用，下一轮恢复自动工具选择。', flush=True)
                rounds.append([{'role': 'assistant', 'content': message.get('content') or ''},
                               {'role': 'user', 'content': '尚未通过程序验收。请调用工具实际开发并运行run_check，自述完成不能替代验收。'}])
                continue
            group = [{'role': 'assistant', 'content': message.get('content'), 'tool_calls': calls}]
            observations = []
            for call in calls:
                if count >= args.max_tools:
                    raise TimeoutError('tool_call_budget_exhausted')
                count += 1
                name = call.get('function', {}).get('name', '')
                raw = call.get('function', {}).get('arguments', '')
                try:
                    arguments = json.loads(raw)
                except (ValueError, TypeError) as exc:
                    observation = {'error': '工具参数不是有效JSON：' + str(exc)}
                    trace.event('tool', name=name, raw_arguments=raw, status='error', result=observation, files_changed=[])
                else:
                    if name not in allowed_names:
                        observation = {'error': '当前可用工具为' + ','.join(sorted(allowed_names)) + '；完整当前源码已提供，请使用源码推进修改或验收'}
                        trace.event('tool', origin='model', name=name, arguments=arguments, status='error',
                                    result=observation, files_changed=[])
                    else:
                        tool_timeout = acceptance_timeout(stage) if name == 'run_check' else 60
                        observation = tools.call(name, arguments, timeout=min(tool_timeout, remaining()))
                print(f'模型请求{client.calls}，工具{count}：{name}；{str(observation)[:180]}', flush=True)
                observations.append(observation)
                group.append({'role': 'tool', 'tool_call_id': call['id'],
                              'content': json.dumps(observation, ensure_ascii=False)})
            rounds.append(group)
            check_policy.observe(calls, observations)
            if check_policy.due() and count < args.max_tools and not tools.failed_unchanged():
                count += 1
                automatic_checks += 1
                checkpoint(tools, trace, rounds, '两个有效修改或修改后停滞，执行固定验收', min(acceptance_timeout(stage), remaining()))
                check_policy.checked()
                read_guard = ReadLoopGuard()
                if tools.accepted():
                    break
            no_change_guard.observe(calls, observations)
            if argument_recovery:
                argument_recovery.observe(calls, observations)
            repeated = read_guard.observe(calls, tools.hashes())
            if repeated == 2:
                trace.event('repeated_read_warning', identical_rounds=repeated)
                rounds.append([{'role': 'user', 'content':
                    '你已两次读取相同文件版本和范围。真实源码已保留在程序状态，请使用这些内容推进修改或验收。'
                    '若truncated=true，请用next_start_line继续读取尾部，不要再读同一范围。'}])
        remaining()
        if not tools.accepted() and check_policy.pending_write and count < args.max_tools and not tools.failed_unchanged():
            count += 1
            automatic_checks += 1
            checkpoint(tools, trace, rounds, '模型调用预算结束前检查已生成产物', min(acceptance_timeout(stage), remaining()))
            check_policy.checked()
        if not tools.accepted():
            result['status'] = 'budget_exhausted'
            result['stop_reason'] = '未在调用预算内通过浏览器验收'
        else:
            result['acceptance_passed'] = True
            if CodingTools(base, trace).hashes() != base_hashes:
                raise ValueError('运行期间正式product被外部修改，保留工作区结果，取消覆盖')
            shutil.copytree(tools.root, base, dirs_exist_ok=True)
            result['status'] = 'passed_uncommitted'
            git('add', '--', 'product')
            if git('diff', '--cached', '--quiet', check=False).returncode == 1:
                result['product_commit'] = commit('feat: ' + task_id + ' generated by local harness ' + trace.run_id)
            else:
                result['product_commit'] = git('rev-parse', 'HEAD').stdout.strip()
            result['status'] = 'passed'
            trace.event('module_commit', commit=result['product_commit'], product_hashes=tools.hashes())
    except KeyboardInterrupt:
        result['stop_reason'] = 'user_interrupted'
    except Exception as exc:
        if not result['acceptance_passed']:
            result['status'] = 'budget_exhausted' if isinstance(exc, TimeoutError) else 'error'
        result['stop_reason'] = f'{type(exc).__name__}: {exc}'
    finally:
        client.snapshot_metrics('after')
        result.update(llm_calls=client.calls, tool_calls=count, total_tokens=client.total_tokens(),
                      tokenize_calls=getattr(client, 'tokenize_calls', 0),
                      harness_checkpoints=automatic_checks, harness_read_calls=harness_reads,
                      model_tool_calls=count - automatic_checks - harness_reads,
                      latency_s=time.monotonic() - started, check_runs=tools.checks if tools else 0,
                      workspace=str(tools.root) if tools else None, ttft_s=None, tpot_s=None,
                      note=f'仅{task_id}阶段，不代表完整桌面或官方评分；非流式，不是性能基准。')
        trace.event('run_finished', status=result['status'], stop_reason=result.get('stop_reason'))
        trace.summary(result)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0 if result['status'] == 'passed' else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:8103/v1')
    parser.add_argument('--model', default='group3-desktop-fp8')
    parser.add_argument('--stage', choices=tuple(STAGES), default='smoke')
    parser.add_argument('--resume-run', help='从同阶段已有Trace的工作区续修，原运行不改写')
    parser.add_argument('--repair-note', default='', help='人员提供的故障定位文字，保留到manifest；不含预写代码')
    parser.add_argument('--max-calls', type=int, default=16)
    parser.add_argument('--max-tools', type=int, default=30)
    parser.add_argument('--max-seconds', type=float, default=2400)
    parser.add_argument('--request-timeout', type=float, default=600,
                        help='每次模型HTTP请求等待上限（秒），同时受剩余任务预算限制')
    parser.add_argument('--max-output-tokens', type=int, default=1536,
                        help='编码轮单次输出token上限；截断的工具调用不会执行')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.resume_run and args.stage == 'smoke':
        parser.error('当前续修入口不支持smoke')
    if (args.max_calls < 2 or args.max_tools < 1 or args.max_seconds <= 0
            or args.request_timeout <= 0 or args.max_output_tokens < 1):
        parser.error('预算参数无效')
    trace = Trace(args.output or REPO / 'traces' / stage_spec(args.stage).trace_dir)
    print('Trace:', trace.root, flush=True)
    return run(args, trace)


if __name__ == '__main__':
    raise SystemExit(main())
