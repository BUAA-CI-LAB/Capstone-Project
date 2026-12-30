"""Product file capabilities, bounded shell utilities and browser acceptance."""
import hashlib
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from .stages import stage_spec
from .source_policy import APP_STAGES, UI_STAGES
from .shell_tools import shell_command

REPO = Path(__file__).resolve().parents[1]


def run_acceptance(command, timeout):
    """Timeout kills only the acceptance subprocess group we just created."""
    process = subprocess.Popen(command, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               start_new_session=(os.name == 'posix'))
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        try:
            if os.name == 'posix':
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        except ProcessLookupError:
            pass
        stdout, stderr = process.communicate()
        exc.stdout, exc.stderr = stdout, stderr
        raise
    return subprocess.CompletedProcess(command, process.returncode,
                                       stdout.decode('utf-8', errors='replace'),
                                       stderr.decode('utf-8', errors='replace'))


def schema(name, description, props):
    return {'type': 'function', 'function': {'name': name, 'description': description,
        'parameters': {'type': 'object', 'properties': props, 'required': list(props), 'additionalProperties': False}}}


TOOLS = [
    schema('list_files', '列出当前产物文件。', {}),
    schema('read_file', '按1起始行号读取产物文件，最多80行；超长内容会截断。', {'path': {'type': 'string'}, 'start_line': {'type': 'integer', 'minimum': 1}}),
    schema('write_file', '用完整UTF-8内容创建或替换产物文件。参数只能是path（相对product的文件路径）和content（完整文件字符串）；两者必填，不要Markdown围栏。', {'path': {'type': 'string'}, 'content': {'type': 'string'}}),
    schema('replace_text', '小范围修改优先用此工具：当前版本SHA256须匹配，old文本须在文件中唯一出现；只替换这一处。',
           {'path': {'type': 'string'}, 'expected_sha256': {'type': 'string'},
            'old': {'type': 'string'}, 'new': {'type': 'string'}}),
    schema('run_check', '运行当前阶段的固定浏览器验收，返回真实结果和截图路径。失败后修复再测。', {}),
    schema('run_shell', '在product工作目录执行只读命令：pwd、ls [-la] [相对目录]、wc [-l] 文件、head 文件、tail 文件、grep [-n] 字面关键词 文件（例如 grep -n needle sample.txt）。输出限长，写文件使用write_file/replace_text，浏览器验收使用run_check。', {'command': {'type':'string'}}),
]


def replace_once(text, old, new):
    if not isinstance(old, str) or not old or not isinstance(new, str):
        raise ValueError('old须为非空文本，new须为文本')
    matches = text.count(old)
    if matches != 1:
        raise ValueError(f'old文本必须唯一匹配，实际{matches}处；请使用包含上下文的准确片段')
    return text.replace(old, new, 1)


class ToolArgumentError(ValueError):
    def __init__(self, name, args, expected):
        self.expected = sorted(expected)
        self.received = sorted(args) if isinstance(args, dict) else None
        self.missing = sorted(set(expected) - set(args)) if isinstance(args, dict) else self.expected
        self.unexpected = sorted(set(args) - set(expected)) if isinstance(args, dict) else []
        super().__init__(f'{name} 参数字段不符；必须恰好提供 {self.expected}，'
                         f'实际字段={self.received if self.received is not None else type(args).__name__}，'
                         f'缺少={self.missing}，多余={self.unexpected}。'
                         '请根据工具schema修正字段名及值；此次没有执行工具。')


class CodingTools:
    def __init__(self, root, trace, stage='smoke'):
        self.checker = stage_spec(stage).checker
        self.stage = stage
        self.root, self.trace = Path(root).resolve(), trace
        self.root.mkdir(parents=True, exist_ok=True)
        self.checks = 0
        self.last_check = None
        self.last_check_hashes = None
        self.written = {}
        self.reads = {}
        self.source_memory = {}
        self.recent_actions = []
        self.ui_shell_version = None
        self.ui_shell_queries = {}
        self.ui_shell_observation = None
        self.ui_shell_limited = False

    def sync_ui_shell_version(self, hashes):
        if self.stage in UI_STAGES and hashes != self.ui_shell_version:
            self.ui_shell_version = hashes
            self.ui_shell_queries.clear()
            self.ui_shell_observation = None
            self.ui_shell_limited = False

    def note_ui_shell(self, args, result):
        command = args.get('command', '') if isinstance(args, dict) else ''
        if not isinstance(command, str):
            return
        normalized = ' '.join(command.split())
        # The shell utility already maps these spellings to the same ls -la.
        if normalized in ('ls', 'ls -l', 'ls -a', 'ls -la', 'ls -al',
                          'ls .', 'ls -l .', 'ls -a .', 'ls -la .', 'ls -al .'):
            normalized = 'ls .'
        self.ui_shell_queries[normalized] = self.ui_shell_queries.get(normalized, 0) + 1
        self.ui_shell_observation = {'command': command, 'exit_code': result.get('exit_code'),
                                     'stdout': str(result.get('stdout', ''))[:1200],
                                     'stderr': str(result.get('stderr', ''))[:400],
                                     'error': result.get('error')}
        if self.ui_shell_queries[normalized] >= 2:
            self.ui_shell_limited = True
            self.trace.event('shell_loop_guard', command=normalized, repeats=self.ui_shell_queries[normalized],
                             action='omit_run_shell_until_product_changes')

    def sources(self):
        """Only text actually read/written by tools, invalidated by file version."""
        hashes = self.hashes()
        sources = []
        for path, entry in sorted(self.source_memory.items()):
            if hashes.get(path) != entry['sha256']:
                continue
            spans = []
            for number, text in sorted(entry['lines'].items()):
                if spans and number == spans[-1]['end_line'] + 1:
                    spans[-1]['content'] += '\n' + text
                    spans[-1]['end_line'] = number
                else:
                    spans.append({'start_line': number, 'end_line': number, 'content': text})
            sources.append({'path': path, 'sha256': entry['sha256'],
                            'complete': len(entry['lines']) == entry['total_lines'], 'ranges': spans})
        return sources

    def available_tools(self):
        sources = self.sources()
        hashes = self.hashes()
        fully_present = bool(hashes) and {s['path'] for s in sources if s['complete']} == set(hashes)
        result = [tool for tool in TOOLS if not fully_present or tool['function']['name'] in ('write_file', 'replace_text', 'run_check', 'run_shell')]
        # request_messages already includes the complete current file list and
        # hashes. This application stage kept spending model rounds relisting it.
        if self.stage in APP_STAGES:
            result = [tool for tool in result if tool['function']['name'] != 'list_files']
            complete = {source['path'] for source in sources if source['complete']}
            readable = sorted(set(hashes) - complete)
            narrowed = []
            for tool in result:
                if tool['function']['name'] == 'read_file':
                    if not readable or self.stage == 'restore':
                        continue
                    tool = copy.deepcopy(tool)
                    tool['function']['parameters']['properties']['path']['enum'] = readable
                    tool['function']['description'] = '仅读取path枚举中的尚未完整提供文件；其他当前源码已在source_memory，不重复读取。'
                narrowed.append(tool)
            result = narrowed
        if self.failed_unchanged():
            result = [tool for tool in result if tool['function']['name'] != 'run_check']
        self.sync_ui_shell_version(hashes)
        if self.stage in UI_STAGES and self.ui_shell_limited:
            result = [tool for tool in result if tool['function']['name'] != 'run_shell']
        return result

    def failed_unchanged(self):
        return bool(self.last_check and self.last_check.get('passed') is False
                    and self.hashes() == self.last_check_hashes)

    def progress(self):
        """Facts persist outside model history; a write is not a semantic completion."""
        hashes = self.hashes()
        progress = {'files': [{'path': name, 'sha256': digest, 'writes_this_run': self.written.get(name, 0),
                           'read_ranges_this_version': self.reads.get(name, {}).get('ranges', [])
                           if self.reads.get(name, {}).get('sha256') == digest else []}
                          for name, digest in hashes.items()],
                'recent_actions': self.recent_actions[-6:], 'check_runs': self.checks,
                'note': '文件存在或写入成功不代表功能完成；以当前文件的浏览器验收为准'}
        self.sync_ui_shell_version(hashes)
        if self.stage in UI_STAGES and self.ui_shell_observation is not None:
            progress['latest_shell_observation'] = self.ui_shell_observation
            if self.ui_shell_limited:
                progress['shell_feedback'] = '相同版本已重复执行等价Shell命令。文件清单和上次输出已提供；请查询缺失源码或直接修复，再验收。实际文件变更后Shell恢复。'
        return progress

    def path(self, name):
        if not isinstance(name, str) or not name or '\\' in name:
            raise ValueError('使用product内的正斜杠相对路径')
        relative = Path(name)
        if relative.is_absolute() or any(p in ('..', '.') or p.startswith('.') for p in relative.parts):
            raise ValueError('禁止绝对路径、上级目录和隐藏路径')
        target = (self.root / relative).resolve()
        if not target.is_relative_to(self.root) or target == self.root:
            raise ValueError('路径超出产物目录')
        probe = self.root
        for part in relative.parts:
            probe = probe / part
            if probe.is_symlink():
                raise ValueError('不允许通过符号链接访问文件')
        return target

    def hashes(self):
        result = {}
        for file in sorted(self.root.rglob('*')):
            if file.is_symlink():
                raise ValueError('产物含符号链接')
            if file.is_file():
                result[file.relative_to(self.root).as_posix()] = hashlib.sha256(file.read_bytes()).hexdigest()
        return result

    def accepted(self):
        return bool(self.last_check and self.last_check.get('passed') is True
                    and self.hashes() == self.last_check_hashes)

    def execute(self, name, args, timeout=60):
        specs = {t['function']['name']: t['function']['parameters']['properties'] for t in TOOLS}
        if name not in specs:
            raise ValueError(f'未知工具：{name}')
        if not isinstance(args, dict) or set(args) != set(specs[name]):
            raise ToolArgumentError(name, args, specs[name])
        if name == 'list_files':
            return {'files': list(self.hashes())}
        if name == 'run_shell':
            return shell_command(self.root, self.path, args['command'], timeout)
        if name == 'read_file':
            if type(args['start_line']) is not int or args['start_line'] < 1:
                raise ValueError('start_line必须是正整数')
            text = self.path(args['path']).read_text(encoding='utf-8')
            lines = text.splitlines()
            start = args['start_line'] - 1
            selected = []
            for line in lines[start:start + 80]:
                if len('\n'.join(selected + [line])) > 4000:
                    if not selected:
                        raise ValueError('单行超过4000字符，请先把产物代码拆成可读短行')
                    break
                selected.append(line)
            chunk = '\n'.join(selected)
            next_line = start + len(selected) + 1
            return {'path': args['path'], 'start_line': start + 1, 'total_lines': len(lines),
                    'content': chunk, 'returned_lines': len(selected),
                    'truncated': next_line <= len(lines),
                    'next_start_line': next_line if next_line <= len(lines) else None}
        if name in ('write_file', 'replace_text'):
            target = self.path(args['path'])
            if target.suffix.lower() not in ('.html', '.css', '.js', '.json', '.txt'):
                raise ValueError('此阶段只允许html/css/js/json/txt')
            before_bytes = target.read_bytes() if target.is_file() else None
            before_hash = hashlib.sha256(before_bytes).hexdigest() if before_bytes is not None else None
            if name == 'replace_text':
                if before_bytes is None or args['expected_sha256'] != before_hash:
                    raise ValueError('expected_sha256与当前文件版本不符，未修改文件')
                content = replace_once(before_bytes.decode('utf-8'), args['old'], args['new'])
            else:
                content = args['content']
            if not isinstance(content, str) or len(content.encode('utf-8')) > 200000:
                raise ValueError('content必须是小于200KB的字符串')
            target.parent.mkdir(parents=True, exist_ok=True)
            if before_bytes == content.encode('utf-8'):
                return {'path': args['path'], 'bytes': len(before_bytes), 'sha256': before_hash,
                        'before_sha256': before_hash, 'changed': False,
                        'warning': '内容与当前版本完全相同，没有改动；请具体修复或验收，不要重复提交同一内容'}
            temp = None
            try:
                with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
                    temp = Path(stream.name)
                    stream.write(content.encode('utf-8'))
                os.replace(temp, target)
            finally:
                if temp is not None and temp.exists():
                    temp.unlink()
            return {'path': args['path'], 'bytes': target.stat().st_size,
                    'sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
                    'before_sha256': before_hash, 'changed': True}
        self.checks += 1
        self.last_check = None
        self.last_check_hashes = None
        output = self.trace.root / f'check-{self.checks:03d}'
        try:
            done = run_acceptance([sys.executable, '-m', self.checker, '--product', str(self.root),
                                   '--output', str(output)], timeout=timeout)
            (self.trace.root / f'check-{self.checks:03d}.stdout.txt').write_text(done.stdout, encoding='utf-8')
            (self.trace.root / f'check-{self.checks:03d}.stderr.txt').write_text(done.stderr, encoding='utf-8')
            result_file = output / 'result.json'
            result = json.loads(result_file.read_text(encoding='utf-8')) if result_file.is_file() else {'passed': False, 'error': done.stderr[-3000:]}
            result['exit_code'] = done.returncode
            result['passed'] = result.get('passed') is True and done.returncode == 0
        except subprocess.TimeoutExpired as exc:
            for suffix, data in [('stdout', exc.stdout), ('stderr', exc.stderr)]:
                self.trace.save_bytes(f'check-{self.checks:03d}.{suffix}.partial', data or b'')
            result = {'passed': False, 'error': 'browser_check_timeout', 'exit_code': None}
        self.last_check = result
        self.last_check['traceback_tail'] = result.get('traceback', '')[-2000:]
        self.last_check_hashes = self.hashes()
        return {'passed': result['passed'], 'checks': result.get('checks', []), 'error': result.get('error'),
                'current_step': result.get('current_step'), 'traceback_tail': self.last_check['traceback_tail'],
                'exit_code': result['exit_code'], 'artifacts': str(output)}

    def call(self, name, args, timeout, origin='model'):
        start = time.monotonic()
        before = self.hashes()
        self.trace.event('tool_start', name=name, arguments=args, origin=origin)
        try:
            self.sync_ui_shell_version(before)
            if name == 'run_shell' and origin == 'model' and self.stage in UI_STAGES and self.ui_shell_limited:
                raise ValueError('shell_loop_guard: 同版本重复Shell查询已提供结果，请根据现有源码推进修改')
            if name == 'run_check' and origin == 'model' and self.failed_unchanged():
                raise ValueError('repair_required_before_recheck: 同一版本已验收失败，请先修改代码，再重新验收')
            if name == 'read_file' and origin == 'model' and self.stage in APP_STAGES and isinstance(args, dict):
                path = self.path(args.get('path')).relative_to(self.root).as_posix()
                if path in {source['path'] for source in self.sources() if source['complete']}:
                    raise ValueError('source_already_in_memory: 此文件当前完整源码已在source_memory，请直接修改或根据实际错误验收，不重复读取')
            result = self.execute(name, args, timeout)
            status = 'error' if name == 'run_shell' and result.get('error') else 'ok'
        except ToolArgumentError as exc:
            result = {'error': str(exc), 'error_code': 'tool_argument_schema_mismatch',
                      'expected_fields': exc.expected, 'received_fields': exc.received,
                      'missing_fields': exc.missing, 'unexpected_fields': exc.unexpected}
            status = 'error'
        except (ValueError, OSError, TypeError) as exc:
            result, status = {'error': f'{type(exc).__name__}: {exc}'}, 'error'
        after = self.hashes()
        if name == 'run_shell' and origin == 'model' and self.stage in UI_STAGES and not self.ui_shell_limited:
            self.note_ui_shell(args, result)
        changed = [name for name in after if before.get(name) != after[name]]
        action = {'tool': name, 'status': status}
        if isinstance(args, dict) and isinstance(args.get('path'), str):
            action['path'] = args['path'][:160]
        if name in ('write_file', 'replace_text') and status == 'ok':
            self.written[args['path']] = self.written.get(args['path'], 0) + 1
            action['sha256'] = result['sha256']
            path = self.path(args['path']).relative_to(self.root).as_posix()
            action['changed'] = result['changed']
            lines = self.path(args['path']).read_text(encoding='utf-8').splitlines()
            self.source_memory[path] = {'sha256': result['sha256'], 'total_lines': len(lines),
                                        'lines': dict(enumerate(lines, 1))}
        if name == 'read_file' and status == 'ok':
            path = self.path(args['path']).relative_to(self.root).as_posix()
            digest = after[path]
            entry = self.reads.setdefault(path, {'sha256': digest, 'ranges': []})
            if entry['sha256'] != digest:
                entry.update(sha256=digest, ranges=[])
            if result['returned_lines']:
                span = [result['start_line'], result['start_line'] + result['returned_lines'] - 1]
                if span not in entry['ranges']:
                    entry['ranges'].append(span)
                    entry['ranges'] = entry['ranges'][-4:]
            action.update(start_line=result['start_line'], next_start_line=result['next_start_line'])
            cache = self.source_memory.setdefault(path, {'sha256': digest,
                        'total_lines': result['total_lines'], 'lines': {}})
            if cache['sha256'] != digest:
                cache.update(sha256=digest, total_lines=result['total_lines'], lines={})
            if result['returned_lines']:
                for number, line in enumerate(result['content'].split('\n'), result['start_line']):
                    cache['lines'][number] = line
        if 'error' in result and result['error']:
            action['error'] = str(result['error'])[:240]
        if result.get('warning'):
            action['warning'] = str(result['warning'])[:240]
        if name == 'run_check':
            action['passed'] = result.get('passed', False)
        self.recent_actions.append(action)
        self.recent_actions = self.recent_actions[-6:]
        self.trace.event('tool', name=name, arguments=args, result=result, status=status, origin=origin,
                         duration_s=time.monotonic() - start, files_changed=changed,
                         exit_code=result.get('exit_code'))
        return result
