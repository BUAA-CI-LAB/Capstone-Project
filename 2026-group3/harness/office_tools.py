"""Generic office tools confined to the prepared testbed; no Shell or external mail."""
import ast
from datetime import date, timedelta
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
import hashlib
import io
import json
import math
import operator
import os
from pathlib import Path, PurePosixPath
import re
from statistics import median
import tempfile
import time

from .coding_tools import schema, replace_once

STRING = {'type': 'string'}
INTEGER = {'type': 'integer', 'minimum': 0}
OFFICE_TOOLS = [
    schema('list_files', '递归列出testbed下文件与哈希；路径只相对testbed。', {}),
    schema('read_document', '分页读取PDF/Word/Excel/ICS/EML/文本，offset为字符偏移，从0开始；看next_offset续读。', {'path': STRING, 'offset': INTEGER}),
    schema('history_search', '用人名、项目、关键词检索多日对话；可换同义词继续检索，返回原文片段与索引。', {'query': STRING}),
    schema('history_read', '按检索返回的index读取一条完整历史；offset从0开始，按next_offset续读，next_index可读相邻发言。', {'index': INTEGER, 'offset': INTEGER}),
    schema('remember_evidence', '记录简短工作笔记与证据索引；这是模型笔记，不是新事实，后续每轮保留。', {'notes': STRING}),
    schema('calculate', '安全计算数字、四则、sum/min/max/round/mean及数字列表；不执行Python代码。', {'expression': STRING}),
    schema('date_info', '计算ISO日期加减days天并返回星期。', {'iso_date': STRING, 'days': {'type': 'integer'}}),
    schema('write_text', '创建或覆盖data文本/CSV、calendar ICS或emails EML；保留原文件其他信息，必要时优先replace_text。', {'path': STRING, 'content': STRING}),
    schema('replace_text', '仅对文本/ICS/EML做唯一片段替换，SHA256必须匹配，避免重写丢失原记录。',
           {'path': STRING, 'expected_sha256': STRING, 'old': STRING, 'new': STRING}),
    schema('write_docx', '在data下创建/覆盖Word正文段落；关键信息写入段落，不仅放表格。',
           {'path': STRING, 'paragraphs': {'type': 'array', 'items': STRING}}),
    schema('update_spreadsheet', '创建/修改data下xlsx单元格并保留其他内容；sheet为空使用活动表，输出数值写实际值。',
           {'path': STRING, 'sheet': STRING, 'cells': {'type': 'array', 'items': {'type': 'object',
            'properties': {'cell': STRING, 'value': {'type': ['string', 'number', 'boolean', 'null']}},
            'required': ['cell', 'value'], 'additionalProperties': False}}}),
    schema('write_email', '仅生成本地模拟邮件到emails/recipient_name/主题.eml，不联网发送；保留正确邮件头与正文。',
           {key: STRING for key in ('recipient_name', 'sender', 'recipients', 'cc', 'subject', 'body')}),
]


def arithmetic(expression, *, allow_median=False):
    if not isinstance(expression, str) or len(expression) > 2000:
        raise ValueError('arithmetic input too large')
    tree = ast.parse(expression, mode='eval')
    if len(list(ast.walk(tree))) > 500:
        raise ValueError('expression too complex')
    binary = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
              ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow}
    functions = {'sum': sum, 'min': min, 'max': max, 'round': round, 'mean': lambda xs: sum(xs) / len(xs)}
    if allow_median:
        functions['median'] = median
    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, (ast.List, ast.Tuple)):
            return [evaluate(value) for value in node.elts]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return evaluate(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        if isinstance(node, ast.BinOp) and type(node.op) in binary:
            left, right = evaluate(node.left), evaluate(node.right)
            if not all(type(v) in (int, float) and abs(v) <= 1e15 for v in (left, right)):
                raise ValueError('operands must be bounded numbers')
            if isinstance(node.op, ast.Pow) and abs(right) > 20:
                raise ValueError('exponent too large')
            return binary[type(node.op)](left, right)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in functions and not node.keywords:
            return functions[node.func.id](*[evaluate(arg) for arg in node.args])
        raise ValueError('only numeric arithmetic and allowed functions are supported')
    value = evaluate(tree.body)
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('result must be a finite number')
    return value


class OfficeTools:
    def __init__(self, task_dir, trace, history):
        self.task_dir = Path(task_dir).resolve()
        testbed = self.task_dir / 'testbed'
        if not testbed.is_dir() or testbed.is_symlink():
            raise ValueError('prepared testbed missing or symlinked')
        self.root, self.trace, self.history = testbed.resolve(), trace, history
        self.calls = 0
        self.notes = ''

    def path(self, name):
        if not isinstance(name, str) or not name or '\\' in name or ':' in name:
            raise ValueError('use a relative testbed path or /testbed/...')
        if name == '/testbed':
            name = '.'
        elif name.startswith('/testbed/'):
            name = name[len('/testbed/'):]
        relative = PurePosixPath(name)
        if relative.is_absolute() or '..' in relative.parts or any(p.startswith('.') for p in relative.parts):
            raise ValueError('outside or hidden paths forbidden')
        if relative.parts and relative.parts[0] not in ('data', 'calendar', 'emails'):
            raise ValueError('only testbed data/calendar/emails are accessible')
        target = self.root.joinpath(*relative.parts).resolve()
        if not target.is_relative_to(self.root):
            raise ValueError('path escapes testbed')
        return target

    def hashes(self):
        result = {}
        for path in sorted(self.root.rglob('*')):
            if path.is_symlink():
                raise ValueError('symlink in testbed')
            if path.is_file():
                if path.stat().st_size > 20 * 1024 * 1024:
                    raise ValueError('file exceeds 20MiB input limit')
                result[path.relative_to(self.root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        return result

    def _write(self, path, data):
        if len(data) > 5 * 1024 * 1024 or path == self.root:
            raise ValueError('output too large or missing filename')
        path.parent.mkdir(parents=True, exist_ok=True)
        before = path.read_bytes() if path.is_file() else None
        if before != data:
            temp = None
            try:
                with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                    temp = Path(stream.name)
                    stream.write(data)
                os.replace(temp, path)
            finally:
                if temp is not None and temp.exists():
                    temp.unlink()
        return {'path': path.relative_to(self.root).as_posix(), 'bytes': len(data),
                'sha256': hashlib.sha256(data).hexdigest(), 'changed': before != data}

    def read(self, name, offset):
        if type(offset) is not int or offset < 0:
            raise ValueError('offset must be nonnegative')
        path = self.path(name)
        if not path.is_file() or path.stat().st_size > 20 * 1024 * 1024:
            raise ValueError('missing/oversized document')
        suffix = path.suffix.lower()
        if suffix == '.pdf':
            from pypdf import PdfReader
            reader = PdfReader(path)
            text = '\n'.join(f'--- page {i + 1} ---\n' + (page.extract_text() or '') for i, page in enumerate(reader.pages))
        elif suffix == '.docx':
            from docx import Document
            text = '\n'.join(paragraph.text for paragraph in Document(path).paragraphs)
        elif suffix == '.xlsx':
            from openpyxl import load_workbook
            workbook = load_workbook(path, read_only=True, data_only=False)
            try:
                sheet = workbook.active
                if sheet.max_row > 10000 or sheet.max_column > 100:
                    raise ValueError('spreadsheet exceeds 10000x100 limit')
                text = json.dumps({'active_sheet': sheet.title, 'sheet_names': workbook.sheetnames,
                                   'rows': [{'row': index, 'values': list(row)} for index, row in enumerate(sheet.iter_rows(values_only=True), 1)]},
                                  ensure_ascii=False, default=str)
            finally:
                workbook.close()
        elif suffix == '.eml':
            message = BytesParser(policy=policy.default).parsebytes(path.read_bytes())
            part = message.get_body(preferencelist=('plain', 'html'))
            body = part.get_content() if part else (message.get_content() if not message.is_multipart() else '')
            text = '\n'.join(f'{key}: {message.get(key, "")}' for key in ('From', 'To', 'Cc', 'Subject', 'Date')) + '\n\n' + body
        elif suffix in ('.txt', '.md', '.csv', '.json', '.ics', '.html'):
            text = path.read_bytes().decode('utf-8-sig')
        else:
            raise ValueError('unsupported document type: ' + suffix)
        excerpt = text[offset:offset + 6000]
        return {'path': path.relative_to(self.root).as_posix(), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'offset': offset, 'total_chars': len(text), 'text': excerpt,
                'next_offset': offset + len(excerpt) if offset + len(excerpt) < len(text) else None}

    def execute(self, name, args):
        declaration = next((t['function'] for t in OFFICE_TOOLS if t['function']['name'] == name), None)
        if declaration is None or not isinstance(args, dict) or set(args) != set(declaration['parameters']['required']):
            raise ValueError('unknown tool or arguments do not match schema')
        if name == 'list_files':
            files = self.hashes()
            return {'files': [{'path': path, 'sha256': digest, 'bytes': self.path(path).stat().st_size}
                              for path, digest in list(files.items())[:200]], 'total_files': len(files), 'truncated': len(files) > 200}
        if name == 'read_document':
            return self.read(args['path'], args['offset'])
        if name == 'history_search':
            return self.history.search(args['query'])
        if name == 'history_read':
            return self.history.read(args['index'], args['offset'])
        if name == 'remember_evidence':
            if not isinstance(args['notes'], str) or len(args['notes']) > 4000:
                raise ValueError('working notes must be <=4000 characters')
            self.notes = args['notes']
            return {'saved': True, 'note': 'Model-authored working notes; source evidence still required.'}
        if name == 'calculate':
            return {'result': arithmetic(args['expression'])}
        if name == 'date_info':
            if type(args['days']) is not int or abs(args['days']) > 36600:
                raise ValueError('days outside supported range')
            value = date.fromisoformat(args['iso_date']) + timedelta(days=args['days'])
            return {'date': value.isoformat(), 'weekday': value.strftime('%A')}
        if name == 'write_email':
            for key in ('recipient_name', 'subject'):
                if not isinstance(args[key], str) or not args[key].strip():
                    raise ValueError('recipient name and subject required')
            if any(ch in args['recipient_name'] for ch in '/\\:') or args['recipient_name'].startswith('.'):
                raise ValueError('recipient_name must be one directory name')
            filename = re.sub(r'[<>:"/\\|?*]', '_', args['subject']) + '.eml'
            target = self.path('emails/' + args['recipient_name'] + '/' + filename)
            message = EmailMessage()
            for field, key in [('From', 'sender'), ('To', 'recipients'), ('Subject', 'subject')]:
                message[field] = args[key]
            if args['cc']:
                message['Cc'] = args['cc']
            message.set_content(args['body'])
            return self._write(target, message.as_bytes(policy=policy.SMTP))
        path = self.path(args['path'])
        if name in ('write_text', 'replace_text'):
            if path.suffix.lower() not in ('.txt', '.md', '.csv', '.json', '.ics', '.eml', '.html'):
                raise ValueError('only plain document/ICS/EML formats supported here')
            if name == 'replace_text':
                old = path.read_bytes()
                if hashlib.sha256(old).hexdigest() != args['expected_sha256']:
                    raise ValueError('stale expected_sha256')
                content = replace_once(old.decode('utf-8'), args['old'], args['new'])
            else:
                content = args['content']
            if not isinstance(content, str):
                raise ValueError('content must be text')
            if path.suffix.lower() == '.ics' and ('BEGIN:VCALENDAR' not in content or 'END:VCALENDAR' not in content):
                raise ValueError('ICS must preserve calendar wrapper')
            return self._write(path, content.encode('utf-8'))
        if not path.relative_to(self.root).as_posix().startswith('data/'):
            raise ValueError('Word/Excel outputs belong under data/')
        output = io.BytesIO()
        if name == 'write_docx' and path.suffix.lower() == '.docx':
            from docx import Document
            if not isinstance(args['paragraphs'], list) or not all(isinstance(p, str) for p in args['paragraphs']):
                raise ValueError('paragraphs must be strings')
            document = Document()
            for paragraph in args['paragraphs']:
                document.add_paragraph(paragraph)
            document.save(output)
        elif name == 'update_spreadsheet' and path.suffix.lower() == '.xlsx':
            from openpyxl import Workbook, load_workbook
            workbook = load_workbook(path) if path.exists() else Workbook()
            try:
                sheet = args['sheet']
                if sheet:
                    current = workbook[sheet] if sheet in workbook.sheetnames else workbook.create_sheet(sheet)
                    workbook.active = workbook.sheetnames.index(sheet)
                else:
                    current = workbook.active
                if not isinstance(args['cells'], list) or len(args['cells']) > 1000:
                    raise ValueError('cells must contain <=1000 updates')
                for cell in args['cells']:
                    if set(cell) != {'cell', 'value'} or not re.fullmatch(r'[A-Za-z]{1,3}[1-9][0-9]{0,5}', cell['cell']):
                        raise ValueError('invalid cell update')
                    if cell['value'] is not None and type(cell['value']) not in (str, int, float, bool):
                        raise ValueError('cell value must be scalar')
                    current[cell['cell']] = cell['value']
                workbook.save(output)
            finally:
                workbook.close()
        else:
            raise ValueError('tool/output extension mismatch')
        return self._write(path, output.getvalue())

    def call(self, name, args, *, origin='model'):
        self.calls += 1
        started = time.monotonic()
        before = self.hashes()
        self.trace.event('tool_start', name=name, arguments=args, origin=origin)
        try:
            result = self.execute(name, args)
            status = 'ok'
        except Exception as exc:
            result, status = {'error': f'{type(exc).__name__}: {exc}'}, 'error'
        after = self.hashes()
        changed = {path: digest for path, digest in after.items() if before.get(path) != digest}
        self.trace.event('tool', name=name, arguments=args, result=result, status=status, origin=origin,
                         latency_s=time.monotonic() - started, changed_files=changed)
        return result
