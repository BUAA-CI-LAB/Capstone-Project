"""Offline S03 checks. Create data via UI, read it back via UI and FS."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import traceback
import uuid

from .check_ui_shell import check as shell_check, launcher
from .check_two_windows import window
from .check_files_notes import item
from .check_filesystem import api, equal


def pdf_bytes():
    objects = [b'<< /Type /Catalog /Pages 2 0 R >>',
               b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
               b'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Resources << >> >>']
    data = b'%PDF-1.4\n'
    offsets = []
    for number, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data += f'{number} 0 obj\n'.encode() + obj + b'\nendobj\n'
    start = len(data)
    data += b'xref\n0 4\n0000000000 65535 f \n'
    for offset in offsets:
        data += f'{offset:010d} 00000 n \n'.encode()
    return data + f'trailer\n<< /Root 1 0 R /Size 4 >>\nstartxref\n{start}\n%%EOF\n'.encode()


def exercise(page, result, output, stage):
    from playwright.sync_api import expect
    files = window(page, 'files')
    notes = window(page, 'notes')
    def control(key):
        return files.get_by_test_id('files-' + key)

    def step(name):
        result['current_step'] = name

    def status(error=False):
        box = control('status')
        expect(box).to_have_attribute('data-state', 'error' if error else 'ok')
        if error:
            expect(box).to_be_visible()
            if not box.inner_text().strip():
                raise AssertionError('缺少错误说明')

    def go(path):
        control('path').fill(path)
        control('go').click()
        expect(control('path')).to_have_value(path)
        status()

    def create(name, kind):
        control('name').fill(name)
        control('new-' + kind).click()
        expect(item(files, name)).to_be_visible()

    def operate(name, action, value, error=False):
        item(files, name).click()
        control('name' if action == 'rename' else 'destination').fill(value)
        control(action).click()
        status(error)
        if error:
            expect(item(files, name)).to_be_visible()
        else:
            expect(item(files, name)).to_have_count(0)

    def save(text):
        notes.get_by_test_id('notes-editor').fill(text)
        notes.get_by_test_id('notes-save').click()
        expect(notes.get_by_test_id('notes-status')).to_have_attribute('data-state', 'ok')
        notes.get_by_test_id('window-close').click()

    def upload(name, mime, data, drop=False, error=False):
        step('导入 ' + name + (' 预期拒绝' if error else ''))
        if error:
            control('refresh').click()
            status()
        if drop:
            transfer = page.evaluate_handle("""([name,mime,bytes]) => {
                const dt = new DataTransfer();
                dt.items.add(new File([new Uint8Array(bytes)],name,{type:mime}));
                return dt;
            }""", [name, mime, list(data)])
            try:
                for event in ('dragover', 'drop'):
                    control('list').dispatch_event(event, {'dataTransfer': transfer})
            finally:
                transfer.dispose()
        else:
            control('upload').set_input_files({'name': name, 'mimeType': mime, 'buffer': data})
        if not error:
            expect(item(files, name)).to_be_visible()
        status(error)

    def download(name, original):
        step('下载校验 ' + name)
        item(files, name).click()
        with page.expect_download(timeout=8000) as info:
            control('download').click()
        file = info.value
        equal(file.suggested_filename, name, '下载名称')
        data = file.path().read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        result['downloads'].append({'name': name, 'bytes': len(data), 'sha256': digest})
        equal(digest, hashlib.sha256(original).hexdigest(), '下载字节不一致')

    def reload_files():
        page.reload()
        launcher(page, 'files').click()

    step('移动和改名控件')
    launcher(page, 'files').click()
    for key in ('rename', 'move', 'destination'):
        expect(control(key)).to_be_visible()
    token = uuid.uuid4().hex[:6]
    folder = '课程' + token
    create(folder, 'directory')
    create('归档', 'directory')
    go('/' + folder)
    create('原文.txt', 'file')
    create('占用.txt', 'file')
    item(files, '原文.txt').dblclick()
    text = '保留正文 ' + token
    save(text)
    step('文件同名保护与跨目录移动')
    operate('原文.txt', 'rename', '占用.txt', True)
    equal(api(page, result, 'readFile', '/' + folder + '/占用.txt'), '', '同名目标保护')
    operate('原文.txt', 'rename', '新名.txt')
    operate('新名.txt', 'move', '/归档')
    go('/')
    step('目录嵌套与循环保护')
    operate('归档', 'move', '/归档', True)
    operate('归档', 'move', '/' + folder)
    go('/' + folder)
    operate('归档', 'rename', '资料')
    go('/')
    dest = '/' + folder + '/资料'
    operate(folder, 'move', dest, True)
    reload_files()
    go(dest)
    expect(item(files, '新名.txt')).to_be_visible()
    equal(api(page, result, 'readFile', dest + '/新名.txt'), text, '目录移动后保留正文')
    page.screenshot(path=str(output / 'move.png'))
    result['checks'].append('rename_move_collision_cycle_reload')
    if stage == 'file-move':
        return

    step('文本导入下载控件')
    expect(control('upload')).to_have_count(1)
    expect(control('download')).to_be_visible()
    data = ('课程资料\n复习 ' + token + '\n').encode()
    upload('计划.txt', 'text/plain', data)
    upload('计划.txt', 'text/plain', b'bad', error=True)
    download('计划.txt', data)
    upload('拒绝.exe', 'application/octet-stream', b'test', error=True)
    expect(item(files, '拒绝.exe')).to_have_count(0)
    md = b'# Markdown\n\n- note\n'
    upload('笔记.md', 'text/markdown', md, drop=True)
    reload_files()
    go(dest)
    download('笔记.md', md)
    item(files, '计划.txt').dblclick()
    expect(notes.get_by_test_id('notes-editor')).to_have_value(data.decode())
    save(text)
    download('计划.txt', text.encode())
    page.screenshot(path=str(output / 'text.png'))
    result['checks'].append('import_drag_drop_edit_download_reload')
    if stage == 'file-text':
        return

    pdf = pdf_bytes()
    png = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=')
    upload('课件.pdf', 'application/pdf', pdf)
    upload('课件.pdf', 'application/pdf', pdf, error=True)
    upload('图片.png', 'image/png', png, drop=True)
    upload('超限.pdf', 'application/pdf', pdf + bytes(20 * 1024 * 1024), error=True)
    expect(item(files, '超限.pdf')).to_have_count(0)
    step('IndexedDB 中核对 PDF 和 PNG Blob')
    sizes = page.evaluate("""async () => {
        const request = r => new Promise((resolve,reject)=>{
            r.onsuccess=()=>resolve(r.result); r.onerror=()=>reject(r.error);
        });
        const sizes=[];
        function collect(v) {
            if (v instanceof Blob) sizes.push(v.size);
            else if (v && typeof v==='object' && !ArrayBuffer.isView(v))
                Object.values(v).forEach(collect);
        }
        for (const meta of await indexedDB.databases()) {
            const db=await request(indexedDB.open(meta.name));
            try {
                for (const name of db.objectStoreNames)
                    collect(await request(db.transaction(name).objectStore(name).getAll()));
            } finally {db.close();}
        }
        return sizes;
    }""")
    result['blob_sizes'] = sizes
    if len(pdf) not in sizes or len(png) not in sizes:
        raise AssertionError('IndexedDB 缺少与导入文件匹配的 Blob')
    api(page, result, 'readFile', dest + '/课件.pdf', error=True)
    operate('课件.pdf', 'rename', '讲义.pdf')
    operate('讲义.pdf', 'move', '/')
    reload_files()
    download('讲义.pdf', pdf)
    go(dest)
    download('图片.png', png)
    page.screenshot(path=str(output / 'media.png'))
    item(files, '图片.png').click()
    control('delete').click()
    expect(item(files, '图片.png')).to_have_count(0)
    reload_files()
    go(dest)
    expect(item(files, '图片.png')).to_have_count(0)
    download('计划.txt', text.encode())
    result['checks'].append('blob_storage_size_limit_move_download_delete')


def check(product, output, stage):
    output.mkdir(parents=True, exist_ok=False)
    result = dict(task='S03-' + stage, passed=False, checks=[], downloads=[], api_calls=[],
                  current_step='S02-ui-shell', page_errors=[])
    try:
        old = shell_check(product, output / 'regression-shell')
        if not old['passed']:
            raise AssertionError('旧桌面回归失败 ' + str(old.get('error')))
        result['checks'].append('D01_D04_and_ui_shell')
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, args=['--disable-gpu'])
            try:
                context = browser.new_context(offline=True, accept_downloads=True,
                                              viewport={'width':1280,'height':800})
                context.tracing.start(screenshots=True, snapshots=True)
                page = context.new_page()
                page.set_default_timeout(6000)
                page.on('pageerror', lambda e: result['page_errors'].append(str(e)))
                try:
                    page.goto((product / 'index.html').as_uri())
                    exercise(page, result, output, stage)
                    if result['page_errors']:
                        raise AssertionError(result['page_errors'])
                except Exception:
                    page.screenshot(path=str(output / 'failure.png'))
                    raise
                finally:
                    context.tracing.stop(path=str(output / 'browser-trace.zip'))
            finally:
                browser.close()
        result.update(passed=True, current_step='completed')
    except Exception as exc:
        result['error'] = f"{result['current_step']} {type(exc).__name__}: {exc}"
        result['traceback'] = traceback.format_exc()
    (output / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result


def main(stage):
    parser = argparse.ArgumentParser()
    parser.add_argument('--product', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = check(args.product.resolve(), args.output.resolve(), stage)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result['passed'] else 1
