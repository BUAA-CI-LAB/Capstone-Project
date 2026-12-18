"""Actual files/notes UI interactions, with a read-only FS oracle and D01+D02 regression."""
import argparse
import json
from pathlib import Path
import re
import time
import traceback
import uuid

from .check_filesystem import check as check_fs, api, equal
from .check_two_windows import window


class InteractionLog:
    def __init__(self, result):
        self.result = result

    def do(self, label, operation, *args, **kwargs):
        self.result['current_step'] = label
        event = {'action': label, 'arguments': list(args), 'options': kwargs}
        self.result['ui_actions'].append(event)
        started = time.perf_counter()
        try:
            answer = operation(*args, **kwargs)
            event['status'] = 'ok'
            return answer
        except Exception as exc:
            event.update(status='error', error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            event['latency_ms'] = (time.perf_counter() - started) * 1000


def item(files, name):
    # Scenario names are generated from fixed Chinese names and UUID hex only.
    return files.locator(f'[data-testid="files-item"][data-name="{name}"]')


def error_status(expect, result, locator):
    expect(locator).to_be_visible()
    expect(locator).to_have_attribute('data-state', 'error')
    expect(locator).to_have_text(re.compile(r'\S'))
    result['error_feedback'].append({'step': result['current_step'], 'message': locator.inner_text(),
                                     'state': locator.get_attribute('data-state')})


def exercise(page, result, output):
    from playwright.sync_api import expect
    ui = InteractionLog(result)
    files, notes = window(page, 'files'), window(page, 'notes')
    def launch(app):
        ui.do(app + ':launch', page.locator(f'[data-testid="app-launcher"][data-app-id="{app}"]').click)
    def control(app, name):
        return (files if app == 'files' else notes).get_by_test_id(app + '-' + name)
    def create(name, kind):
        ui.do('files:name:' + name, control('files', 'name').fill, name)
        ui.do('files:create_' + kind, control('files', 'new-' + kind).click)
    def open_file(name):
        launch('files')
        ui.do('files:open:' + name, item(files, name).dblclick)
        expect(notes).to_be_visible()
    def snapshot(filename, paths):
        actual = {path: api(page, result, 'readFile', path) for path in paths}
        (output / filename).write_text(json.dumps({'files': actual}, ensure_ascii=False, indent=2), encoding='utf-8')
        return actual

    namespace = '小组-' + uuid.uuid4().hex[:10]
    folder = '/' + namespace + '/笔记'
    path, alternative = folder + '/会议.txt', folder + '/另存.txt'
    text = '共同文件 ' + uuid.uuid4().hex + '\n中文第一行\n第二行：42。\n'
    copy_text = text + '另存内容\n'
    result['scenario'] = {'namespace': namespace, 'directory': folder, 'paths': [path, alternative]}
    launch('files')
    result['current_step'] = 'files_controls_present'
    for name in ('path', 'go', 'parent', 'name', 'new-directory', 'new-file', 'refresh', 'delete', 'status'):
        if name == 'status':
            expect(control('files', name)).to_have_count(1)
        else:
            expect(control('files', name)).to_be_visible()
    expect(control('files', 'path')).to_have_value('/')
    result['checks'].append('files_controls_present')

    create(namespace, 'directory')
    expect(item(files, namespace)).to_have_attribute('data-type', 'directory')
    ui.do('files:enter_namespace', item(files, namespace).dblclick)
    expect(control('files', 'path')).to_have_value('/' + namespace)
    create('笔记', 'directory')
    ui.do('files:enter_notes_directory', item(files, '笔记').dblclick)
    expect(control('files', 'path')).to_have_value(folder)
    create('会议.txt', 'file')
    expect(item(files, '会议.txt')).to_have_attribute('data-type', 'file')
    equal(api(page, result, 'readFile', path), '', 'UI新建空文件')
    result['checks'].append('ui_create_nested_directories_and_file')

    open_file('会议.txt')
    result['current_step'] = 'notes_controls_and_opened_file'
    for name in ('path', 'editor', 'open', 'save', 'status'):
        if name == 'status':
            expect(control('notes', name)).to_have_count(1)
        else:
            expect(control('notes', name)).to_be_visible()
    expect(control('notes', 'path')).to_have_value(path)
    expect(control('notes', 'editor')).to_have_value('')
    ui.do('notes:edit_multiline', control('notes', 'editor').fill, text)
    ui.do('notes:save', control('notes', 'save').click)
    equal(api(page, result, 'readFile', path), text, 'UI保存必须更新共享fs')
    result['checks'].append('ui_doubleclick_opens_notes_and_save_updates_shared_fs')
    page.screenshot(path=str(output / '01-edited-file.png'))

    ui.do('notes:close', notes.get_by_test_id('window-close').click)
    expect(notes).to_be_hidden()
    open_file('会议.txt')
    expect(control('notes', 'editor')).to_have_value(text)
    result['checks'].append('close_reopen_reads_saved_text')
    ui.do('notes:alternative_path', control('notes', 'path').fill, alternative)
    ui.do('notes:alternative_text', control('notes', 'editor').fill, copy_text)
    ui.do('notes:save_alternative', control('notes', 'save').click)
    equal(api(page, result, 'readFile', alternative), copy_text, 'UI保存新路径')
    launch('files')
    ui.do('files:refresh_after_notes_save', control('files', 'refresh').click)
    expect(item(files, '另存.txt')).to_have_count(1)
    expect(item(files, '另存.txt')).to_be_visible()
    result['checks'].append('notes_new_path_visible_in_files_after_refresh')

    create('会议.txt', 'file')
    error_status(expect, result, control('files', 'status'))
    equal(api(page, result, 'readFile', path), text, '重复新建不能覆盖原文')
    expect(item(files, '会议.txt')).to_have_count(1)
    create('../bad.txt', 'file')
    error_status(expect, result, control('files', 'status'))
    api(page, result, 'readFile', '/' + namespace + '/bad.txt', error=True)
    ui.do('files:parent_for_nonempty_delete', control('files', 'parent').click)
    expect(control('files', 'path')).to_have_value('/' + namespace)
    ui.do('files:select_nonempty_directory', item(files, '笔记').click)
    ui.do('files:delete_nonempty_directory', control('files', 'delete').click)
    error_status(expect, result, control('files', 'status'))
    equal(api(page, result, 'readFile', path), text, '非空目录删除失败后仍保留文件')
    result['checks'].append('ui_duplicate_invalid_name_nonempty_delete_report_errors')
    before = snapshot('virtual-files-before-reload.json', [path, alternative])

    ui.do('page:reload_saved_files', page.reload, timeout=15000)
    launch('files')
    ui.do('files:path_after_reload', control('files', 'path').fill, folder)
    ui.do('files:go_after_reload', control('files', 'go').click)
    expect(control('files', 'path')).to_have_value(folder)
    expect(item(files, '会议.txt')).to_be_visible()
    expect(item(files, '另存.txt')).to_be_visible()
    open_file('会议.txt')
    expect(control('notes', 'path')).to_have_value(path)
    expect(control('notes', 'editor')).to_have_value(text)
    ui.do('notes:open_alternative_path', control('notes', 'path').fill, alternative)
    ui.do('notes:open_alternative', control('notes', 'open').click)
    expect(control('notes', 'editor')).to_have_value(copy_text)
    equal(snapshot('virtual-files-after-reload.json', [path, alternative]), before, '刷新后真实虚拟文件')
    result['checks'].append('reload_and_ui_reopen_preserve_both_files')
    page.screenshot(path=str(output / '02-reloaded-files.png'))

    launch('files')
    ui.do('files:select_original', item(files, '会议.txt').click)
    ui.do('files:delete_original', control('files', 'delete').click)
    expect(item(files, '会议.txt')).to_have_count(0)
    api(page, result, 'readFile', path, error=True)
    launch('notes')
    ui.do('notes:deleted_path', control('notes', 'path').fill, path)
    ui.do('notes:open_deleted_file', control('notes', 'open').click)
    error_status(expect, result, control('notes', 'status'))
    result['checks'].append('ui_delete_shared_file_and_notes_open_reports_missing')
    page.screenshot(path=str(output / '03-deleted-file-error.png'))
    launch('files')
    ui.do('files:select_alternative', item(files, '另存.txt').click)
    ui.do('files:delete_alternative', control('files', 'delete').click)
    expect(files.get_by_test_id('files-item')).to_have_count(0)
    ui.do('files:parent_before_cleanup', control('files', 'parent').click)
    ui.do('files:select_empty_directory', item(files, '笔记').click)
    ui.do('files:delete_empty_directory', control('files', 'delete').click)
    expect(item(files, '笔记')).to_have_count(0)
    ui.do('files:parent_to_root', control('files', 'parent').click)
    ui.do('files:select_namespace', item(files, namespace).click)
    ui.do('files:delete_namespace', control('files', 'delete').click)
    ui.do('page:reload_deleted_files', page.reload, timeout=15000)
    launch('files')
    expect(item(files, namespace)).to_have_count(0)
    api(page, result, 'readFile', path, error=True)
    api(page, result, 'readFile', alternative, error=True)
    result['checks'].append('ui_delete_empty_directories_persists_after_reload')


def check(product, output):
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    result = {'task': 'D03-files-notes', 'passed': False, 'checks': [], 'api_calls': [], 'ui_actions': [],
              'error_feedback': [], 'page_errors': [], 'console_errors': [], 'current_step': 'd01_d02_regression',
              'scope': '实际UI创建/打开/编辑/保存/删除；fs只读核对；未覆盖终端或计算器'}
    try:
        regression = check_fs(product, output / 'regression-filesystem')
        result['regression_passed'] = regression['passed']
        if not regression['passed']:
            raise AssertionError('D01/D02回归失败：' + str(regression.get('error')))
        result['checks'].append('d01_d02_regression_passed')
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, args=['--disable-gpu'])
            try:
                context = browser.new_context(viewport={'width': 1280, 'height': 800}, accept_downloads=False)
                context.route('http://**/*', lambda route: route.abort())
                context.route('https://**/*', lambda route: route.abort())
                context.tracing.start(screenshots=True, snapshots=True, sources=True)
                page = context.new_page()
                page.set_default_timeout(4000)
                page.on('pageerror', lambda e: result['page_errors'].append(str(e)))
                page.on('console', lambda m: result['console_errors'].append(m.text) if m.type == 'error' else None)
                try:
                    page.goto((product / 'index.html').as_uri(), timeout=15000)
                    exercise(page, result, output)
                    if result['page_errors']:
                        raise AssertionError('存在未处理JS异常')
                    result['checks'].append('no_unhandled_js_errors')
                    result['current_step'] = 'completed'
                    result['passed'] = True
                except Exception:
                    try:
                        page.screenshot(path=str(output / 'failure.png'))
                    except Exception:
                        pass
                    raise
                finally:
                    context.tracing.stop(path=str(output / 'browser-trace.zip'))
            finally:
                browser.close()
    except Exception as exc:
        result['passed'] = False
        result['error'] = f'{type(exc).__name__}: {exc}'
        result['traceback'] = traceback.format_exc()
    result['latency_s'] = time.perf_counter() - started
    (output / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--product', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = check(args.product.resolve(), args.output.resolve())
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
