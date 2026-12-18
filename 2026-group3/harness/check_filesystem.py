"""D02 public data API acceptance plus D01 regression; not an app UI test."""
import argparse
import json
from pathlib import Path
import time
import traceback
import uuid

from .check_window_snap import check as check_snap


CALL_JS = '''({method, args}) => {
    try {
        const fs = window.Desktop?.fs;
        if (!fs || typeof fs[method] !== 'function') throw new Error('missing fs API: ' + method);
        const value = fs[method](...args);
        if (value && typeof value.then === 'function') throw new Error('fs API must be synchronous');
        return {ok: true, value: value === undefined ? null : value};
    } catch (e) {
        return {ok: false, error: String(e?.message || ''), name: String(e?.name || '')};
    }
}'''


def api(page, result, method, *args, error=False):
    started = time.perf_counter()
    observed = page.evaluate(CALL_JS, {'method': method, 'args': list(args)})
    result['api_calls'].append({'method': method, 'arguments': list(args), 'response': observed,
                                'expected_error': error, 'latency_ms': (time.perf_counter() - started) * 1000})
    if error:
        if observed.get('ok') is not False or not observed.get('error', '').strip():
            raise AssertionError(f'{method}{args}: 应明确报错，实际{observed}')
    elif observed.get('ok') is not True:
        raise AssertionError(f'{method}{args}: {observed}')
    return observed.get('value')


def entries(value, parent):
    if not isinstance(value, list):
        raise AssertionError('list须返回直接子项数组')
    seen = set()
    for item in value:
        if not isinstance(item, dict):
            raise AssertionError('目录项须为对象')
        name = item.get('name')
        if (not isinstance(name, str) or not name or '/' in name or '\\' in name or name in ('.', '..')
                or name in seen or item.get('path') != parent.rstrip('/') + '/' + name
                or item.get('type') not in ('directory', 'file')):
            raise AssertionError('目录项name/path/type错误或出现重复、非直接子项：' + repr(item))
        seen.add(name)
    return {item['name']: item for item in value}


def equal(actual, expected, message):
    if actual != expected:
        raise AssertionError(f'{message}: expected={expected!r}, actual={actual!r}')


def wait_api(page):
    page.wait_for_function("() => ['list','readFile','writeFile','mkdir','remove'].every(k => typeof window.Desktop?.fs?.[k] === 'function')",
                           timeout=4000)


def exercise(page, result, output):
    """Use the public API, never inject underlying FS state or fake app clicks."""
    namespace = '/验收-' + uuid.uuid4().hex[:10]
    folder = namespace + '/笔记'
    path, empty = folder + '/会议.txt', folder + '/empty.txt'
    content = '小组桌面文件测试 ' + uuid.uuid4().hex + '\n第二行：中文与标点。\n'
    updated = content + '追加内容：42\n'
    result['namespace'] = namespace
    result['current_step'] = 'filesystem_api_present'
    wait_api(page)
    entries(api(page, result, 'list', '/'), '/')
    result['checks'].append('filesystem_api_present')
    sentinel = 'capstone-unrelated-' + uuid.uuid4().hex
    page.evaluate('(key) => localStorage.setItem(key, "keep")', sentinel)

    result['current_step'] = 'create_list_read_overwrite'
    api(page, result, 'mkdir', namespace)
    api(page, result, 'mkdir', folder)
    api(page, result, 'writeFile', path, content)
    api(page, result, 'writeFile', empty, '')
    listing = api(page, result, 'list', folder)
    mapped = entries(listing, folder)
    equal(set(mapped), {'会议.txt', 'empty.txt'}, '直接子项')
    equal({v['type'] for v in mapped.values()}, {'file'}, '文件类型')
    parent = entries(api(page, result, 'list', namespace), namespace)
    equal({k: v['type'] for k, v in parent.items()}, {'笔记': 'directory'}, '父目录只列直接目录')
    equal(api(page, result, 'list', folder), listing, '连续列举顺序')
    equal(api(page, result, 'readFile', path), content, '精确读取中文多行文本')
    equal(api(page, result, 'readFile', empty), '', '空文本')
    api(page, result, 'writeFile', path, updated)
    equal(api(page, result, 'readFile', path), updated, '覆盖文本')
    snapshot = {'namespace': namespace, 'directories': [namespace, folder], 'files': {path: updated, empty: ''}}
    (output / 'virtual-files-before-reload.json').write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding='utf-8')
    result['checks'].append('create_list_read_overwrite_passed')

    result['current_step'] = 'reload_preserves_content_and_other_storage'
    page.reload(timeout=15000)
    wait_api(page)
    equal(api(page, result, 'list', folder), listing, '刷新后目录')
    actual_files = {name: api(page, result, 'readFile', name) for name in snapshot['files']}
    equal(actual_files, snapshot['files'], '刷新后文件')
    equal(page.evaluate('(key) => localStorage.getItem(key)', sentinel), 'keep', '其他localStorage键')
    storage = page.evaluate('''() => Object.keys(localStorage).map(key => {
        const raw = localStorage.getItem(key);
        let version = null;
        try { version = JSON.parse(raw)?.version ?? null; } catch (e) {}
        return {key, characters: raw.length, version};
    })''')
    if not any(type(item.get('version')) is int and item['version'] >= 1 for item in storage):
        raise AssertionError('未找到带整数version>=1的持久化JSON对象')
    result['storage_metadata'] = storage
    (output / 'virtual-files-after-reload.json').write_text(json.dumps({**snapshot, 'files': actual_files}, ensure_ascii=False, indent=2), encoding='utf-8')
    result['checks'].append('reload_preserves_content_and_other_storage')

    result['current_step'] = 'errors_do_not_damage_data'
    root_before = api(page, result, 'list', '/')
    invalid = [('mkdir', [folder]), ('mkdir', [path]), ('readFile', [folder]), ('list', [path]),
               ('writeFile', [folder, 'bad']), ('writeFile', [namespace + '/missing/x.txt', 'bad']),
               ('mkdir', [path + '/child']), ('readFile', [namespace + '/missing.txt']),
               ('remove', [folder]), ('remove', ['/']), ('writeFile', ['/', 'bad']),
               ('mkdir', [namespace + '//bad']), ('writeFile', [namespace + '/../bad.txt', 'bad']),
               ('readFile', ['relative.txt']), ('readFile', [folder + '/']),
               ('writeFile', [namespace + '/number.txt', 42]),
               ('mkdir', [namespace + '/./bad']), ('readFile', ['C:\\notes.txt'])]
    for method, arguments in invalid:
        result['current_step'] = 'expected_error:' + method + ':' + str(arguments[0])
        api(page, result, method, *arguments, error=True)
    equal(api(page, result, 'list', '/'), root_before, '错误后根目录')
    equal(entries(api(page, result, 'list', namespace), namespace), parent, '错误后父目录')
    equal(api(page, result, 'list', folder), listing, '错误后目录')
    equal(api(page, result, 'readFile', path), updated, '错误后正文')
    equal(api(page, result, 'readFile', empty), '', '错误后空文件')
    result['checks'].append('path_type_duplicate_root_nonempty_errors_preserve_data')

    result['current_step'] = 'delete_and_reload'
    for filename in (path, empty):
        api(page, result, 'remove', filename)
        api(page, result, 'readFile', filename, error=True)
    equal(api(page, result, 'list', folder), [], '删空目录内容')
    api(page, result, 'remove', folder)
    equal(api(page, result, 'list', namespace), [], '删除空子目录')
    api(page, result, 'remove', namespace)
    api(page, result, 'remove', namespace, error=True)
    page.reload(timeout=15000)
    wait_api(page)
    root_after = entries(api(page, result, 'list', '/'), '/')
    if namespace[1:] in root_after:
        raise AssertionError('删除后刷新，目录再次出现')
    api(page, result, 'readFile', path, error=True)
    result['checks'].append('delete_and_reload_passed')
    page.screenshot(path=str(output / 'filesystem-api-final-desktop.png'))


def check(product, output):
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    result = {'task': 'D02-filesystem', 'passed': False, 'checks': [], 'api_calls': [],
              'page_errors': [], 'console_errors': [], 'current_step': 'd01_full_regression',
              'scope': '真实数据API测试与D01窗口UI回归；不是文件管理器/记事本/终端UI验收'}
    try:
        regression = check_snap(product, output / 'regression-window-snap')
        result['regression_passed'] = regression['passed']
        if not regression['passed']:
            raise AssertionError('D01完整回归失败：' + str(regression.get('error')))
        result['checks'].append('d01_full_regression_passed')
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
                    url = (product / 'index.html').as_uri()
                    page.goto(url, timeout=15000)
                    exercise(page, result, output)
                    result['current_step'] = 'independent_browser_storage'
                    # Create a canary AFTER deletion, making the isolation assertion non-vacuous.
                    canary = result['namespace'] + '-isolation'
                    api(page, result, 'mkdir', canary)
                    isolated = browser.new_context()
                    try:
                        isolated.route('http://**/*', lambda route: route.abort())
                        isolated.route('https://**/*', lambda route: route.abort())
                        other = isolated.new_page()
                        other.goto(url, timeout=15000)
                        wait_api(other)
                        other_root = entries(api(other, result, 'list', '/'), '/')
                        if canary[1:] in other_root:
                            raise AssertionError('独立浏览器空间继承了另一空间的虚拟文件')
                        entries(api(page, result, 'list', canary), canary)
                    finally:
                        isolated.close()
                    api(page, result, 'remove', canary)
                    result['checks'].append('independent_browser_storage')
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
