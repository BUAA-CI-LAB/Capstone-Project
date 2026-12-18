"""Real terminal/calculator UI acceptance with full previous-stage regression."""
import argparse
import json
import math
from pathlib import Path
import time
import traceback
import uuid

from .check_files_notes import check as check_apps, InteractionLog, error_status, item
from .check_filesystem import api, equal
from .check_two_windows import window, drag
from .check_window_controls import resize, same_box
from .check_window_snap import usable_area, snapped_box, wait_box


def numeric_result(text, expected):
    try:
        number = float(text.strip())
    except (ValueError, TypeError, AttributeError) as exc:
        raise AssertionError('计算结果须为数值：' + repr(text)) from exc
    if not math.isfinite(number) or not math.isclose(number, expected, rel_tol=1e-9, abs_tol=1e-9):
        raise AssertionError(f'计算错误：expected={expected}, actual={text!r}')
    return number


def contains_entry(text, name):
    if name not in {line.strip().rstrip('/') for line in text.splitlines()}:
        raise AssertionError(f'ls未包含{name!r}：{text!r}')


class TerminalUI:
    def __init__(self, page, result):
        self.page, self.result = page, result
        self.ui = InteractionLog(result)

    def control(self, name):
        return window(self.page, 'terminal').get_by_test_id('terminal-' + name)

    def command(self, text, error=False, enter=False):
        from playwright.sync_api import expect
        self.ui.do('terminal:input:' + text, self.control('input').fill, text)
        if enter:
            self.ui.do('terminal:enter:' + text, self.control('input').press, 'Enter')
        else:
            self.ui.do('terminal:run:' + text, self.control('run').click)
        state = self.control('status')
        expect(state).to_have_attribute('data-state', 'error' if error else 'ok')
        if error:
            error_status(expect, self.result, state)
        output = self.control('last-output').text_content()
        self.result['terminal_commands'].append({'command': text, 'expected_error': error,
                                                'output': output, 'status': state.get_attribute('data-state')})
        return output


def new_window_controls(page, result, app):
    from playwright.sync_api import expect
    ui = InteractionLog(result)
    target = window(page, app)
    launcher = page.locator(f'[data-testid="app-launcher"][data-app-id="{app}"]')
    ui.do(app + ':launch_for_window_controls', launcher.click)
    expect(target).to_have_count(1)
    expect(target).to_be_visible()
    before = target.bounding_box()
    dx, dy = (-30 if before['x'] >= 30 else 30), (-25 if before['y'] >= 25 else 25)
    moved = ui.do(app + ':drag', lambda: drag(page, app, dx, dy))
    grown = ui.do(app + ':resize', lambda: resize(page, app, 50, 35))
    box = target.bounding_box()
    shrunk = ui.do(app + ':minimum_size', lambda: resize(page, app, -(box['width'] - 240), -(box['height'] - 140)))
    if abs(shrunk['after']['width'] - 320) > 2 or abs(shrunk['after']['height'] - 200) > 2:
        raise AssertionError(app + '最小尺寸应为320x200')
    normal = target.bounding_box()
    area = usable_area(page.get_by_test_id('desktop').bounding_box(), page.get_by_test_id('taskbar').bounding_box())
    side = 'left' if app == 'terminal' else 'right'
    ui.do(app + ':snap', target.get_by_test_id('window-snap-' + side).click)
    snapped = wait_box(page, app, snapped_box(area, side))
    ui.do(app + ':unsnap', target.get_by_test_id('window-unsnap').click)
    wait_box(page, app, normal)
    ui.do(app + ':minimize', target.get_by_test_id('window-minimize').click)
    expect(target).to_be_hidden()
    restore = page.locator(f'[data-testid="window-restore"][data-app-id="{app}"]')
    ui.do(app + ':restore', restore.click)
    expect(target).to_be_visible()
    if not same_box(target.bounding_box(), normal):
        raise AssertionError(app + '恢复后位置尺寸改变')
    ui.do(app + ':close', target.get_by_test_id('window-close').click)
    expect(target).to_be_hidden()
    ui.do(app + ':reopen', launcher.click)
    expect(target).to_have_count(1)
    expect(target).to_be_visible()
    result['window_controls'][app] = {'drag': moved, 'resize': grown, 'minimum_size': shrunk, 'snapped': snapped,
                                      'restored': normal, 'singleton_reopened': True}
    result['checks'].append(app + '_shared_window_controls_passed')


def exercise(page, result, output):
    from playwright.sync_api import expect
    ui = InteractionLog(result)
    terminal = TerminalUI(page, result)
    def launch(app):
        ui.do(app + ':launch', page.locator(f'[data-testid="app-launcher"][data-app-id="{app}"]').click)
    namespace = '终端-' + uuid.uuid4().hex[:10]
    folder = '/' + namespace + '/笔记'
    path = folder + '/任务.txt'
    text = '三个应用共用文件 ' + uuid.uuid4().hex + '\n<b>普通文本</b>\n保留末尾换行\n'
    result['scenario'] = {'namespace': namespace, 'directory': folder, 'path': path}
    launch('terminal')
    result['current_step'] = 'terminal_controls_present'
    for name in ('input', 'run', 'cwd', 'last-output', 'status', 'output'):
        expect(terminal.control(name)).to_have_count(1)
    expect(terminal.control('input')).to_be_visible()
    expect(terminal.control('run')).to_be_visible()
    expect(terminal.control('cwd')).to_have_text('/')
    result['checks'].append('terminal_controls_present')

    help_text = terminal.command('help')
    for command in ('help', 'pwd', 'ls', 'cd', 'mkdir', 'touch', 'cat', 'rm'):
        if command not in help_text:
            raise AssertionError('help未列出命令：' + command)
    equal(terminal.command('pwd', enter=True).strip(), '/', '初始pwd')
    terminal.command('mkdir /' + namespace)
    terminal.command('cd /' + namespace)
    terminal.command('mkdir 笔记')
    terminal.command('cd 笔记')
    expect(terminal.control('cwd')).to_have_text(folder)
    equal(terminal.command('pwd').strip(), folder, '进入目录后的pwd')
    terminal.command('touch 任务.txt')
    contains_entry(terminal.command('ls'), '任务.txt')
    equal(api(page, result, 'readFile', path), '', '终端UI创建空文件')
    result['checks'].append('terminal_help_pwd_navigation_create_list_passed')

    launch('notes')
    notes = window(page, 'notes')
    ui.do('notes:terminal_file_path', notes.get_by_test_id('notes-path').fill, path)
    ui.do('notes:edit_terminal_file', notes.get_by_test_id('notes-editor').fill, text)
    ui.do('notes:save_terminal_file', notes.get_by_test_id('notes-save').click)
    equal(api(page, result, 'readFile', path), text, '记事本写入终端创建的同一文件')
    launch('files')
    files = window(page, 'files')
    ui.do('files:terminal_directory', files.get_by_test_id('files-path').fill, folder)
    ui.do('files:go_terminal_directory', files.get_by_test_id('files-go').click)
    expect(item(files, '任务.txt')).to_be_visible()
    ui.do('files:open_terminal_file', item(files, '任务.txt').dblclick)
    expect(notes.get_by_test_id('notes-editor')).to_have_value(text)
    launch('terminal')
    equal(terminal.command('cat 任务.txt'), text, 'cat须保留完整正文及换行')
    terminal.command('touch 任务.txt')
    equal(api(page, result, 'readFile', path), text, 'touch已有文件不得清空')
    equal(terminal.command('cat ./任务.txt'), text, '相对点路径cat')
    terminal.command('cd ..')
    equal(terminal.command('pwd').strip(), '/' + namespace, 'cd上级')
    contains_entry(terminal.command('ls 笔记'), '任务.txt')
    terminal.command('cd ./笔记')
    equal(terminal.command('pwd').strip(), folder, '点路径cd')
    result['checks'].append('terminal_files_notes_share_text_and_touch_preserves_it')

    for command in ('cat missing.txt', 'cd missing', 'cd 任务.txt', 'rm /', 'rm ..', '__capstone_unknown__'):
        terminal.command(command, error=True)
    equal(terminal.command('pwd').strip(), folder, '错误后cwd保持')
    equal(api(page, result, 'readFile', path), text, '错误后保留正文')
    result['checks'].append('terminal_errors_root_nonempty_directory_and_cwd_protected')
    (output / 'virtual-file-before-reload.json').write_text(json.dumps({'path': path, 'content': api(page, result, 'readFile', path)},
                                                                     ensure_ascii=False, indent=2), encoding='utf-8')
    page.screenshot(path=str(output / '01-terminal-shared-file.png'))

    launch('calculator')
    calc = window(page, 'calculator')
    expression = calc.get_by_test_id('calculator-expression')
    result_box = calc.get_by_test_id('calculator-result')
    clear = calc.get_by_test_id('calculator-clear')
    equals = calc.get_by_test_id('calculator-equals')
    result['current_step'] = 'calculator_controls_present'
    for control in (expression, result_box, clear, equals):
        expect(control).to_have_count(1)
    ui.do('calculator:clear', clear.click)
    expect(expression).to_have_value('')
    expect(result_box).to_have_attribute('data-state', 'idle')
    if result_box.text_content().strip() not in ('', '0'):
        raise AssertionError('清空后仍有旧结果')
    for value in ('7', '+', '5'):
        ui.do('calculator:key:' + value, calc.locator(f'[data-testid="calculator-key"][data-value="{value}"]').click)
    ui.do('calculator:keypad_equals', equals.click)
    expect(result_box).to_have_attribute('data-state', 'ok')
    numeric_result(result_box.text_content(), 12)
    result['calculator_cases'].append({'input_mode': 'keypad', 'expression': '7+5', 'expected': 12, 'output': result_box.text_content()})
    for expr, expected in [('2+3*4', 14), ('(8-3)*2', 10), ('7.5/2', 3.75), ('2-5', -3), ('0.1+0.2', 0.3)]:
        ui.do('calculator:expression:' + expr, expression.fill, expr)
        if expr == '(8-3)*2':
            ui.do('calculator:enter', expression.press, 'Enter')
        else:
            ui.do('calculator:equals', equals.click)
        expect(result_box).to_have_attribute('data-state', 'ok')
        observed = result_box.text_content()
        result['calculator_cases'].append({'expression': expr, 'expected': expected, 'output': observed})
        numeric_result(observed, expected)
    result['checks'].append('calculator_keypad_precedence_parentheses_decimals_negative_passed')
    for invalid in ('1/0', '2+*3', '', 'window.__capstoneCalculatorProbe=1'):
        ui.do('calculator:invalid_expression', expression.fill, invalid)
        ui.do('calculator:invalid_equals', equals.click)
        error_status(expect, result, result_box)
        result['calculator_cases'].append({'expression': invalid, 'expected_error': True, 'output': result_box.text_content()})
    if page.evaluate('() => window.__capstoneCalculatorProbe ?? null') is not None:
        raise AssertionError('计算器执行了输入的JavaScript')
    ui.do('calculator:recover_clear', clear.click)
    expect(expression).to_have_value('')
    expect(result_box).to_have_attribute('data-state', 'idle')
    ui.do('calculator:recover_expression', expression.fill, '6/3')
    ui.do('calculator:recover_equals', equals.click)
    expect(result_box).to_have_attribute('data-state', 'ok')
    numeric_result(result_box.text_content(), 2)
    result['checks'].append('calculator_errors_and_clear_recovery_passed')
    page.screenshot(path=str(output / '02-calculator.png'))
    for app in ('terminal', 'calculator'):
        new_window_controls(page, result, app)

    ui.do('page:reload_shared_file', page.reload, timeout=15000)
    launch('terminal')
    terminal.command('cd ' + folder)
    equal(terminal.command('cat 任务.txt'), text, '刷新后终端读回正文')
    actual = api(page, result, 'readFile', path)
    (output / 'virtual-file-after-reload.json').write_text(json.dumps({'path': path, 'content': actual}, ensure_ascii=False, indent=2), encoding='utf-8')
    equal(actual, text, '刷新后真实文件')
    terminal.command('rm 任务.txt')
    api(page, result, 'readFile', path, error=True)
    terminal.command('cat 任务.txt', error=True)
    launch('files')
    ui.do('files:deleted_directory', files.get_by_test_id('files-path').fill, folder)
    ui.do('files:go_deleted_directory', files.get_by_test_id('files-go').click)
    expect(item(files, '任务.txt')).to_have_count(0)
    launch('notes')
    ui.do('notes:deleted_terminal_path', notes.get_by_test_id('notes-path').fill, path)
    ui.do('notes:open_deleted_terminal_file', notes.get_by_test_id('notes-open').click)
    error_status(expect, result, notes.get_by_test_id('notes-status'))
    launch('terminal')
    terminal.command('cd ..')
    terminal.command('rm 笔记')
    terminal.command('cd /')
    terminal.command('rm /' + namespace)
    result['checks'].append('terminal_reload_and_cross_app_delete_passed')


def check(product, output):
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    result = {'task': 'D03-terminal-calculator', 'passed': False, 'checks': [], 'api_calls': [], 'ui_actions': [],
              'terminal_commands': [], 'calculator_cases': [], 'window_controls': {}, 'error_feedback': [],
              'page_errors': [], 'console_errors': [], 'current_step': 'previous_apps_regression',
              'scope': '真实终端/计算器UI与旧模块完整回归；fs只读核对，不是官方评分'}
    try:
        regression = check_apps(product, output / 'regression-files-notes')
        result['regression_passed'] = regression['passed']
        if not regression['passed']:
            raise AssertionError('D01/D02/files-notes回归失败：' + str(regression.get('error')))
        result['checks'].append('previous_apps_full_regression_passed')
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
