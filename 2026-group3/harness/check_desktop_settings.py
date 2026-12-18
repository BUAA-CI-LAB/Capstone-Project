"""D04 real dock/settings interactions, computed styles and persistent shared files."""
import argparse
import json
from pathlib import Path
import time
import traceback
import uuid

from .check_terminal_calculator import check as check_previous, TerminalUI, numeric_result
from .check_files_notes import InteractionLog, item
from .check_filesystem import api, equal
from .check_two_windows import window, verify_front
from .check_window_controls import same_box


APPEARANCE_JS = '''() => {
        const desktop = document.querySelector('[data-testid="desktop"]');
        const notes = document.querySelector('[data-testid="app-window"][data-app-id="notes"]');
        const body = notes.querySelector('.window-body') || notes;
        const bar = document.querySelector('[data-testid="taskbar"]');
        const d = getComputedStyle(desktop), w = getComputedStyle(notes), b = getComputedStyle(body);
        return {theme: desktop.dataset.theme, wallpaper: desktop.dataset.wallpaper,
                window_background: w.backgroundColor, body_background: b.backgroundColor,
                body_color: b.color, taskbar_background: getComputedStyle(bar).backgroundColor,
                desktop_background: d.backgroundColor, desktop_image: d.backgroundImage};
    }'''


def appearance(page):
    return page.evaluate(APPEARANCE_JS)


def wait_appearance(page, before, kind):
    # Wait for actual style changes too, so CSS transitions do not cause a race
    # between the attribute update and the first rendered animation frame.
    condition = ("(after.window_background !== before.window_background || after.body_background !== before.body_background) && after.body_color !== before.body_color"
                 if kind == 'theme' else
                 "after.desktop_background !== before.desktop_background || after.desktop_image !== before.desktop_image")
    page.wait_for_function('(before) => { const after = (' + APPEARANCE_JS + ')(); return ' + condition + '; }',
                           arg=before, timeout=3000)
    return appearance(page)


def theme_changed(before, after):
    surface = any(before[key] != after[key] for key in ('window_background', 'body_background'))
    if not surface or before['body_color'] == after['body_color']:
        raise AssertionError('主题必须实际改变窗口/内容背景与文字颜色，不能只改data-theme')


def wallpaper_changed(before, after):
    for state in (before, after):
        if 'url(' in state['desktop_image'].lower():
            raise AssertionError('本轮背景须为CSS纯色/渐变，不使用图片URL')
    if all(before[key] == after[key] for key in ('desktop_background', 'desktop_image')):
        raise AssertionError('背景实际计算样式未改变，不能只改data-wallpaper')


def dock_state(expect, result, button, app, state):
    expect(button).to_have_attribute('data-window-state', state)
    marker = button.get_by_test_id('dock-indicator')
    expect(marker).to_have_count(1)
    if state == 'closed':
        expect(marker).to_be_hidden()
    else:
        expect(marker).to_be_visible()
    result['dock_states'].append({'app': app, 'state': state, 'indicator_visible': marker.is_visible()})


def exercise(page, result, output):
    from playwright.sync_api import expect
    ui = InteractionLog(result)
    desktop = page.get_by_test_id('desktop')
    dock = page.get_by_test_id('dock')
    def launcher(app):
        return dock.locator(f'[data-testid="app-launcher"][data-app-id="{app}"]')
    def launch(app):
        ui.do(app + ':dock_launch', launcher(app).click)
    result['current_step'] = 'dock_present_and_unique_launchers'
    expect(dock).to_be_visible()
    for app in ('notes', 'files', 'terminal', 'calculator'):
        button = launcher(app)
        expect(page.locator(f'[data-testid="app-launcher"][data-app-id="{app}"]')).to_have_count(1)
        expect(button).to_be_visible()
        dock_state(expect, result, button, app, 'closed')
    result['checks'].append('dock_unique_four_launchers_and_initial_states')

    for app in ('notes', 'files', 'terminal', 'calculator'):
        target, button = window(page, app), launcher(app)
        launch(app)
        expect(target).to_have_count(1)
        expect(target).to_be_visible()
        dock_state(expect, result, button, app, 'running')
        normal = target.bounding_box()
        ui.do(app + ':dock_repeat_launch', button.click)
        expect(target).to_have_count(1)
        expect(target).to_be_visible()
        ui.do(app + ':minimize_from_titlebar', target.get_by_test_id('window-minimize').click)
        expect(target).to_be_hidden()
        dock_state(expect, result, button, app, 'minimized')
        ui.do(app + ':restore_from_dock', button.click)
        expect(target).to_be_visible()
        if not same_box(target.bounding_box(), normal):
            raise AssertionError(app + '从程序坞恢复后几何改变')
        dock_state(expect, result, button, app, 'running')
        ui.do(app + ':close_from_titlebar', target.get_by_test_id('window-close').click)
        expect(target).to_be_hidden()
        dock_state(expect, result, button, app, 'closed')
    result['checks'].append('dock_launch_singleton_minimize_restore_close_states')

    launch('files')
    launch('notes')
    result['current_step'] = 'dock_focus_notes'
    result['focus_checks']['notes_front'] = verify_front(page, 'notes', 'files')
    launch('files')
    result['current_step'] = 'dock_focus_files'
    result['focus_checks']['files_front'] = verify_front(page, 'files', 'notes')
    result['checks'].append('dock_focus_changes_real_overlap')
    namespace = '演示-' + uuid.uuid4().hex[:10]
    path = '/' + namespace + '/计划.txt'
    text = '桌面设置与文件共同保存 ' + uuid.uuid4().hex + '\n小组演示正文\n'
    result['scenario'] = {'namespace': namespace, 'path': path}
    files, notes = window(page, 'files'), window(page, 'notes')
    ui.do('files:new_demo_directory_name', files.get_by_test_id('files-name').fill, namespace)
    ui.do('files:create_demo_directory', files.get_by_test_id('files-new-directory').click)
    ui.do('files:enter_demo_directory', item(files, namespace).dblclick)
    ui.do('files:demo_file_name', files.get_by_test_id('files-name').fill, '计划.txt')
    ui.do('files:create_demo_file', files.get_by_test_id('files-new-file').click)
    ui.do('files:open_demo_file', item(files, '计划.txt').dblclick)
    ui.do('notes:edit_demo', notes.get_by_test_id('notes-editor').fill, text)
    ui.do('notes:save_demo', notes.get_by_test_id('notes-save').click)
    equal(api(page, result, 'readFile', path), text, '演示文件实际保存')
    launch('terminal')
    terminal = TerminalUI(page, result)
    terminal.command('cd /' + namespace)
    equal(terminal.command('cat 计划.txt'), text, '终端读回同一文件')
    result['checks'].append('dock_three_app_shared_file_workflow')
    before = {'path': path, 'content': api(page, result, 'readFile', path)}
    (output / 'virtual-file-before-settings.json').write_text(json.dumps(before, ensure_ascii=False, indent=2), encoding='utf-8')
    launch('notes')

    result['current_step'] = 'settings_controls_present'
    expect(desktop).to_have_attribute('data-theme', 'light')
    expect(desktop).to_have_attribute('data-wallpaper', 'blue')
    panel = page.get_by_test_id('settings-panel')
    toggle = page.get_by_test_id('settings-toggle')
    expect(panel).to_be_hidden()
    ui.do('settings:open', toggle.click)
    expect(panel).to_be_visible()
    theme, wallpaper = panel.get_by_test_id('theme-select'), panel.get_by_test_id('wallpaper-select')
    expect(theme).to_have_value('light')
    expect(wallpaper).to_have_value('blue')
    light_blue = appearance(page)
    result['appearances']['light_blue'] = light_blue
    page.screenshot(path=str(output / '01-light-blue.png'))
    ui.do('settings:dark', theme.select_option, 'dark')
    expect(desktop).to_have_attribute('data-theme', 'dark')
    dark_blue = wait_appearance(page, light_blue, 'theme')
    theme_changed(light_blue, dark_blue)
    result['appearances']['dark_blue'] = dark_blue
    ui.do('settings:sunset', wallpaper.select_option, 'sunset')
    expect(desktop).to_have_attribute('data-wallpaper', 'sunset')
    dark_sunset = wait_appearance(page, dark_blue, 'wallpaper')
    wallpaper_changed(dark_blue, dark_sunset)
    result['appearances']['dark_sunset'] = dark_sunset
    page.screenshot(path=str(output / '02-dark-sunset.png'))
    ui.do('settings:light_again', theme.select_option, 'light')
    expect(desktop).to_have_attribute('data-theme', 'light')
    light_sunset = wait_appearance(page, dark_sunset, 'theme')
    theme_changed(dark_sunset, light_sunset)
    result['appearances']['light_sunset'] = light_sunset
    page.screenshot(path=str(output / '03-light-sunset.png'))
    ui.do('settings:dark_for_persistence', theme.select_option, 'dark')
    expect(desktop).to_have_attribute('data-theme', 'dark')
    ui.do('settings:close', toggle.click)
    expect(panel).to_be_hidden()
    equal(api(page, result, 'readFile', path), text, '外观切换不得清空文件')
    result['checks'].append('theme_and_wallpaper_change_real_styles_without_file_loss')

    ui.do('page:reload_settings_and_file', page.reload, timeout=15000)
    result['current_step'] = 'settings_restored_after_reload'
    expect(desktop).to_have_attribute('data-theme', 'dark')
    expect(desktop).to_have_attribute('data-wallpaper', 'sunset')
    ui.do('settings:open_after_reload', toggle.click)
    expect(theme).to_have_value('dark')
    expect(wallpaper).to_have_value('sunset')
    restored = appearance(page)
    theme_changed(light_blue, restored)
    wallpaper_changed(dark_blue, restored)
    result['appearances']['restored_dark_sunset'] = restored
    ui.do('settings:close_after_reload', toggle.click)
    expect(panel).to_be_hidden()
    actual = {'path': path, 'content': api(page, result, 'readFile', path)}
    equal(actual, before, '设置与文件刷新后共同保留')
    (output / 'virtual-file-after-reload.json').write_text(json.dumps(actual, ensure_ascii=False, indent=2), encoding='utf-8')
    result['checks'].append('settings_controls_styles_and_file_persist_after_reload')

    launch('terminal')
    terminal.command('cd /' + namespace)
    equal(terminal.command('cat 计划.txt'), text, '设置恢复后终端读正文')
    launch('files')
    ui.do('files:path_after_settings_reload', files.get_by_test_id('files-path').fill, '/' + namespace)
    ui.do('files:go_after_settings_reload', files.get_by_test_id('files-go').click)
    ui.do('files:open_after_settings_reload', item(files, '计划.txt').dblclick)
    expect(notes.get_by_test_id('notes-editor')).to_have_value(text)
    launch('calculator')
    calc = window(page, 'calculator')
    ui.do('calculator:dark_expression', calc.get_by_test_id('calculator-expression').fill, '6*7')
    ui.do('calculator:dark_equals', calc.get_by_test_id('calculator-equals').click)
    expect(calc.get_by_test_id('calculator-result')).to_have_attribute('data-state', 'ok')
    numeric_result(calc.get_by_test_id('calculator-result').text_content(), 42)
    for app in ('notes', 'files', 'terminal', 'calculator'):
        dock_state(expect, result, launcher(app), app, 'running')
    result['checks'].append('four_apps_work_after_settings_restore')
    page.screenshot(path=str(output / '04-final-desktop.png'))


def check(product, output):
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    result = {'task': 'D04-desktop-settings', 'passed': False, 'checks': [], 'ui_actions': [], 'api_calls': [],
              'terminal_commands': [], 'error_feedback': [], 'dock_states': [], 'focus_checks': {}, 'appearances': {},
              'page_errors': [], 'console_errors': [], 'current_step': 'previous_desktop_regression',
              'scope': '真实程序坞/设置UI、计算后样式和文件持久化；非官方评分或人工视觉评分'}
    try:
        regression = check_previous(product, output / 'regression-terminal-calculator')
        result['regression_passed'] = regression['passed']
        if not regression['passed']:
            raise AssertionError('D01/D02/D03完整回归失败：' + str(regression.get('error')))
        result['checks'].append('previous_desktop_full_regression_passed')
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
