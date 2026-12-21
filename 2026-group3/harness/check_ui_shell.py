"""S02-A: offline workspace chrome, menu and previous desktop regression."""
import argparse
import json
from pathlib import Path
import time
import traceback

from .check_desktop_settings import check as check_previous, appearance, wait_appearance, theme_changed
from .check_two_windows import window
from .check_window_snap import usable_area, within, snapped_box, wait_box


APPS = ('notes', 'files', 'terminal', 'calculator')
VIEWPORTS = ((1280, 800), (1920, 1080))


def launcher(page, app):
    return page.get_by_test_id('dock').locator(f'[data-testid="app-launcher"][data-app-id="{app}"]')


def assert_inside(locator, area, label):
    box = locator.bounding_box()
    if not within(box, area):
        raise AssertionError(f'{label} 超出可用区域: {box}, area={area}')
    return box


def assert_no_horizontal_overflow(locator, label):
    geometry = locator.evaluate('(el) => ({scrollWidth: el.scrollWidth, clientWidth: el.clientWidth})')
    if geometry['scrollWidth'] > geometry['clientWidth'] + 2:
        raise AssertionError(f'{label} 内容横向溢出: {geometry}')
    return geometry


def menu_state(expect, toggle, menu, opened):
    expect(toggle).to_have_attribute('aria-expanded', str(opened).lower())
    if opened:
        expect(menu).to_be_visible()
    else:
        expect(menu).to_be_hidden()


def choose_theme(page, theme):
    from playwright.sync_api import expect
    desktop = page.get_by_test_id('desktop')
    toggle = page.get_by_test_id('settings-toggle')
    panel = page.get_by_test_id('settings-panel')
    toggle.click()
    expect(panel).to_be_visible()
    area = usable_area(desktop.bounding_box(), page.get_by_test_id('taskbar').bounding_box())
    assert_inside(panel, area, '设置面板')
    before = appearance(page)
    panel.get_by_test_id('theme-select').select_option(theme)
    expect(desktop).to_have_attribute('data-theme', theme)
    if before['theme'] != theme:
        theme_changed(before, wait_appearance(page, before, 'theme'))
    toggle.click()
    expect(panel).to_be_hidden()


def shell_exercise(page, result, output):
    from playwright.sync_api import expect
    desktop = page.get_by_test_id('desktop')
    bar = page.get_by_test_id('taskbar')
    dock = page.get_by_test_id('dock')
    area = usable_area(desktop.bounding_box(), bar.bounding_box())
    result['usable_area'] = area
    result['current_step'] = 'brand_and_taskbar'
    brand = desktop.get_by_test_id('studyos-brand')
    expect(brand).to_have_count(1)
    expect(brand).to_be_visible()
    expect(brand).to_contain_text('StudyOS')
    if 'StudyOS' not in page.title():
        raise AssertionError('浏览器标题应包含 StudyOS')
    assert_inside(brand, area, 'StudyOS 标识')
    assert_no_horizontal_overflow(desktop, '桌面')
    assert_no_horizontal_overflow(bar, '任务栏')
    bar_box = bar.bounding_box()
    assert_inside(dock, bar_box, '程序坞')
    for app in APPS:
        button = launcher(page, app)
        expect(button).to_have_count(1)
        expect(button).to_be_visible()
        assert_inside(button, bar_box, app + ' 程序坞按钮')

    toggle = page.get_by_test_id('launcher-menu-toggle')
    menu = page.get_by_test_id('launcher-menu')
    expect(toggle).to_have_count(1)
    expect(menu).to_have_count(1)
    assert_inside(toggle, bar_box, '应用菜单入口')
    assert_inside(page.get_by_test_id('settings-toggle'), bar_box, '设置入口')
    menu_state(expect, toggle, menu, False)
    page.screenshot(path=str(output / '01-desktop-light.png'))

    result['current_step'] = 'menu_toggle_escape_and_selection'
    toggle.click()
    menu_state(expect, toggle, menu, True)
    assert_inside(menu, area, '应用菜单')
    expect(menu.get_by_test_id('launcher-menu-item')).to_have_count(4)
    for app in APPS:
        item = menu.locator(f'[data-testid="launcher-menu-item"][data-app-id="{app}"]')
        expect(item).to_have_count(1)
        expect(item).to_be_visible()
        if not item.inner_text().strip() and not item.get_attribute('aria-label'):
            raise AssertionError(f'{app} 菜单入口缺少应用名称')
        assert_inside(item, menu.bounding_box(), app + ' 菜单入口')
    page.screenshot(path=str(output / '02-app-menu.png'))
    page.keyboard.press('Escape')
    menu_state(expect, toggle, menu, False)
    toggle.click()
    menu_state(expect, toggle, menu, True)
    toggle.click()
    menu_state(expect, toggle, menu, False)

    result['window_styles'] = {}
    for app in APPS:
        target = window(page, app)
        toggle.click()
        menu_state(expect, toggle, menu, True)
        menu.locator(f'[data-testid="launcher-menu-item"][data-app-id="{app}"]').click()
        menu_state(expect, toggle, menu, False)
        expect(target).to_have_count(1)
        expect(target).to_be_visible()
        expect(launcher(page, app)).to_have_attribute('data-window-state', 'running')
        assert_inside(target, area, app + ' 默认窗口')
        style = target.evaluate('''el => {
            const s = getComputedStyle(el);
            return {radius: parseFloat(s.borderTopLeftRadius), shadow: s.boxShadow};
        }''')
        result['window_styles'][app] = style
        if style['radius'] < 8 or style['shadow'] == 'none':
            raise AssertionError(f'{app} 窗口应有至少8px圆角及实际阴影: {style}')
        target.get_by_test_id('window-minimize').click()
        expect(target).to_be_hidden()
        toggle.click()
        menu.locator(f'[data-testid="launcher-menu-item"][data-app-id="{app}"]').click()
        menu_state(expect, toggle, menu, False)
        expect(target).to_be_visible()
        expect(launcher(page, app)).to_have_attribute('data-window-state', 'running')
        target.get_by_test_id('window-close').click()
        expect(target).to_be_hidden()
        expect(launcher(page, app)).to_have_attribute('data-window-state', 'closed')
    result['checks'].append('all_menu_apps_open_minimize_restore_close')

    result['current_step'] = 'shell_dark_theme_and_split'
    choose_theme(page, 'dark')
    page.screenshot(path=str(output / '03-desktop-dark.png'))
    toggle.click()
    menu_state(expect, toggle, menu, True)
    assert_inside(menu, area, '深色应用菜单')
    page.screenshot(path=str(output / '04-menu-dark.png'))
    page.keyboard.press('Escape')
    menu_state(expect, toggle, menu, False)
    launcher(page, 'files').click()
    window(page, 'files').get_by_test_id('window-snap-right').click()
    wait_box(page, 'files', snapped_box(area, 'right'))
    launcher(page, 'notes').click()
    window(page, 'notes').get_by_test_id('window-snap-left').click()
    wait_box(page, 'notes', snapped_box(area, 'left'))
    page.screenshot(path=str(output / '05-split-dark.png'))
    result['checks'].extend(['brand_and_taskbar_in_bounds', 'menu_state_and_escape', 'rounded_window_surfaces',
                             'dark_theme_and_split_geometry'])


def run_viewport(browser, product, output, dimensions, app_exercise, record):
    width, height = dimensions
    output.mkdir()
    context = browser.new_context(viewport={'width': width, 'height': height}, accept_downloads=False)
    context.route('http://**/*', lambda route: route.abort())
    context.route('https://**/*', lambda route: route.abort())
    context.tracing.start(screenshots=True, snapshots=True, sources=True)
    page = context.new_page()
    page.set_default_timeout(4000)
    page.on('pageerror', lambda error: record['page_errors'].append(str(error)))
    page.on('console', lambda message: record['console_errors'].append(message.text)
            if message.type == 'error' else None)
    try:
        page.goto((product / 'index.html').as_uri(), timeout=15000)
        shell_exercise(page, record, output)
        if app_exercise:
            # Close snapped windows and reload; initial geometry and state remain a
            # separate test from the shell scenario. Theme selection persists.
            page.reload(timeout=15000)
            app_exercise(page, record, output)
        if record['page_errors'] or record['console_errors']:
            raise AssertionError('页面或控制台错误: ' + str(record['page_errors'] + record['console_errors']))
        record['checks'].append('offline_no_page_or_console_errors')
        record['passed'] = True
    except Exception:
        try:
            page.screenshot(path=str(output / 'failure.png'))
        except Exception:
            pass
        raise
    finally:
        try:
            context.tracing.stop(path=str(output / 'browser-trace.zip'))
        finally:
            context.close()


def check(product, output, app_exercise=None):
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    result = {'task': 'S02-ui-apps' if app_exercise else 'S02-ui-shell', 'passed': False,
              'checks': [], 'viewports': {}, 'current_step': 'D04_regression',
              'needs_manual_visual_review': True}
    try:
        previous = check_previous(product, output / 'regression-desktop-settings')
        if not previous['passed']:
            raise AssertionError('D01-D04完整回归失败: ' + str(previous.get('error')))
        result['checks'].append('D01_D04_full_regression_passed')
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, args=['--disable-gpu'])
            try:
                for width, height in VIEWPORTS:
                    label = f'{width}x{height}'
                    record = {'passed': False, 'checks': [], 'page_errors': [], 'console_errors': []}
                    result['viewports'][label] = record
                    result['current_step'] = label
                    try:
                        run_viewport(browser, product, output / label, (width, height), app_exercise, record)
                    except Exception:
                        result['current_step'] = label + ':' + record.get('current_step', 'browser_setup')
                        raise
                    result['checks'].extend(label + ':' + name for name in record['checks'])
            finally:
                browser.close()
        result['current_step'] = 'completed'
        result['passed'] = True
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
        result['traceback'] = traceback.format_exc()
    result['latency_s'] = time.perf_counter() - started
    (output / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result


def main(app_exercise=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--product', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = check(args.product.resolve(), args.output.resolve(), app_exercise)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
