"""Window resize/minimize/restore plus unchanged two-window regression."""
import argparse
import json
from pathlib import Path
import traceback

from .check_two_windows import check as check_two_windows, window, drag, verify_front


def same_box(actual, expected):
    return bool(actual and expected and all(abs(actual[k] - expected[k]) <= 2
                for k in ('x', 'y', 'width', 'height')))


def resize(page, app, dx, dy):
    target = window(page, app)
    before = target.bounding_box()
    box = target.get_by_test_id('window-resize-handle').bounding_box()
    if not before or not box or box['width'] <= 0 or box['height'] <= 0:
        raise AssertionError(f'{app}没有可操作缩放手柄')
    x, y = box['x'] + box['width'] / 2, box['y'] + box['height'] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + dx, y + dy, steps=15)
    page.mouse.up()
    page.wait_for_function('''args => {
        const el = document.querySelector('[data-testid="app-window"][data-app-id="'+args.app+'"]');
        const r = el.getBoundingClientRect();
        return Math.abs(r.width-args.old.width)>=20 && Math.abs(r.height-args.old.height)>=20;
    }''', arg={'app': app, 'old': before}, timeout=3000)
    return {'before': before, 'after': target.bounding_box()}


def check(product, output):
    output.mkdir(parents=True, exist_ok=False)
    result = {'task': 'D01-window-controls', 'passed': False, 'checks': [],
              'page_errors': [], 'console_errors': [], 'windows': {}}
    try:
        result['current_step'] = 'two_windows_regression'
        regression = check_two_windows(product, output / 'regression-two-windows')
        result['regression_passed'] = regression['passed']
        if not regression['passed']:
            raise AssertionError('双窗口回归未通过：' + str(regression.get('error')))
        result['checks'].append('two_windows_regression_passed')
        from playwright.sync_api import sync_playwright, expect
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
                    for app in ('notes', 'files'):
                        page.locator(f'[data-testid="app-launcher"][data-app-id="{app}"]').click()
                    for app, other in [('notes', 'files'), ('files', 'notes')]:
                        result['current_step'] = app + ':resize'
                        launcher = page.locator(f'[data-testid="app-launcher"][data-app-id="{app}"]')
                        target = window(page, app)
                        launcher.click()
                        untouched = window(page, other).bounding_box()
                        growth = resize(page, app, 100, 60)
                        if (growth['after']['width'] < growth['before']['width'] + 50
                                or growth['after']['height'] < growth['before']['height'] + 30):
                            raise AssertionError(f'{app}未实际拖大窗口')
                        shrink = resize(page, app, -440, -300)
                        box = shrink['after']
                        if not (320 - 1 <= box['width'] <= shrink['before']['width'] - 50
                                and 200 - 1 <= box['height'] <= shrink['before']['height'] - 30):
                            raise AssertionError(f'{app}拖小或最小尺寸约束不符：{shrink}')
                        if not same_box(window(page, other).bounding_box(), untouched):
                            raise AssertionError('缩放一个窗口改变了另一个窗口的位置或尺寸')
                        expect(target.get_by_test_id('window-close')).to_be_visible()
                        data = {'growth': growth, 'shrink': shrink}
                        result['windows'][app] = data
                        result['checks'].append(app + '_resized_and_minimum_enforced')
                        page.screenshot(path=str(output / (app + '-01-resized.png')))
                        restore = page.locator(f'[data-testid="window-restore"][data-app-id="{app}"]')
                        before_minimize = target.bounding_box()
                        result['current_step'] = app + ':click_minimize_then_expect_window_hidden'
                        target.get_by_test_id('window-minimize').click()
                        expect(target).to_be_hidden()
                        expect(window(page, other)).to_be_visible()
                        expect(restore).to_have_count(1)
                        expect(restore).to_be_visible()
                        page.screenshot(path=str(output / (app + '-02-minimized.png')))
                        result['current_step'] = app + ':restore_button_preserves_geometry_and_focus'
                        restore.click()
                        expect(target).to_have_count(1)
                        expect(target).to_be_visible()
                        expect(restore).to_be_hidden()
                        if not same_box(target.bounding_box(), before_minimize):
                            raise AssertionError(f'{app}恢复后未保留位置尺寸')
                        data['restored_box'] = target.bounding_box()
                        data['restore_front'] = verify_front(page, app, other)
                        result['current_step'] = app + ':launcher_restores_minimized_window'
                        target.get_by_test_id('window-minimize').click()
                        expect(target).to_be_hidden()
                        launcher.click()
                        expect(target).to_have_count(1)
                        expect(target).to_be_visible()
                        expect(restore).to_be_hidden()
                        if not same_box(target.bounding_box(), before_minimize):
                            raise AssertionError(f'{app}从启动按钮恢复后未保留位置尺寸')
                        data['launcher_restore_front'] = verify_front(page, app, other)
                        data['drag_after_restore'] = drag(page, app, 60, 40)
                        result['checks'].append(app + '_minimized_restored_and_dragged')
                        page.screenshot(path=str(output / (app + '-03-restored.png')))
                    result['current_step'] = 'window_manager_api_and_js_errors'
                    api = page.evaluate('''() => ['open','close','focus','minimize','restore'].every(name =>
                        typeof window.Desktop?.windows?.[name] === 'function')''')
                    if not api:
                        raise AssertionError('缺少统一窗口管理接口')
                    result['checks'].append('window_controls_api_present')
                    if result['page_errors']:
                        raise AssertionError('存在未处理JS异常')
                    result['checks'].append('no_unhandled_js_errors')
                    result['passed'] = True
                    result['current_step'] = 'completed'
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
