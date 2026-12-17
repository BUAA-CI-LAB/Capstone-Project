"""Final staged D01 regression: explicit snap controls and drag bounds."""
import argparse
import json
from pathlib import Path
import traceback

from .check_window_controls import check as check_controls, same_box, resize
from .check_two_windows import window


def usable_area(desktop, taskbar):
    if not desktop or not taskbar or abs(taskbar['y'] + taskbar['height'] - desktop['y'] - desktop['height']) > 2:
        raise AssertionError('缺少位于桌面底部的任务区')
    area = {'x': desktop['x'], 'y': desktop['y'], 'width': desktop['width'],
            'height': taskbar['y'] - desktop['y']}
    if area['width'] < 640 or area['height'] < 200:
        raise AssertionError('可用桌面不足以容纳两个最小窗口')
    return area


def snapped_box(area, side):
    if side not in ('left', 'right'):
        raise ValueError('未知贴靠方向')
    return {**area, 'x': area['x'] + (area['width'] / 2 if side == 'right' else 0), 'width': area['width'] / 2}


def within(box, area):
    return bool(box and box['x'] >= area['x'] - 2 and box['y'] >= area['y'] - 2
                and box['x'] + box['width'] <= area['x'] + area['width'] + 2
                and box['y'] + box['height'] <= area['y'] + area['height'] + 2)


def wait_box(page, app, expected):
    page.wait_for_function('''args => {
        const el = document.querySelector('[data-testid="app-window"][data-app-id="'+args.app+'"]');
        if (!el) return false;
        const r = el.getBoundingClientRect();
        return ['x','y','width','height'].every(k => Math.abs(r[k]-args.box[k]) <= 2);
    }''', arg={'app': app, 'box': expected}, timeout=3000)
    return window(page, app).bounding_box()


def drag_pointer(page, app, x, y):
    before = window(page, app).bounding_box()
    title = window(page, app).get_by_test_id('window-titlebar').bounding_box()
    grab_x = title['x'] + min(70, title['width'] / 3)
    grab_y = title['y'] + title['height'] / 2
    page.mouse.move(grab_x, grab_y)
    page.mouse.down()
    page.mouse.move(x, y, steps=20)
    page.mouse.up()
    return {'before': before, 'after': window(page, app).bounding_box(),
            'grab_offset': {'x': grab_x - before['x'], 'y': grab_y - before['y']}}


def check(product, output):
    output.mkdir(parents=True, exist_ok=False)
    result = {'task': 'D01-window-snap', 'passed': False, 'checks': [],
              'page_errors': [], 'console_errors': [], 'current_step': 'window_controls_regression'}
    try:
        regression = check_controls(product, output / 'regression-window-controls')
        result['regression_passed'] = regression['passed']
        if not regression['passed']:
            raise AssertionError('窗口控制回归失败：' + str(regression.get('error')))
        result['checks'].append('window_controls_regression_passed')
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
                    area = usable_area(page.get_by_test_id('desktop').bounding_box(), page.get_by_test_id('taskbar').bounding_box())
                    original = {app: window(page, app).bounding_box() for app in ('notes', 'files')}
                    result['usable_area'] = area
                    result['snap_positions'] = {}
                    # Snap right first, leaving the left window's title accessible.
                    for app, side in [('files', 'right'), ('notes', 'left')]:
                        result['current_step'] = app + ':snap_' + side
                        window(page, app).get_by_test_id('window-snap-' + side).click()
                        result['snap_positions'][app + '_' + side] = wait_box(page, app, snapped_box(area, side))
                    result['checks'].append('two_windows_side_by_side')
                    page.screenshot(path=str(output / '01-side-by-side.png'))
                    result['current_step'] = 'notes:switch_sides_without_losing_normal_backup'
                    window(page, 'notes').get_by_test_id('window-snap-right').click()
                    wait_box(page, 'notes', snapped_box(area, 'right'))
                    window(page, 'notes').get_by_test_id('window-snap-left').click()
                    wait_box(page, 'notes', snapped_box(area, 'left'))
                    for app, side in [('notes', 'left'), ('files', 'right')]:
                        result['current_step'] = app + ':minimize_restore_snapped'
                        target = window(page, app)
                        target.get_by_test_id('window-minimize').click()
                        expect(target).to_be_hidden()
                        restore = page.locator(f'[data-testid="window-restore"][data-app-id="{app}"]')
                        restore.click()
                        expect(target).to_be_visible()
                        wait_box(page, app, snapped_box(area, side))
                        result['current_step'] = app + ':close_reopen_snapped'
                        target.get_by_test_id('window-close').click()
                        expect(target).to_be_hidden()
                        page.locator(f'[data-testid="app-launcher"][data-app-id="{app}"]').click()
                        expect(target).to_have_count(1)
                        expect(target).to_be_visible()
                        result['current_step'] = app + ':unsnap_original_geometry'
                        target.get_by_test_id('window-unsnap').click()
                        wait_box(page, app, original[app])
                        result['checks'].append(app + '_snapped_restore_and_unsnap')
                    result['checks'].append('side_switch_keeps_original_unsnapped_geometry')
                    result['current_step'] = 'drag_bounds_and_unsnapped_resize'
                    page.locator('[data-testid="app-launcher"][data-app-id="notes"]').click()
                    top_left = drag_pointer(page, 'notes', area['x'] + 3, area['y'] + 3)
                    bottom_right = drag_pointer(page, 'notes', area['x'] + area['width'] - 3, area['y'] + area['height'] - 3)
                    if not within(top_left['after'], area) or not within(bottom_right['after'], area):
                        raise AssertionError('拖动导致窗口超出可用桌面')
                    if same_box(top_left['before'], top_left['after']) or same_box(bottom_right['before'], bottom_right['after']):
                        raise AssertionError('窗口没有实际拖动，不能以禁止拖动代替边界限制')
                    result['boundary_drag'] = {'top_left': top_left, 'bottom_right': bottom_right}
                    offset = top_left['grab_offset']
                    drag_pointer(page, 'notes', original['notes']['x'] + offset['x'], original['notes']['y'] + offset['y'])
                    wait_box(page, 'notes', original['notes'])
                    changed = resize(page, 'notes', 60, 40)
                    if changed['after']['width'] < changed['before']['width'] + 30:
                        raise AssertionError('退出贴靠后无法继续缩放')
                    resize(page, 'notes', -60, -40)
                    wait_box(page, 'notes', original['notes'])
                    result['checks'].append('drag_bounds_and_resize_after_unsnap')
                    page.screenshot(path=str(output / '02-restored-and-bounded.png'))
                    # Verify the other two app/side combinations without covering controls.
                    for app, side in [('files', 'left'), ('notes', 'right')]:
                        result['current_step'] = app + ':other_side_and_unsnap'
                        target = window(page, app)
                        other = 'notes' if app == 'files' else 'files'
                        other_before = window(page, other).bounding_box()
                        target.get_by_test_id('window-snap-' + side).click()
                        result['snap_positions'][app + '_' + side] = wait_box(page, app, snapped_box(area, side))
                        if not same_box(window(page, other).bounding_box(), other_before):
                            raise AssertionError('贴靠一个窗口修改了另一个窗口')
                        target.get_by_test_id('window-unsnap').click()
                        wait_box(page, app, original[app])
                    result['checks'].append('both_apps_snap_both_sides_independently')
                    result['current_step'] = 'close_and_reopen'
                    for app in ('notes', 'files'):
                        window(page, app).get_by_test_id('window-close').click()
                        expect(window(page, app)).to_be_hidden()
                    for app in ('notes', 'files'):
                        page.locator(f'[data-testid="app-launcher"][data-app-id="{app}"]').click()
                        expect(window(page, app)).to_have_count(1)
                        expect(window(page, app)).to_be_visible()
                    result['checks'].append('close_reopen_after_snap')
                    if not page.evaluate('''() => ['snap','unsnap'].every(name => typeof window.Desktop?.windows?.[name] === 'function')'''):
                        raise AssertionError('缺少统一snap/unsnap接口')
                    if result['page_errors']:
                        raise AssertionError('存在未处理JS异常')
                    result['checks'].extend(['snap_api_present', 'no_unhandled_js_errors'])
                    result['current_step'] = 'completed'
                    page.screenshot(path=str(output / '03-final-windows.png'))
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
