"""Fixed UI acceptance for two windows and focus, not full D01."""
import argparse
import json
from pathlib import Path
import traceback


def overlap(a, b):
    left, top = max(a['x'], b['x']), max(a['y'], b['y'])
    width = min(a['x'] + a['width'], b['x'] + b['width']) - left
    height = min(a['y'] + a['height'], b['y'] + b['height']) - top
    if width < 40 or height < 40:
        raise AssertionError('两窗必须有至少40×40像素的交叠区域，才能检查遮挡')
    return {'x': left + width / 2, 'y': top + height / 2}


def window(page, app):
    return page.locator(f'[data-testid="app-window"][data-app-id="{app}"]')


def click_exposed_title(page, app):
    """Find a visible title position using read-only hit tests, then click normally."""
    title = window(page, app).get_by_test_id('window-titlebar')
    box = title.bounding_box()
    if not box:
        raise AssertionError(f'{app}标题栏不可见')
    for fraction in (0.15, 0.3, 0.5, 0.7, 0.85):
        point = {'x': box['x'] + box['width'] * fraction,
                 'y': box['y'] + box['height'] / 2}
        exposed = title.evaluate('''(title, p) => {
            const top = document.elementFromPoint(p.x, p.y);
            return top && title.contains(top) && !top.closest('button');
        }''', point)
        if exposed:
            page.mouse.click(point['x'], point['y'])
            return
    raise AssertionError(f'{app}标题栏没有可点击的暴露位置')


def verify_front(page, front, back):
    point = overlap(window(page, front).bounding_box(), window(page, back).bounding_box())
    state = page.evaluate('''args => {
        const get = id => document.querySelector('[data-testid="app-window"][data-app-id="' + id + '"]');
        const f = get(args.front), b = get(args.back);
        const top = document.elementFromPoint(args.point.x, args.point.y);
        return {front_z: Number(getComputedStyle(f).zIndex),
                back_z: Number(getComputedStyle(b).zIndex),
                overlap_hit_front: !!top && f.contains(top)};
    }''', {'front': front, 'back': back, 'point': point})
    if not (state['front_z'] is not None and state['back_z'] is not None
            and state['front_z'] > state['back_z'] and state['overlap_hit_front']):
        raise AssertionError(f'{front}未真正置顶：{state}')
    return state


def drag(page, app, dx, dy):
    target = window(page, app)
    before = target.bounding_box()
    box = target.get_by_test_id('window-titlebar').bounding_box()
    x, y = box['x'] + min(80, box['width'] / 3), box['y'] + box['height'] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + dx, y + dy, steps=12)
    page.mouse.up()
    page.wait_for_function('''args => {
        const el = document.querySelector('[data-testid="app-window"][data-app-id="' + args.app + '"]');
        const r = el.getBoundingClientRect();
        return Math.abs(r.x-args.old.x)+Math.abs(r.y-args.old.y) >= 30;
    }''', arg={'app': app, 'old': before}, timeout=3000)
    return {'before': before, 'after': target.bounding_box()}


def check(product, output):
    output.mkdir(parents=True, exist_ok=False)
    result = {'task': 'D01-two-windows', 'passed': False, 'checks': [],
              'page_errors': [], 'console_errors': []}
    try:
        from playwright.sync_api import sync_playwright, expect
        index = product / 'index.html'
        if not index.is_file():
            raise FileNotFoundError(f'缺少入口：{index}')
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
                    page.goto(index.as_uri(), timeout=15000)
                    expect(page.get_by_test_id('desktop')).to_be_visible()
                    for app in ('notes', 'files'):
                        launcher = page.locator(f'[data-testid="app-launcher"][data-app-id="{app}"]')
                        expect(launcher).to_have_count(1)
                        expect(launcher).to_be_visible()
                        expect(window(page, app)).to_have_count(1)
                        expect(window(page, app)).to_be_hidden()
                        launcher.click()
                        expect(window(page, app)).to_be_visible()
                        launcher.click()
                        expect(window(page, app)).to_have_count(1)
                    result['checks'].append('two_singleton_windows_opened')
                    result['files_front'] = verify_front(page, 'files', 'notes')
                    page.screenshot(path=str(output / '01-files-front.png'))
                    click_exposed_title(page, 'notes')
                    result['notes_front'] = verify_front(page, 'notes', 'files')
                    result['checks'].append('notes_click_raises_above_files')
                    page.screenshot(path=str(output / '02-notes-front.png'))
                    click_exposed_title(page, 'files')
                    result['files_front_again'] = verify_front(page, 'files', 'notes')
                    result['checks'].append('files_click_raises_above_notes')
                    result['files_drag'] = drag(page, 'files', -60, 40)
                    click_exposed_title(page, 'notes')
                    verify_front(page, 'notes', 'files')
                    result['notes_drag'] = drag(page, 'notes', 120, 70)
                    result['checks'].append('both_windows_dragged')
                    page.screenshot(path=str(output / '03-drag.png'))
                    page.locator('[data-testid="app-launcher"][data-app-id="files"]').click()
                    window(page, 'files').get_by_test_id('window-close').click()
                    expect(window(page, 'files')).to_be_hidden()
                    expect(window(page, 'notes')).to_be_visible()
                    result['checks'].append('close_files_keeps_notes_visible')
                    window(page, 'notes').get_by_test_id('window-close').click()
                    expect(window(page, 'notes')).to_be_hidden()
                    for app in ('notes', 'files'):
                        page.locator(f'[data-testid="app-launcher"][data-app-id="{app}"]').click()
                        expect(window(page, app)).to_have_count(1)
                        expect(window(page, app)).to_be_visible()
                    result['checks'].append('both_windows_reopened')
                    api = page.evaluate('''() => ['open','close','focus'].every(name =>
                        typeof window.Desktop?.windows?.[name] === 'function')''')
                    if not api:
                        raise AssertionError('缺少统一Desktop.windows.open/close/focus接口')
                    result['checks'].append('window_manager_api_present')
                    if result['page_errors']:
                        raise AssertionError('存在未处理JavaScript异常')
                    result['checks'].append('no_unhandled_js_errors')
                    page.screenshot(path=str(output / '04-reopened.png'))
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
