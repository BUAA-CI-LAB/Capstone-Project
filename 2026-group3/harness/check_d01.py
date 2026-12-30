"""Read-only browser acceptance for D01-smoke, not full D01."""
import argparse
import json
from pathlib import Path
import traceback


def check(product, output):
    output.mkdir(parents=True, exist_ok=False)
    result = {'task': 'D01-smoke', 'passed': False, 'checks': [], 'page_errors': [], 'console_errors': []}
    page = context = browser = None
    try:
        from playwright.sync_api import sync_playwright, expect
        index = product / 'index.html'
        if not index.is_file():
            raise FileNotFoundError(f'缺少产物入口：{index}')
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, args=['--disable-gpu'])
            try:
                context = browser.new_context(viewport={'width': 1280, 'height': 800}, accept_downloads=False)
                context.route('http://**/*', lambda route: route.abort())
                context.route('https://**/*', lambda route: route.abort())
                context.tracing.start(screenshots=True, snapshots=True, sources=True)
                page = context.new_page()
                page.set_default_timeout(5000)
                page.on('pageerror', lambda exc: result['page_errors'].append(str(exc)))
                page.on('console', lambda msg: result['console_errors'].append(msg.text) if msg.type == 'error' else None)
                try:
                    page.goto(index.as_uri(), timeout=15000)
                    expect(page.get_by_test_id('desktop')).to_be_visible()
                    result['checks'].append('desktop_visible')
                    launcher = page.locator('[data-testid="app-launcher"][data-app-id="notes"]')
                    window = page.locator('[data-testid="app-window"][data-app-id="notes"]')
                    expect(window).to_be_hidden()
                    launcher.click()
                    expect(window).to_have_count(1)
                    expect(window).to_be_visible()
                    result['checks'].append('window_opened')
                    page.screenshot(path=str(output / '01-open.png'))
                    before = window.bounding_box()
                    title = window.get_by_test_id('window-titlebar').bounding_box()
                    if not before or not title:
                        raise AssertionError('窗口或标题栏没有可见边界')
                    x, y = title['x'] + min(80, title['width'] / 3), title['y'] + title['height'] / 2
                    page.mouse.move(x, y)
                    page.mouse.down()
                    page.mouse.move(x + 120, y + 70, steps=12)
                    page.mouse.up()
                    page.wait_for_function('''old => {
                        const el = document.querySelector('[data-testid="app-window"][data-app-id="notes"]');
                        if (!el) return false;
                        const r = el.getBoundingClientRect();
                        return Math.abs(r.x-old.x)+Math.abs(r.y-old.y) >= 30;
                    }''', arg=before, timeout=3000)
                    result['checks'].append('window_dragged')
                    result['position_before'] = before
                    result['position_after'] = window.bounding_box()
                    page.screenshot(path=str(output / '02-drag.png'))
                    window.get_by_test_id('window-close').click()
                    expect(window).to_be_hidden()
                    result['checks'].append('window_closed')
                    launcher.click()
                    expect(window).to_have_count(1)
                    expect(window).to_be_visible()
                    result['checks'].append('window_reopened')
                    page.screenshot(path=str(output / '03-reopen.png'))
                    if result['page_errors']:
                        raise AssertionError('存在未处理JavaScript异常')
                    result['checks'].append('no_unhandled_js_errors')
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
