"""Cumulative offline checks for the personal focus desktop."""
import argparse
import json
import traceback
from pathlib import Path
from .check_studyos_files import check as previous
from .check_ui_shell import launcher
from .check_two_windows import window, drag
from .check_window_controls import resize, same_box
from .check_window_snap import usable_area, snapped_box, wait_box
from .check_filesystem import equal


def todo(p):
    from playwright.sync_api import expect
    get = p.get_by_test_id
    for title in ('复习课件','整理笔记'):
        get('todo-title').fill(title)
        get('todo-date').fill('2026-12-24')
        get('todo-add').click()
    rows = get('todo-item')
    expect(rows).to_have_count(2)
    row = rows.filter(has_text='复习课件')
    expect(row).to_contain_text('2026-12-24')
    row.get_by_test_id('todo-done').check()
    p.reload()
    expect(row.get_by_test_id('todo-done')).to_be_checked()
    rows.filter(has_text='整理笔记').get_by_test_id('todo-delete').click()
    p.reload()
    expect(rows).to_have_count(1)
    expect(row).to_be_visible()


def timer(p):
    from playwright.sync_api import expect
    get = p.get_by_test_id
    clock = get('focus-time')
    expect(clock).to_have_text('25:00')
    get('focus-start').click()
    p.clock.fast_forward(4000)
    get('focus-pause').click()
    frozen = clock.inner_text().strip()
    if not frozen.startswith('24:'):
        raise AssertionError('专注计时未正常倒数 '+frozen)
    p.clock.fast_forward(5000)
    expect(clock).to_have_text(frozen)
    get('focus-start').click()
    p.clock.fast_forward(1501000)
    expect(clock).to_have_text('00:00')
    expect(get('focus-count')).to_have_text('1')
    get('focus-reset').click()
    expect(clock).to_have_text('25:00')
    get('focus-mode').select_option('break')
    expect(clock).to_have_text('05:00')
    get('focus-start').click()
    p.clock.fast_forward(302000)
    expect(clock).to_have_text('00:00')
    p.reload()
    expect(get('focus-count')).to_have_text('1')


def verify(p):
    from playwright.sync_api import expect
    expect(window(p,'notes')).to_be_visible()
    expect(p.get_by_test_id('notes-editor')).to_have_value('明日复习提纲')
    expect(p.get_by_test_id('notes-path')).to_have_value('/课程.txt')
    expect(launcher(p,'calculator')).to_have_attribute('data-window-state','minimized')
    expect(window(p,'files')).to_be_visible()
    area = usable_area(p.get_by_test_id('desktop').bounding_box(),p.get_by_test_id('taskbar').bounding_box())
    wait_box(p,'notes',snapped_box(area,'left'))
    expect(p.get_by_test_id('todo-item')).to_contain_text('复习课件')
    expect(p.get_by_test_id('focus-count')).to_have_text('1')


def restore(p):
    launcher(p,'files').click()
    drag(p,'files',65,30)
    resize(p,'files',50,30)
    box = window(p,'files').bounding_box()
    launcher(p,'notes').click()
    get = p.get_by_test_id
    get('notes-path').fill('/课程.txt')
    get('notes-editor').fill('明日复习提纲')
    get('notes-save').click()
    window(p,'notes').get_by_test_id('window-snap-left').click()
    launcher(p,'calculator').click()
    window(p,'calculator').get_by_test_id('window-minimize').click()
    p.reload()
    verify(p)
    if not same_box(window(p,'files').bounding_box(),box):
        raise AssertionError('文件窗口位置尺寸未恢复')


def transfer(p,browser,out):
    from playwright.sync_api import expect
    get = p.get_by_test_id
    get('settings-toggle').click()
    get('theme-select').select_option('dark')
    get('wallpaper-select').select_option('sunset')
    get('settings-toggle').click()
    with p.expect_download() as event:
        get('workspace-export').click()
    raw = event.value.path().read_bytes()
    data = json.loads(raw)
    equal(data['format'],'StudyOS','格式')
    equal(data['version'],1,'版本')
    equal(data['focusCount'],1,'专注次数')
    (out/'demo.json').write_bytes(raw)
    ctx = browser.new_context(offline=True,viewport={'width':1100,'height':720})
    try:
        q=ctx.new_page()
        q.set_default_timeout(6000)
        q.goto(p.url)
        get=q.get_by_test_id
        expect(get('todo-item')).to_have_count(0)
        def load(blob):
            get('workspace-import').set_input_files(dict(name='demo.json',mimeType='application/json',buffer=blob))
        load(b'{}')
        expect(get('workspace-status')).to_have_attribute('data-state','error')
        expect(get('workspace-status')).to_be_visible()
        with q.expect_event('dialog', timeout=6000):
            q.once('dialog',lambda dialog:dialog.dismiss())
            load(raw)
        expect(get('todo-item')).to_have_count(0)
        q.once('dialog',lambda dialog:dialog.accept())
        load(raw)
        verify(q)
        q.reload()
        verify(q)
        expect(get('desktop')).to_have_attribute('data-theme','dark')
        expect(get('desktop')).to_have_attribute('data-wallpaper','sunset')
        q.screenshot(path=str(out/'imported.png'))
    finally:
        ctx.close()


def check(product,out,stage):
    out.mkdir(parents=True,exist_ok=False)
    r=dict(task='S04-'+stage,passed=False,checks=[],current_step='file-text')
    try:
        old=previous(product,out/'regression','file-text')
        if not old['passed']:
            raise AssertionError(old.get('error'))
        r['checks'].append('file-text')
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            browser=pw.chromium.launch(headless=True,args=['--disable-gpu'])
            ctx=browser.new_context(offline=True,viewport={'width':1280,'height':800})
            ctx.tracing.start(screenshots=True,snapshots=True)
            p=ctx.new_page()
            p.set_default_timeout(6000)
            errors=[]
            p.on('pageerror',lambda e:errors.append(str(e)))
            try:
                if stage!='todos':
                    p.clock.install()
                p.goto((product/'index.html').as_uri())
                for key,fn in [('todos',todo),('focus',timer),('restore',restore),('transfer',lambda page:transfer(page,browser,out))]:
                    r['current_step']=key
                    fn(p)
                    if errors:
                        raise AssertionError(errors)
                    r['checks'].append(key)
                    p.screenshot(path=str(out/(key+'.png')))
                    if key==stage:
                        break
            except Exception:
                p.screenshot(path=str(out/'failure.png'))
                raise
            finally:
                ctx.tracing.stop(path=str(out/'browser-trace.zip'))
                browser.close()
        r.update(passed=True,current_step='completed')
    except Exception as exc:
        r.update(error=f"{r['current_step']} {type(exc).__name__}: {exc}",traceback=traceback.format_exc())
    (out/'result.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf8')
    return r


def main(stage):
    parser=argparse.ArgumentParser()
    for name in ('product','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    result=check(args.product.resolve(),args.output.resolve(),stage)
    print(json.dumps(result,ensure_ascii=False))
    return 0 if result['passed'] else 1
