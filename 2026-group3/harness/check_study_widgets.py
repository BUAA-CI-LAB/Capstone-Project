import argparse
import json
from pathlib import Path
from playwright.sync_api import sync_playwright, expect
from .check_focus_layout import check as prior


def check(product, out):
    out.mkdir(parents=True, exist_ok=True)
    r = dict(passed=False, checks=[], current_step='layout', error=None)
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, args=['--disable-gpu'])
            for w,h in [(1280,800),(1920,1080)]:
                key = f'{w}x{h}'
                r['current_step'] = key
                p = browser.new_page(viewport=dict(width=w,height=h))
                p.set_default_timeout(4000)
                p.clock.install()
                p.goto((product/'index.html').as_uri())
                get = p.get_by_test_id
                try:
                    for title in ('准备答辩','整理课程笔记'):
                        get('todo-title').fill(title)
                        get('todo-date').fill('2026-12-24')
                        get('todo-add').click()
                    expect(get('todo-item')).to_have_count(2)
                    m = p.evaluate("""() => {
                        const get=id=>document.querySelector('[data-testid="'+id+'"]');
                        const nodes=['todo-title','todo-date','todo-add'].map(get).concat(
                            [...document.querySelectorAll('[data-testid="todo-item"]')]);
                        let el=nodes[0];
                        while(el && !nodes.every(n=>el.contains(n))) el=el.parentElement;
                        for(;el;el=el.parentElement){
                            const b=el.getBoundingClientRect(), right=innerWidth-b.right;
                            const title=el.innerText+getComputedStyle(el,'::before').content;
                            if(b.top>=12 && b.top<=48 && right>=12 && right<=48 &&
                               b.width>=280 && b.width<=440 && b.bottom<=get('taskbar').getBoundingClientRect().top &&
                               title.includes('我的待办') && nodes.every(n=>{
                                 const a=n.getBoundingClientRect();
                                 return a.width>0 && a.height>0 && a.left>=b.left-1 && a.right<=b.right+1 &&
                                     a.top>=b.top-1 && a.bottom<=b.bottom+1;
                               })) return true;
                        }
                        return false;
                    }""")
                    if not m:
                        raise AssertionError('检查我的待办标题、右上卡片位置尺寸、两项列表与输入控件是否完整位于卡片内')
                    for count in ('0','1'):
                        if count=='1':
                            get('focus-start').click()
                            p.clock.fast_forward(1501000)
                            p.reload()
                        label=get('focus-count')
                        expect(label).to_have_text(count)
                        expect(label).to_be_visible()
                        parts=label.evaluate("""e=>['::before','::after'].map(k=>getComputedStyle(e,k).content)""")
                        if '已完成' not in parts[0] or '次专注' not in parts[1]:
                            raise AssertionError(f'focus-count 前后说明缺失 {parts}')
                        p.screenshot(path=str(out/f'{key}-{count}.png'))
                    r['checks'].append(key+'-widgets')
                except Exception:
                    p.screenshot(path=str(out/'failure.png'))
                    raise
                finally:
                    p.close()
            browser.close()
        r['current_step']='regression'
        previous=prior(product,out/'regression')
        r['checks'].extend(previous['checks'])
        if not previous['passed']:
            raise AssertionError(previous['error'])
        r.update(passed=True,current_step='completed')
    except Exception as exc:
        r['error']=f'{type(exc).__name__}: {exc}'
    (out/'result.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf8')
    return r


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('product','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    result=check(args.product.resolve(),args.output.resolve())
    print(json.dumps(result,ensure_ascii=False))
    raise SystemExit(int(not result['passed']))
