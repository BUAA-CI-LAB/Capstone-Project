import argparse
import json
from pathlib import Path
from playwright.sync_api import sync_playwright
from .check_workspace import check as regression


def check(product, out):
    out.mkdir(exist_ok=True, parents=True)
    r = dict(passed=False, checks=[], layouts={}, error=None, current_step="layout")
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, args=["--disable-gpu"])
            for w, h in [(1280, 800), (1920, 1080)]:
                key = f"{w}x{h}"
                r["current_step"] = key
                page = browser.new_page(viewport=dict(width=w, height=h))
                page.set_default_timeout(4000)
                page.goto((product / "index.html").as_uri())
                page.get_by_test_id("focus-time").wait_for()
                page.screenshot(path=str(out / (key + ".png")))
                m = page.evaluate("""() => {
                    const get = id => document.querySelector('[data-testid="'+id+'"]');
                    const time=get('focus-time'), bar=get('taskbar').getBoundingClientRect();
                    const controls=['time','mode','start','pause','reset','count'].map(k=>get('focus-'+k));
                    let panel=time;
                    while(panel && !controls.every(c=>c && panel.contains(c))) panel=panel.parentElement;
                    if(!panel) throw Error('缺少番茄钟控件');
                    const b=panel.getBoundingClientRect(), t=get('todo-title').getBoundingClientRect();
                    const style=getComputedStyle(time);
                    const lum=color=>{
                        if(!color.startsWith('rgb(')) return null;
                        const [r,g,b]=color.slice(4,-1).split(',').map(v=>{
                            const n=Number(v)/255;
                            return n<=0.04045?n/12.92:((n+0.055)/1.055)**2.4;
                        });
                        return .2126*r+.7152*g+.0722*b;
                    };
                    const fg=lum(style.color), bg=lum(style.backgroundColor);
                    const contrast=fg===null || bg===null || style.backgroundImage!=='none'
                        ? 0 : (fg+.05)/(bg+.05);
                    return {color:style.color, background:style.backgroundColor, luminance:fg, contrast,
                        left:b.left, gap:bar.top-b.bottom, width:b.width,height:b.height,
                        font:parseFloat(getComputedStyle(time).fontSize),
                        overlap:t.width>0 && t.height>0 && t.left<b.right && t.right>b.left && t.bottom>b.top && t.top<b.bottom,
                        visible:controls.every(c=>{
                            const a=c.getBoundingClientRect();
                            return a.width>0 && a.height>0 && a.top>=0 && a.bottom<=bar.top && a.left>=0 && a.right<=innerWidth && getComputedStyle(c).visibility==='visible';
                        })};
                }""")
                r["layouts"][key] = m
                if not (12 <= m["left"] <= 44 and 12 <= m["gap"] <= 44 and
                        m["width"] >= 280 and m["height"] >= 155 and m["font"] >= 44
                        and m["visible"] and not m["overlap"]):
                    raise AssertionError(f"{key} 番茄钟布局不符 {m}")
                if (m["luminance"] or 0) < .55 or m["contrast"] < 4.5:
                    raise AssertionError(f"{key} 请将 focus-time 本身设为亮青字 #67E8F9 和不透明纯色深蓝底 #10243B，当前 {m}")
                r["checks"].append(key)
                page.close()
            browser.close()
        r["current_step"] = "regression"
        prior = regression(product, out / "regression", "restore")
        r["checks"].extend(prior["checks"])
        if not prior["passed"]:
            raise AssertionError(prior["error"])
        r.update(passed=True, current_step="completed")
    except Exception as exc:
        r["error"] = f"{type(exc).__name__}: {exc}"
    (out/"result.json").write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf8")
    return r


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("product", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    result = check(args.product.resolve(), args.output.resolve())
    print(json.dumps(result, ensure_ascii=False))
    raise SystemExit(int(not result["passed"]))
