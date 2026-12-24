"""M5 acceptance through real Chromium input, without calling app setters."""

from __future__ import annotations

import functools
import json
import math
import sys
import tempfile
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageStat
from playwright.sync_api import Page, TimeoutError as BrowserTimeout, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness.browser_tool import _QuietHandler

STOPS = {"overview": 0, "forbidden_city": .25, "cbd": .55, "olympic": .82, "night": 1}
DESKTOP = {"width": 1280, "height": 720}
LAPTOP = {"width": 1024, "height": 720}

# Inspect rendered bounds rather than requiring a particular CSS property,
# layout system, or orientation for the progress track.
LAYOUT = """() => {
    const canvas = [...document.querySelectorAll('canvas')].find(c =>
        c.clientWidth > innerWidth * .9 && c.clientHeight > innerHeight * .9);
    const gl = canvas?.getContext('webgl2') || canvas?.getContext('webgl');
    const fill = document.getElementById('progress-fill');
    const bar = fill?.getBoundingClientRect(), track = fill?.parentElement.getBoundingClientRect();
    const inView = el => {
        if (!el?.checkVisibility({opacityProperty:true, visibilityProperty:true})) return false;
        const r = el.getBoundingClientRect();
        return r.width > 0 && r.height > 0 && r.left >= -2 && r.right <= innerWidth+2
            && r.top >= -2 && r.bottom <= innerHeight+2;
    };
    const active = [...document.querySelectorAll('[data-chapter].active')]
        .filter(el => inView(el) && el.innerText.trim().length > 0);
    const nav = [...document.querySelectorAll('[data-nav]')].filter(el =>
        el.classList.contains('active') || ['true','page','step'].includes(el.getAttribute('aria-current')));
    return {
        canvas:inView(canvas) && !!gl && !gl.isContextLost(),
        glError:gl?.getError(), aspect:window.__camera.aspect,
        bufferAspect:gl && gl.drawingBufferWidth / gl.drawingBufferHeight,
        viewport: [innerWidth, innerHeight], overflow:document.documentElement.scrollWidth-innerWidth,
        landmarks:Object.keys(window.__landmarks).filter(k=>window.__landmarks[k].visible),
        cards:active.map(el => el.dataset.chapter), nav:nav.map(el => el.dataset.nav),
        fractions:inView(fill) ? [bar.width/track.width, bar.height/track.height,
            bar.width/innerWidth, bar.height/innerHeight].filter(Number.isFinite) : []
    };
}"""

# A hover treatment can live on an underline, a child element, or the button.
STYLE = """el => [el,...el.querySelectorAll('*')].flatMap(node =>
    [null, '::before', '::after'].map(pseudo => {
        const c = getComputedStyle(node,pseudo);
        return [c.color,c.background,c.borderColor,c.boxShadow,c.textShadow,c.transform,
            c.opacity,c.filter,c.textDecoration,c.scale,c.translate,c.fill,c.stroke,c.width,c.height];
    }))"""


def require(ok: bool, message: str) -> None:
    if not ok:
        raise AssertionError(message)


def check_page(page: Page, url: str, shots: Path, result: dict) -> None:
    def wait(predicate: str, expected, label: str, timeout: int = 16000):
        try:
            page.wait_for_function(
                f"x => {{const s = window.__app.getState(); return ({predicate});}}",
                arg=expected, timeout=timeout,
            )
        except BrowserTimeout:
            state = page.evaluate("() => window.__app.getState()")
            raise AssertionError(f"{label} did not settle to {expected}, state={state}") from None

    def shot(name: str) -> Path:
        dest = shots / f"{name}.png"
        page.screenshot(path=dest, timeout=90000)
        result["screenshots"].append(str(dest))
        return dest

    def camera():
        return page.evaluate("() => [__camera.position.toArray(), __camera.quaternion.toArray()]")

    def check_layout(progress: float, chapter: str):
        # Let the card transition and the progress bar catch up to the scene.
        page.wait_for_timeout(500)
        layout = page.evaluate(LAYOUT)
        w, h = layout["viewport"]
        require(layout["canvas"] and layout["glError"] == 0, f"Missing or unhealthy WebGL canvas: {layout}")
        for key in ("aspect", "bufferAspect"):
            require(math.isclose(layout[key], w / h, rel_tol=.035), f"Stale {key} after resize: {layout}")
        require(layout["overflow"] <= 2, f"Horizontal overflow at {w}px: {layout['overflow']}px")
        require(layout["cards"] == [chapter], f"Expected one visible non-empty {chapter} card: {layout}")
        require(set(layout["nav"]) == {chapter}, f"Navigation not synced to {chapter}: {layout}")
        district = {"overview": "forbidden_city", "night": "cbd"}.get(chapter,chapter)
        require(layout["landmarks"] == [district], f"{chapter} should show only {district}: {layout}")
        if 0 < progress < 1:
            require(any(abs(x - progress) <= .05 for x in layout["fractions"]),
                    f"#progress-fill out of sync at {progress}: {layout['fractions']}")
        result["layouts"].append({"width": w, "chapter": chapter, "progress": progress})

    def navigate(chapter: str):
        nav = page.locator(f'[data-nav="{chapter}"]:visible').first
        nav.click()
        p = STOPS[chapter]
        wait("s.chapter === x[0] && Math.abs(s.progress-x[1]) < .012", [chapter, p], "chapter click")
        check_layout(p, chapter)

    page.set_default_timeout(7000)
    page.goto(url + "?p=0.37", wait_until="domcontentloaded", timeout=30000)
    page.wait_for_function("() => window.__sceneReady && window.__app?.getState && window.__camera",
                           timeout=25000)
    state = page.evaluate("() => window.__app.getState()")
    require(abs(state["progress"] - .37) < .005, f"?p=0.37 did not snap on load: {state}")
    require(state["chapter"] in STOPS and not state["orbitEnabled"], f"Unexpected initial state: {state}")
    check_layout(.37, state["chapter"])
    shot("desktop-p037")

    # A mouse move should change the camera even without a button pressed.
    page.mouse.move(250, 350)
    page.wait_for_timeout(500)
    position, rotation = camera()
    page.mouse.move(1030, 350)
    wait("__camera.position.distanceTo({x:x[0][0],y:x[0][1],z:x[0][2]}) > .04 || "
         "__camera.quaternion.toArray().some((q,i)=>Math.abs(q-x[1][i]) > .0001)",
         [position, rotation], "mouse parallax", 5000)
    result["parallax"] = True

    # Scroll the document itself, then use a real wheel over the viewport.
    page.evaluate("() => window.scrollTo(0, (document.documentElement.scrollHeight-innerHeight)*.25)")
    wait("Math.abs(s.progress-.25)<.01 && s.chapter==='forbidden_city'", .25, "scroll")
    check_layout(.25, "forbidden_city")
    page.mouse.move(640, 360)
    before = camera()[0]
    page.mouse.wheel(0, 400)
    wait("s.progress > .28 && __camera.position.distanceTo({x:x[0],y:x[1],z:x[2]})>4", before, "wheel")
    result["wheel_progress"] = page.evaluate("() => __app.getState().progress")

    navigate("overview")
    cbd = page.locator('[data-nav="cbd"]:visible').first
    previous = cbd.evaluate(STYLE)
    cbd.hover()
    page.wait_for_timeout(300)
    require(previous != cbd.evaluate(STYLE), "Hovering an inactive navigation button gave no visual feedback")
    result["hover"] = True
    navigate("forbidden_city")
    navigate("cbd")

    # Check that changing modes actually changes the pixels of the scene.
    luma = {}
    for mode in ("day", "night", "dusk"):
        page.locator(f'[data-mode="{mode}"]:visible').first.click()
        wait("s.mode===x", mode, "lighting mode", 6000)
        page.wait_for_timeout(900)
        with Image.open(shot("cbd-" + mode)) as image:
            w, h = image.size
            center = image.crop((w // 4, h // 5, 3*w // 4, 4*h // 5))
            luma[mode] = round(ImageStat.Stat(center.convert("L")).mean[0], 2)
    result["mode_luma"] = luma
    require(luma["day"] > luma["night"] + 3, f"Day/night controls do not visibly change scene: {luma}")

    orbit = page.locator("#orbit-toggle:visible").first
    orbit.click()
    wait("s.orbitEnabled===true", True, "enable orbit", 6000)
    page.mouse.move(565, 345)
    start = camera()[0]
    page.mouse.down()
    try:
        page.mouse.move(810, 400, steps=6)
    finally:
        page.mouse.up()
    wait("__camera.position.distanceTo({x:x[0],y:x[1],z:x[2]})>5", start, "orbit drag", 7000)
    result["orbit_displacement"] = round(math.dist(camera()[0], start), 2)
    orbit.click()
    wait("s.orbitEnabled===false", False, "disable orbit", 6000)
    navigate("night")
    page.set_viewport_size(LAPTOP)
    page.wait_for_timeout(400)
    navigate("olympic")
    shot("laptop-olympic")


def verify_interactions(*, exercise=check_page, module="m5-interactions") -> dict:
    errors = []
    result = {"module": module, "passed": False, "errors": errors, "screenshots": [], "layouts": []}
    if not (ROOT / "product" / "index.html").is_file():
        errors.append("Missing product/index.html")
        return result
    folder = ROOT / "traces" / "verify_shots"
    folder.mkdir(parents=True, exist_ok=True)
    shots = Path(tempfile.mkdtemp(prefix=module + "-", dir=folder))
    handler = functools.partial(_QuietHandler, directory=str(ROOT / "product"))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        origin = f"http://127.0.0.1:{server.server_port}/"
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(headless=True, args=[
                    "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                    "--enable-webgl", "--ignore-gpu-blocklist",
                ])
                page = browser.new_page(viewport=DESKTOP, service_workers="block")
                page.route("**/*", lambda r: r.continue_() if r.request.url.startswith(
                    (origin, "blob:", "data:")) else r.abort("blockedbyclient"))
                page.on("pageerror", lambda exc: errors.append(str(exc)))
                page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
                page.on("response", lambda r: errors.append(f"{r.status} {r.url}") if r.status >= 400 else None)
                page.on("requestfailed", lambda r: errors.append(f"{r.failure} {r.url}"))
                try:
                    exercise(page, origin + "index.html", shots, result)
                except Exception as exc:
                    errors.append(f"{type(exc).__name__}: {exc}")
                    page.screenshot(path=shots / "failure.png", timeout=90000)
                    result["screenshots"].append(str(shots / "failure.png"))
                finally:
                    browser.close()
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
        finally:
            server.shutdown()
    result["passed"] = not errors
    (shots / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    report = verify_interactions()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["passed"] else 1)
