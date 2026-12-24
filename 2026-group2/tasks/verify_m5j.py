"""Drive the desktop keyboard, right mouse and on-screen flight controls in Chromium."""

from __future__ import annotations

import json
import math
from pathlib import Path

from playwright.sync_api import Page, TimeoutError as BrowserTimeout

from verify_interactions import LAYOUT, LAPTOP, require, verify_interactions

FLIGHT = """() => {
    const s=__app.getState(), gl=__renderer.getContext();
    const forward=__camera.getWorldDirection(new __THREE.Vector3());
    const panel=document.querySelector('#explore-panel');
    const box=panel?.getBoundingClientRect();
    return {p:s.progress, flying:s.exploreEnabled, orbit:s.orbitEnabled,
        eye:__camera.position.toArray(), dir:forward.toArray(), fov:__camera.fov,
        district:Object.keys(__landmarks).filter(k=>__landmarks[k].visible),
        gl:gl.getError(), lost:gl.isContextLost(), scroll:scrollY,
        panel:!!(panel?.checkVisibility({opacityProperty:true,visibilityProperty:true})
            && box.width>20 && box.height>20 && box.left>innerWidth*.58
            && box.right<=innerWidth+1 && box.top>=0 && box.bottom<=innerHeight+1)};
}"""

FRAMES = """async n => {
    for (let i=0; i<n; ++i) await new Promise(requestAnimationFrame);
}"""


def measure(page: Page) -> dict:
    state = page.evaluate(FLIGHT)
    require(not state["gl"] and not state["lost"], f"Unhealthy WebGL in exploration {state}")
    return state


def hold(page: Page, key: str, pointer: bool = False) -> tuple[dict, dict]:
    """Use real press/release pairs. Wait for motion even on software graphics."""
    before = measure(page)
    turn = key.startswith("Arrow")
    vector = "dir" if turn else "eye"
    code = key if turn else "Key" + key.upper()
    if pointer:
        button = page.locator(f'[data-flight-key="{code}"]:visible')
        button.hover(timeout=15000)
        page.mouse.down()
    else:
        page.keyboard.down(key)
    try:
        test = """x => {
            const v=x[0]?__camera.getWorldDirection(new __THREE.Vector3()):__camera.position;
            return v.distanceTo(new __THREE.Vector3(...x[1])) > (x[0] ? .035 : .45);
        }"""
        page.wait_for_function(test, arg=[turn, before[vector]], timeout=18000)
    except BrowserTimeout:
        raise AssertionError(f"Camera did not respond to {key} pointer={pointer} at {measure(page)}") from None
    finally:
        if pointer:
            page.mouse.up()
        else:
            page.keyboard.up(key)
    after = measure(page)
    require(after.get("flying") and not after["orbit"] and after["district"] == before["district"]
            and abs(after["p"]-before["p"]) < .002, f"{key} lost flight or district {after}")
    if turn:
        require(math.dist(before["eye"], after["eye"]) < .1, f"Turning moved the camera with {key}")
        x, y, z = before["dir"]
        u, v, w = after["dir"]
        change = {"ArrowRight": x*w-z*u, "ArrowLeft": z*u-x*w, "ArrowUp": v-y, "ArrowDown": y-v}
        require(change[key] > .001, f"{key} turned the wrong way {before['dir']} to {after['dir']}")
    else:
        x, _, z = before["dir"]
        dx, dy, dz = (b-a for a, b in zip(before["eye"], after["eye"]))
        along, across = dx*x+dz*z, dz*x-dx*z
        length = math.hypot(dx, dy, dz)
        require({"w": along, "s": -along, "a": -across, "d": across, "q": -dy, "e": dy}[key]
                > length*.42, f"Unexpected {key} direction {before['eye']} to {after['eye']}")
    return before, after


def exercise_flight(page: Page, url: str, shots: Path, result: dict) -> None:
    def snapshot(label: str):
        dest = shots / (label + ".png")
        page.screenshot(path=dest, timeout=90000)
        result["screenshots"].append(str(dest))

    def check_view(p, district):
        pos = measure(page)
        require(abs(pos["p"]-p) < .002 and pos["district"] == [district],
                f"Wrong flight scene at {p}: {pos}")
        return pos

    def toggle():
        page.locator("#explore-toggle:visible").click(timeout=20000)
        page.evaluate(FRAMES, 2)
        page.wait_for_timeout(350)

    def reset(saved):
        page.keyboard.press("r")
        page.evaluate(FRAMES, 2)
        pos = measure(page)
        require(pos["flying"] and math.dist(saved["eye"], pos["eye"]) < .15
                and math.dist(saved["dir"], pos["dir"]) < .01, f"R failed to restore entry {pos}")

    result["flight"] = []
    page.goto(url+"?p=0.305", wait_until="domcontentloaded", timeout=90000)
    page.wait_for_function("window.__sceneReady === true", timeout=60000)
    page.mouse.move(640, 360)
    page.wait_for_timeout(1000)
    start = check_view(.305, "forbidden_city")
    require(not start.get("flying") and not start["panel"], "Flight panel shown before entry")
    toggle()
    entry = check_view(.305, "forbidden_city")
    require(entry.get("flying") and entry["panel"] and not entry["orbit"],
            f"Missing right side control panel {entry}")
    require(math.dist(start["eye"], entry["eye"]) < 1 and math.dist(start["dir"], entry["dir"]) < .04
            and abs(start["fov"]-entry["fov"]) < .2, f"Pose jumped when entering {entry}")
    snapshot("palace-controls")
    for key in ("w", "s", "a", "d", "e", "q", "ArrowRight", "ArrowLeft", "ArrowUp", "ArrowDown"):
        before, after = hold(page, key)
        result["flight"].append([key, round(math.dist(before["eye"], after["eye"]), 3)])
    reset(entry)
    page.mouse.move(500, 385)
    page.mouse.down(button="right")
    try:
        page.mouse.move(680, 300, steps=4)
    finally:
        page.mouse.up(button="right")
    page.evaluate(FRAMES, 2)
    aimed = measure(page)
    require(aimed["dir"][0] > entry["dir"][0] + .04 and aimed["dir"][1] > entry["dir"][1] + .02
            and math.dist(entry["eye"], aimed["eye"]) < .15, f"Right mouse aim failed {aimed}")
    page.mouse.wheel(0, 880)
    page.evaluate(FRAMES, 3)
    frozen = check_view(.305, "forbidden_city")
    require(abs(frozen["scroll"] - entry["scroll"]) <= 1.1, "Wheel leaked during free flight")
    reset(entry)
    page.keyboard.press("Escape")
    page.mouse.move(640, 360)
    page.evaluate(FRAMES, 3)
    page.wait_for_timeout(500)
    back = check_view(.305, "forbidden_city")
    require(not back["flying"] and not back["panel"] and math.dist(back["eye"], start["eye"]) < 1,
            f"Escape did not restore the tour {back}")

    page.locator('[data-nav="cbd"]:visible').first.click()
    page.mouse.move(640, 360)
    page.evaluate(FRAMES, 3)
    page.wait_for_timeout(650)
    check_view(.55, "cbd")
    hold(page, "w")
    page.set_viewport_size(LAPTOP)
    page.evaluate(FRAMES, 3)
    page.wait_for_timeout(400)
    cbd = check_view(.55, "cbd")
    require(cbd["flying"] and cbd["panel"], f"Entry by WASD or resizing failed {cbd}")
    snapshot("cbd-laptop")
    for key in ("e", "ArrowRight", "s"):
        hold(page, key, pointer=True)
    page.locator('[data-nav="olympic"]:visible').first.click()
    page.evaluate(FRAMES, 3)
    page.wait_for_timeout(700)
    park = check_view(.82, "olympic")
    require(not park["flying"] and not park["panel"], "Chapter selection left flight enabled")
    toggle()
    hold(page, "w")
    snapshot("park-flight")
    toggle()
    restored = check_view(.82, "olympic")
    require(not restored["flying"] and page.evaluate(LAYOUT)["cards"] == ["olympic"],
            f"Clicking exit did not restore captions {restored}")
    page.mouse.move(512, 360)
    page.mouse.wheel(0, -400)
    page.wait_for_function("__app.getState().progress < .81", timeout=16000)


if __name__ == "__main__":
    report = verify_interactions(exercise=exercise_flight, module="m5j-explore")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["passed"] else 1)
