"""Measure clearance against independent world dimensions using a real keyboard."""

from __future__ import annotations

import json
import math
from pathlib import Path

from playwright.sync_api import Page

from verify_interactions import require, verify_interactions
from verify_m5j import FRAMES, hold, measure

# Observe movement over a fixed amount of capped simulation time. On Spark's
# CPU graphics a frame can take longer than the camera controller time cap.
RECORD = """async seconds => {
    const frames = [];
    let t = 0, previous = performance.now();
    do {
        const now = await new Promise(requestAnimationFrame);
        t += Math.min(.1, Math.max(.001, (now-previous)/1000));
        previous = now;
        frames.push(__camera.position.toArray());
    } while(t < seconds && frames.length < 1800);
    return frames;
}"""


def sprint(page: Page, key: str, seconds: float) -> list[list[float]]:
    page.keyboard.down("Shift")
    page.keyboard.down(key)
    try:
        return page.evaluate(RECORD, seconds)
    finally:
        page.keyboard.up(key)
        page.keyboard.up("Shift")


def exercise_clearance(page: Page, url: str, shots: Path, result: dict) -> None:
    result["routes"] = []
    for p, district, subject, duration in [
        (.305, "forbidden_city", "Taihe Hall", 1.22),
        (.655, "cbd", "China Zun", 3.22),
        (.775, "olympic", "Bird's Nest", 1.65),
        (.89, "olympic", "Water Cube", 1.65),
    ]:
        page.goto(url + f"?p={p}", wait_until="domcontentloaded", timeout=90000)
        page.wait_for_function("window.__sceneReady === true", timeout=60000)
        page.wait_for_timeout(650)
        initial = measure(page)
        require(initial["district"] == [district], f"Wrong initial district at {p}")
        if district == "olympic":
            # Keyboard entry via S, then reset to the very first pose.
            hold(page, "s")
            page.keyboard.press("r")
            page.evaluate(FRAMES, 2)
            down = sprint(page, "q", 1.05)
            floor = min(v[1] for v in down)
            require(2.9 <= floor <= 5.7, f"Park floor out of range {floor} at {p}")
        path = sprint(page, "w", duration)
        end = measure(page)
        require(end.get("flying") and not end["orbit"] and abs(end["p"]-p) < .002
                and end["district"] == [district], f"Flight escaped the district {end}")
        z = min(v[2] for v in path)
        if subject == "Taihe Hall":
            require(74 <= z < 78, f"Expected to stop in front of Taihe Hall, reached Z={z}")
            require(abs(end["eye"][1]-initial["eye"][1]) < .2, "W changed eye height")
        elif subject == "China Zun":
            near = [v for v in path if abs(v[0]-86) <= 7.05]
            require(near and -16.4 <= min(v[2] for v in near) < -11,
                    f"Expected clearance at China Zun facade, reached {end['eye']}")
        elif subject == "Bird's Nest":
            distance = min(math.hypot((x+64)/19.9, (pz+48)/22.3) for x, _, pz in path)
            require(1.025 <= distance < 1.23, f"Stadium radius clearance {distance}")
        else:
            require(-37.6 <= z < -33.9, f"Water Cube clearance Z={z}")
        result["routes"].append({"p": p, "subject": subject, "frames": len(path),
                                 "end": [round(x, 2) for x in end["eye"]]})
        dest = shots / f"stop-{p}.png"
        page.screenshot(path=dest, timeout=90000)
        result["screenshots"].append(str(dest))
        hold(page, "s")
        page.keyboard.press("r")
        page.evaluate(FRAMES, 3)
        reset = measure(page)
        require(math.dist(initial["eye"], reset["eye"]) < .25, f"Reset failed after {subject}")
        if p == .305:
            up = sprint(page, "e", 2.7)
            require(54 <= max(v[1] for v in up) <= 60, "Palace height guard failed")
            page.keyboard.press("r")
        page.keyboard.press("Escape")
        page.evaluate(FRAMES, 3)
        restored = measure(page)
        require(not restored["flying"] and abs(restored["p"]-p) < .002,
                f"Exit lost the original shot at {p}")


if __name__ == "__main__":
    report = verify_interactions(exercise=exercise_clearance, module="m5k-clearance")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["passed"] else 1)
