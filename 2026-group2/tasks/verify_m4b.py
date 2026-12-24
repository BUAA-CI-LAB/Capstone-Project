"""Check the desktop route, district separation and landmark framing at real URL stops."""

from __future__ import annotations

import json
import math
from pathlib import Path

from verify_common import assert_base_health, assert_composition, finish_verify, run_inspect
from verify_m2d import WORLD_PROBE, check_location

CHAPTERS = [(0, "overview"), (.095, "forbidden_city"), (.40, "cbd"), (.69, "olympic"), (.925, "night")]


def main():
    errors = []
    reels = json.loads((Path(__file__).parent / "specs/director.json").read_text(encoding="utf-8"))["reels"]
    shots = {p: (eye, target, fov) for reel in reels for p, eye, target, fov in reel["keys"]}
    stops = [0, .115, .25, .305, .48, .55, .615, .775, .82, .89, 1]
    render = run_inspect("m4b", positions=stops, measurement=WORLD_PROBE)
    assert_base_health(render, errors)
    views = render.get("views", {})
    if len(views) != len(stops):
        errors.append("Missing camera frames")
    for frame, p in zip(views.values(), stops):
        check_location(frame, p, errors)
        chapter = next(name for start, name in reversed(CHAPTERS) if p >= start)
        state = frame.get("app_state") or {}
        if state.get("chapter") != chapter or state.get("view") != chapter:
            errors.append(f"At {p} both chapter and view should be {chapter}, got {state}")
        if abs(state.get("progress", -1)-p) > .002:
            errors.append(f"At {p} the displayed progress should match the URL")
        if p in (.25, .55, .82):
            assert_composition(frame, chapter, errors)
        camera = frame.get("camera") or {}
        eye, aim, fov = shots[p]
        if math.dist(camera.get("position") or [0]*3,eye) > 8 or abs(camera.get("fov",0)-fov) > 8:
            errors.append(f"At {p} the shot drifted from camera {eye} and vertical FOV {fov}. Got {camera}")
        if math.dist(camera.get("target") or [0]*3,aim)>9:
            errors.append(f"At {p} look toward {aim}, got {camera.get('target')}")
        expected_mode = "night" if p > .86 else "dusk"
        if state.get("mode") != expected_mode:
            errors.append(f"At {p} expected {expected_mode}, got {state.get('mode')}")
    return finish_verify("m4b-framing", render, errors)


if __name__ == "__main__":
    raise SystemExit(main())
