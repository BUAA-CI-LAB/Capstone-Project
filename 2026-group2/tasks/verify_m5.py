"""Automated read-only acceptance check for Module 5 (Full Scroll Showcase & Interactive UI)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_common import assert_base_health, assert_composition, assert_landmark, finish_verify, run_inspect
from verify_interactions import verify_interactions
from verify_m2d import WORLD_PROBE, check_location


def main() -> int:
    errors: list[str] = []
    res = run_inspect("m5_scroll", positions=[0.0, 0.25, 0.55, 0.82, 1.0], measurement=WORLD_PROBE)
    assert_base_health(res, errors)

    # All 3 Beijing landmark clusters intact
    assert_landmark(res, "forbidden_city", min_meshes=40, min_tris=5000, min_size=(70.0, 20.0, 65.0), max_ground_gap=2.0, errors=errors)
    assert_landmark(res, "cbd", min_meshes=35, min_tris=5000, min_size=(60.0, 78.0, 50.0), max_ground_gap=2.0, errors=errors)
    assert_landmark(res, "olympic", min_meshes=40, min_tris=6000, min_size=(60.0, 38.0, 55.0), max_ground_gap=2.0, errors=errors)

    # Distinct visual frames across scroll stops
    diff = res.get("mean_inter_view_diff")
    if diff is None or diff < 5.0:
        errors.append(f"Scroll journey mean_inter_view_diff={diff} < 5.0 (scroll camera transitions too weak).")

    # Distinct chapters synced to scroll progress
    expected = {"p000": "overview", "p025": "forbidden_city", "p055": "cbd",
                "p082": "olympic", "p100": "night"}
    for tag, chapter in expected.items():
        vr = res.get("views", {}).get(tag, {})
        state = vr.get("app_state") or {}
        check_location(vr, int(tag[1:])/100, errors)
        if state.get("chapter") != chapter:
            errors.append(f"{tag}: expected {chapter}, got {state.get('chapter')}")
        if chapter in ("forbidden_city", "cbd", "olympic"):
            assert_composition(vr, chapter, errors)
        if not (vr.get("performance") or {}).get("renderedFrames"):
            errors.append(f"{tag}: no frame submitted by window.__renderer")

    # Verify daylight & night atmosphere modes cleanly
    res_day = run_inspect("m5_day", views=["forbidden_city", "cbd", "olympic"], mode="day")
    assert_base_health(res_day, errors)
    res_night = run_inspect("m5_night", views=["overview", "cbd", "olympic"], mode="night")
    assert_base_health(res_night, errors)

    # Ensure daylight is visibly brighter than night in overview/cbd
    day_cbd = ((res_day.get("views") or {}).get("view_cbd") or {}).get("visual") or {}
    night_cbd = ((res_night.get("views") or {}).get("view_cbd") or {}).get("visual") or {}
    if day_cbd and night_cbd and day_cbd.get("mean_luma", 0) <= night_cbd.get("mean_luma", 0) + 5.0:
        errors.append(
            f"Day/night mode visual contrast too small on CBD "
            f"(day_luma={day_cbd.get('mean_luma')}, night_luma={night_cbd.get('mean_luma')})."
        )

    res["day_screenshots"] = res_day.get("screenshots")
    res["night_screenshots"] = res_night.get("screenshots")
    if not errors:
        ui = verify_interactions()
        errors.extend(ui["errors"])
        res["screenshots"].extend(ui["screenshots"])
    return finish_verify("m5-scroll-ui", res, errors)


if __name__ == "__main__":
    raise SystemExit(main())
