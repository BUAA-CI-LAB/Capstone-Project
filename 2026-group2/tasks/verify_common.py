"""Shared headless 3D verification helpers for Beijing landmark modules."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.browser_tool import inspect_web_page

PRODUCT_DIR = ROOT / "product"


def run_inspect(
    shot_subdir: str,
    *,
    positions: list[float] | None = None,
    views: list[str] | None = None,
    mode: str | None = None,
    portrait: bool = False,
    measurement: str | None = None,
) -> dict[str, Any]:
    shots_dir = ROOT / "traces" / "verify_shots" / shot_subdir
    res = inspect_web_page(
        PRODUCT_DIR,
        shots_dir,
        entry="index.html",
        positions=positions,
        views=views,
        mode=mode,
        portrait=portrait,
        measurement=measurement,
    )
    return res


def assert_base_health(res: dict[str, Any], errors: list[str]) -> None:
    if not res.get("ok"):
        errors.append(
            f"Browser health failed: console={res.get('console_errors')}, "
            f"page={res.get('page_errors')}, http={res.get('http_errors')}, error={res.get('error')}"
        )
    if not res.get("has_canvas"):
        errors.append("No <canvas> element found.")
    for tag, vr in (res.get("views") or {}).items():
        if not vr.get("scene_ready"):
            errors.append(f"View '{tag}': window.__sceneReady was not true.")
        gpu = vr.get("webgl")
        if gpu and (gpu.get("lost") or gpu.get("error") or not gpu.get("available")):
            errors.append(f"View '{tag}': WebGL error {gpu}")
        for name, shape in vr.get("projected", {}).items():
            if shape.get("invalid"):
                errors.append(f"{tag}/{name}: non-finite transformed vertices")
        vis = vr.get("visual") or {}
        if vis:
            if vis.get("mean_luma", 99) < 8.0 or vis.get("std_luma", 99) < 4.5:
                errors.append(
                    f"View '{tag}' looks too dark or flat "
                    f"(mean_luma={vis.get('mean_luma')}, std_luma={vis.get('std_luma')})."
                )


def assert_composition(view: dict[str, Any], chapter: str, errors: list[str]) -> None:
    """Check the subject in the shot, independently of the district bounding box."""
    # Minimal projected height and accepted world-space heights. The scale is
    # deliberately compressed between districts, while keeping local silhouettes.
    rules = {
        "forbidden_city": {"taihe_hall": (.32, 19, 29)},
        "cbd": {"china_zun": (.48, 91, 100), "cctv_hq": (.18, 38, 56),
                "cwt_a": (.22, 54, 70), "cwt_b": (.18, 47, 63)},
        "olympic": {"birds_nest": (.12, 8, 17), "water_cube": (.06, 4, 11.5),
                    "olympic_tower": (.21, 38, 54)},
    }
    progress = (view.get("app_state") or {}).get("progress")
    for name, (min_fraction, lo, hi) in rules[chapter].items():
        item = view.get("projected", {}).get(name, {})
        rect = item.get("rect")
        if not rect:
            errors.append(f"{chapter}: missing or behind camera, name the building root {name}")
            continue
        height = item["size"][1]
        if not lo <= height <= hi:
            errors.append(f"{name}: world height {height} outside {lo}..{hi}")
        left, top, right, bottom = rect
        if not (.01 <= left < right <= .99 and .06 <= top <= .94 and bottom-top >= min_fraction):
            errors.append(f"{name} at p={progress}, size {item['size']}: screen rect {rect}, keep front and crown within shot, "
                          f"min height {min_fraction}, min top .06, min margin .01")
        if bottom > 1.03 or item["inFrame"] < .97:
            errors.append(f"{name} at p={progress}: bounds {rect}, vertex fraction in frame {item['inFrame']}")


def assert_landmark(
    res: dict[str, Any],
    name: str,
    *,
    min_meshes: int,
    min_tris: int,
    min_size: tuple[float, float, float],
    max_ground_gap: float = 2.0,
    check_view_tag: str | None = None,
    errors: list[str],
) -> None:
    lm = (res.get("landmarks") or {}).get(name)
    if not lm:
        errors.append(f"Missing window.__landmarks['{name}'].")
        return
    if lm.get("empty_bbox"):
        errors.append(f"Landmark '{name}' has an empty bounding box.")
        return
    if lm.get("mesh_count", 0) < min_meshes:
        errors.append(f"Landmark '{name}' mesh_count={lm.get('mesh_count')} < {min_meshes} (too crude/simple).")
    if lm.get("triangle_count", 0) < min_tris:
        errors.append(f"Landmark '{name}' triangle_count={lm.get('triangle_count')} < {min_tris} (lacks detail).")
    size = lm.get("size") or [0, 0, 0]
    for axis, got, req in zip(("width(X)", "height(Y)", "depth(Z)"), size, min_size):
        if got < req:
            errors.append(f"Landmark '{name}' {axis}={got} < required {req}.")
    gap = lm.get("ground_gap")
    if gap is None or abs(float(gap)) > max_ground_gap:
        errors.append(f"Landmark '{name}' ground_gap={gap} exceeds ±{max_ground_gap} (floating or sunken).")
    if check_view_tag:
        vr = (res.get("views") or {}).get(check_view_tag) or {}
        frustum = (vr.get("landmarks_in_frustum") or {}).get(name, 0.0)
        if frustum < 0.2:
            errors.append(f"Landmark '{name}' is poorly framed in '{check_view_tag}' (in_frustum_ratio={frustum}).")


def finish_verify(module: str, res: dict[str, Any], errors: list[str]) -> int:
    summary = {
        "module": module,
        "passed": len(errors) == 0,
        "total_meshes": res.get("total_meshes"),
        "total_triangles": res.get("total_triangles"),
        "mean_inter_view_diff": res.get("mean_inter_view_diff"),
        "fps": res.get("fps"),
        "performance": {tag: v.get("performance") for tag, v in res.get("views", {}).items()},
        "landmarks": res.get("landmarks"),
        "screenshots": res.get("screenshots"),
        "errors": errors,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if not errors else 1
