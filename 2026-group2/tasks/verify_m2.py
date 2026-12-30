"""Automated read-only acceptance check for Module 2 (Forbidden City Imperial Axis)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_common import PRODUCT_DIR, assert_base_health, assert_composition, assert_landmark, finish_verify, run_inspect


def main() -> int:
    errors: list[str] = []
    if not (PRODUCT_DIR / "js/landmarks/forbidden_city.js").is_file():
        errors.append("Missing product/js/landmarks/forbidden_city.js")

    res = run_inspect("m2", positions=[.115], views=["forbidden_city", "overview"])
    assert_base_health(res, errors)
    arrival = next((v for v in res.get("views", {}).values() if v["query"] == "?p=0.115"), {})
    for name, width_range in (("golden_bridges", (30, 37)), ("taihe_gate", (24, 36))):
        obj = arrival.get("projected", {}).get(name, {})
        if not obj.get("rect"):
            errors.append(f"Name the arrival subject {name} and keep it visible at p=.115")
            continue
        x1, y1, x2, y2 = obj["rect"]
        if x1 < .03 or y1 < .11 or x2 > .97 or y2 > .93 or obj["inFrame"] < .98:
            errors.append(f"Arrival at .115 crops {name} at {obj['rect']}. Check the revised .115 camera.")
        if not width_range[0] <= obj["size"][0] <= width_range[1]:
            errors.append(f"Check the width of {name} in the arrival view, got {obj['size']}")
    assert_composition(res.get("views", {}).get("view_forbidden_city", {}), "forbidden_city", errors)
    assert_landmark(
        res,
        "forbidden_city",
        min_meshes=40,
        min_tris=5000,
        min_size=(70.0, 20.0, 65.0),
        max_ground_gap=2.0,
        check_view_tag="view_forbidden_city",
        errors=errors,
    )
    return finish_verify("m2-forbiddencity", res, errors)


if __name__ == "__main__":
    raise SystemExit(main())
