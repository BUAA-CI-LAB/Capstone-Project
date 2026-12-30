"""Automated read-only acceptance check for Module 3 (Beijing CBD Skyline)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_common import PRODUCT_DIR, assert_base_health, assert_composition, assert_landmark, finish_verify, run_inspect


def main() -> int:
    errors: list[str] = []
    if not (PRODUCT_DIR / "js/landmarks/cbd.js").is_file():
        errors.append("Missing product/js/landmarks/cbd.js")

    res = run_inspect("m3", views=["cbd", "overview"])
    assert_base_health(res, errors)
    assert_composition(res.get("views", {}).get("view_cbd", {}), "cbd", errors)
    assert_landmark(
        res,
        "cbd",
        min_meshes=35,
        min_tris=5000,
        min_size=(60.0, 78.0, 50.0),
        max_ground_gap=2.0,
        check_view_tag="view_cbd",
        errors=errors,
    )
    assert_landmark(
        res,
        "forbidden_city",
        min_meshes=40,
        min_tris=5000,
        min_size=(70.0, 20.0, 65.0),
        max_ground_gap=2.0,
        errors=errors,
    )
    return finish_verify("m3-cbd", res, errors)


if __name__ == "__main__":
    raise SystemExit(main())
