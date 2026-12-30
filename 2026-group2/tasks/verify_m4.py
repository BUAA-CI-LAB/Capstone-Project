"""Automated read-only acceptance check for Module 4 (Beijing Olympic Park)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_common import PRODUCT_DIR, assert_base_health, assert_composition, assert_landmark, finish_verify, run_inspect


def main() -> int:
    errors: list[str] = []
    if not (PRODUCT_DIR / "js/landmarks/olympic.js").is_file():
        errors.append("Missing product/js/landmarks/olympic.js")

    res = run_inspect("m4", views=["olympic", "overview"])
    assert_base_health(res, errors)
    assert_composition(res.get("views", {}).get("view_olympic", {}), "olympic", errors)
    assert_landmark(
        res,
        "olympic",
        min_meshes=40,
        min_tris=6000,
        min_size=(60.0, 38.0, 55.0),
        max_ground_gap=2.0,
        check_view_tag="view_olympic",
        errors=errors,
    )
    for prev_lm, m_sz in (("forbidden_city", (70.0, 20.0, 65.0)), ("cbd", (60.0, 78.0, 50.0))):
        assert_landmark(res, prev_lm, min_meshes=35, min_tris=5000, min_size=m_sz, max_ground_gap=2.0, errors=errors)
    return finish_verify("m4-olympic", res, errors)


if __name__ == "__main__":
    raise SystemExit(main())
