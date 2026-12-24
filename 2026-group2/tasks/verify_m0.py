"""Audit the local SDK in the read-only WebGL gallery, independently of the site."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_common import PRODUCT_DIR, ROOT, assert_base_health, finish_verify, inspect_web_page

# Bounds include trim, finials and parapets. The leaning tower shifts +6x and -3z.
BOUNDS = {
    "roof": ((33, 5.5, 19), (39, 11, 25)),
    "tower": ((18, 47, 13), (25, 50, 18)),
    "bridge": ((4.6, 2, 14), (7.5, 5.5, 17)),
    "lattice": ((30, 14, 36), (44, 20, 53)),
    "prism": ((18.5, 34.5, 11.5), (20, 36, 13)),
}


def validate(res, part=None):
    errors = []
    assert_base_health(res, errors)
    for view in ("gallery", "detail"):
        item = res.get("views", {}).get("view_" + view, {})
        state = item.get("app_state") or {}
        if state.get("view") != view or not isinstance(state.get("errors"), list):
            errors.append(f"{view}: missing gallery audit")
            continue
        errors.extend(state["errors"])
        if part in (None, "roof") and not state.get("roof"):
            errors.append(f"{view}: missing roof raycast report")
        if not item.get("visual"):
            errors.append(f"{view}: install Pillow for visual checks")
    if (res.get("mean_inter_view_diff") or 0) < 2:
        errors.append("Missing or identical gallery and detail screenshots.")
    for name in ([part] if part else [*BOUNDS, "glass", "membrane"]):
        obj = (res.get("landmarks") or {}).get(name) or {}
        if not obj.get("mesh_count") or not obj.get("triangle_count"):
            errors.append(f"{name}: missing gallery specimen")
            continue
        if name in BOUNDS:
            lo, hi = BOUNDS[name]
            size = obj.get("size") or []
            if len(size) != 3 or any(v is None or not a <= v <= b for v, a, b in zip(size, lo, hi)):
                errors.append(f"{name}: dimensions {size} outside {lo} .. {hi}")
            gap = obj.get("ground_gap")
            if gap is None or not abs(gap) <= .8:
                errors.append(f"{name}: base must rest near y=0, found {gap}")
    return list(dict.fromkeys(errors))


def main(part=None):
    res = inspect_web_page(PRODUCT_DIR, ROOT / "traces" / "verify_shots" / (part or "m0"),
                           mode=part, entry="sdk_gallery.html", views=["gallery", "detail"])
    return finish_verify(part or "m0-sdk", res, validate(res, part))


if __name__ == "__main__":
    raise SystemExit(main())
