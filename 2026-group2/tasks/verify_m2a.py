"""Isolate the Taihe Hall portrait before completing the palace precinct."""

from verify_common import assert_base_health, assert_composition, assert_landmark, finish_verify, run_inspect


def main():
    errors = []
    res = run_inspect("m2a", positions=[.25, .305])
    assert_base_health(res, errors)
    assert_landmark(res, "forbidden_city", min_meshes=40, min_tris=5000,
                    min_size=(53, 19, 33), max_ground_gap=.6, errors=errors)
    portrait = res.get("views", {}).get("p025", {})
    assert_composition(portrait, "forbidden_city", errors)
    hall = portrait.get("projected", {}).get("taihe_hall")
    if hall:
        w, h, d = hall["size"]
        if not (53 <= w <= 60 and 33 <= d <= 52 and 2.0 <= w/h <= 3.0):
            errors.append(f"Check Taihe plinth footprint and height, got {w} × {h} × {d}")
        x, _, z = hall["center"]
        if abs(x) > .4 or abs(z - 60) > 6:
            errors.append(f"Check Taihe alignment, got {x=}, {z=}")
    return finish_verify("m2a-taihe", res, errors)


if __name__ == "__main__":
    raise SystemExit(main())
