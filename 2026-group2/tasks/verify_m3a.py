"""Isolate the continuous loop and close approach before adding other towers."""

from verify_common import assert_base_health, assert_landmark, finish_verify, run_inspect


def main():
    errors = []
    res = run_inspect("m3a", positions=[.48, .55])
    assert_base_health(res, errors)
    assert_landmark(res, "cbd", min_meshes=5, min_tris=100, min_size=(22, 38, 19),
                    max_ground_gap=1, errors=errors)
    for tag in ("p048", "p055"):
        building = res.get("views", {}).get(tag, {}).get("projected", {}).get("cctv_hq")
        if not building or not building["rect"]:
            errors.append(f"{tag}: missing cctv_hq root or out of sight")
            continue
        x, _, z = building["center"]
        width, height, depth = building["size"]
        if abs(x-55)>5 or abs(z+31)>5 or width>43 or depth>39 or not 43<=height<=51:
            errors.append(f"Check CCTV loop and projection dimensions {building}")
        left, top, right, bottom = building["rect"]
        if top < .025 or left < 0 or right>1 or bottom>1.01 or bottom-top<(.5 if tag=="p048" else .2):
            errors.append(f"{tag}: loop poorly framed at {building['rect']}")
    return finish_verify("m3a-cctv", res, errors)


if __name__ == "__main__":
    raise SystemExit(main())
