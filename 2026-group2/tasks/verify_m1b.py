"""Check city light and depth at the same overview, in three actual renders."""

from PIL import Image, ImageStat

from verify_common import assert_base_health, finish_verify, run_inspect


def inspect_exposure(dusk, night):
    problems = []
    with Image.open(dusk) as shot:
        w, h = shot.size
        sky = shot.convert("RGB").crop((int(w*.42), int(h*.035), int(w*.86), int(h*.12)))
        r, g, b = ImageStat.Stat(sky).mean
        if b+4 < r or b < 48:
            problems.append(f"Opening upper sky averages {r:.0f}, {g:.0f}, {b:.0f}. It should be cool twilight. "
                            "Compress the gradient into the visible 0 to .25 range of the normalized direction Y.")
    with Image.open(night) as shot:
        w, h = shot.size
        horizon = shot.convert("RGB").crop((0, int(h*.4), w, int(h*.82)))
        pixels = getattr(horizon, "get_flattened_data", horizon.getdata)
        lit = sum(r > 104 and r > b+20 and g > 50 for r,g,b in pixels())
        brightness = ImageStat.Stat(horizon.convert("L")).mean[0]
        if lit < 380:
            problems.append(f"Night skyline has only {lit} warm light pixels. Check facade emissiveIntensity, "
                            "emissiveMap scale and that the lights turn on when entering night directly.")
        if not 22 <= brightness <= 125:
            problems.append(f"Night city average luminance {brightness:.1f} outside 22 to 125. "
                            "Keep street and building edges readable in the cool ambient light.")
    return problems


def main():
    errors, shots = [], {}
    for mode in ("dusk", "night", "day"):
        result = run_inspect("m1b", positions=[0], mode=mode)
        assert_base_health(result, errors)
        frame = result.get("views", {}).get("p000", {})
        if (frame.get("app_state") or {}).get("mode") != mode:
            errors.append(f"Expected {mode} mode on first frame")
        if (result.get("total_meshes") or 0) < 1400:
            errors.append("Retain the instanced city backdrop and its lighting")
        if frame.get("screenshot"):
            shots[mode] = frame["screenshot"]
    if len(shots) == 3:
        errors.extend(inspect_exposure(shots["dusk"], shots["night"]))
    else:
        errors.append("Missing dusk, night or day overview")
    result["screenshots"] = list(shots.values())
    return finish_verify("m1b-city-light", result, errors)


if __name__ == "__main__":
    raise SystemExit(main())
