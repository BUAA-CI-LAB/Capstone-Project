"""Review window scale at distance, and solar alignment on first load."""

from itertools import groupby
from statistics import mean

from PIL import Image, ImageChops, ImageStat

from verify_common import assert_base_health, assert_composition, finish_verify, run_inspect
from verify_m1b import inspect_exposure


def check_light(automatic, dusk, night):
    errors = inspect_exposure(dusk, night)
    with Image.open(dusk) as ref, Image.open(automatic) as first:
        w, h = ref.size
        sky = (int(w*.05), int(h*.075), int(w*.4), int(h*.28))
        diff = ImageChops.difference(first.convert("RGB").crop(sky), ref.convert("RGB").crop(sky))
        error = mean(ImageStat.Stat(diff).mean)
        if error > 3:
            errors.append(f"The default sky differs by {error:.1f} from explicit dusk. "
                          "Check uSunDir during initialization.")
    with Image.open(night) as shot:
        w, h = shot.size
        rgb = shot.convert("RGB")
        pixels = rgb.load()
        # Check the vertical extent of contiguous warm pixels on distant
        # buildings only, away from the foreground monuments and car lights.
        runs = []
        for x in range(w):
            strip = (pixels[x, y] for y in range(round(.385*h), round(.50*h)))
            active = (r > 94 and r > b+20 and g > 48 for r, g, b in strip)
            runs.extend(sum(1 for _ in run) for lit, run in groupby(active) if lit)
        if len(runs) < 350:
            errors.append("Too few lit windows visible behind Taihe Hall at night")
        elif sorted(runs)[int(len(runs)*.9)] > 4:
            errors.append("Distant warm windows still occupy too many rows of pixels. "
                          "Check the floor height and the scaling of vEmissiveMapUv.")
    return errors


def main():
    errors = []
    tour = run_inspect("m1c", positions=[0, .25, 1])
    dusk = run_inspect("m1c", positions=[0], mode="dusk")
    for result in (tour, dusk):
        assert_base_health(result, errors)
        if result.get("total_meshes", 0) < 1400:
            errors.append("The urban backdrop should be retained")
    if not errors:
        views = tour["views"]
        assert_composition(views["p025"], "forbidden_city", errors)
        errors.extend(check_light(views["p000"]["screenshot"], dusk["views"]["p000"]["screenshot"],
                                  views["p100"]["screenshot"]))
        tour["screenshots"].extend(dusk["screenshots"])
    return finish_verify("m1c-streets", tour, errors)


if __name__ == "__main__":
    raise SystemExit(main())
