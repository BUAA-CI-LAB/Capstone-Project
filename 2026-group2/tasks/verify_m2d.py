"""Ensure that the old city and the two modern locations inhabit separate settings."""

from verify_common import assert_base_health, assert_composition, finish_verify, run_inspect


WORLD_PROBE = """() => {
  const names=['urban_base','palace_setting','park_setting'];
  const visible=[], sizes={};
  for (const key of names) {
    const group=window.__scene.getObjectByName(key);
    if (!group) continue;
    if (group.visible) visible.push(key);
    let meshes=0;
    group.traverse(node=>{ if(node.isMesh) meshes+=node.isInstancedMesh?node.count:1; });
    sizes[key]=meshes;
  }
  const landmarks=Object.entries(window.__landmarks).filter(([k,v])=>v.visible).map(([k,v])=>k);
  return {visible, sizes, landmarks};
}"""


def check_location(frame, progress, errors, complete=True):
    if progress < .40:
        location, setting = "forbidden_city", "palace_setting"
    elif progress < .69 or progress >= .925:
        location, setting = "cbd", "urban_base"
    else:
        location, setting = "olympic", "park_setting"
    data = frame.get("measurement") or {}
    if data.get("visible") != [setting]:
        errors.append(f"{progress} expected only {setting}, got {data.get('visible')}")
    if complete or location == "forbidden_city":
        if data.get("landmarks") != [location]:
            errors.append(f"{progress} expected only {location}, got {data.get('landmarks')}")
    elif data.get("landmarks") not in ([], [location]):
        errors.append(f"{progress} unexpected mixed districts {data.get('landmarks')}")


def main():
    errors = []
    stops = [0, .115, .25, .55, .82, 1]
    tour = run_inspect("m2d", positions=stops, measurement=WORLD_PROBE)
    assert_base_health(tour, errors)
    views = tour.get("views", {})
    for frame, p in zip(views.values(), stops):
        check_location(frame, p, errors, complete=False)
    if len(views) != len(stops):
        errors.append("Some district views were missing")
    assert_composition(views.get("p025", {}), "forbidden_city", errors)
    counts = (views.get("p000", {}).get("measurement") or {}).get("sizes", {})
    for group, minimum in (("palace_setting", 100), ("park_setting", 100), ("urban_base", 1400)):
        if counts.get(group, 0) < minimum:
            errors.append(f"Missing landscape in {group}. Found {counts.get(group, 0)} meshes with instances.")
    return finish_verify("m2d-districts", tour, errors)


if __name__ == "__main__":
    raise SystemExit(main())
