"""Regression check for broad-phase culling during the initial city build."""

from verify_common import assert_base_health, assert_composition, finish_verify, run_inspect
from verify_m1d import EXTENTS, PLOTS, check_lots
from verify_m2d import WORLD_PROBE, check_location

BUILD_PROBE = """() => {
    const data=(""" + EXTENTS + """)();
    if(!data)return null;
    const city=__scene.getObjectByName('urban_base');
    const walls=city.children.find(m=>m.isInstancedMesh&&m.geometry.attributes.aUvScale);
    // Positions, orientation and height of every building in order, including
    // buildings outside the central plot. Round to avoid libm differences.
    const matrix=walls.instanceMatrix.array;
    let hash=2166136261;
    for(const value of matrix)hash=Math.imul(hash^Math.round(value*1000),16777619);
    const district=(""" + WORLD_PROBE + """)();
    return {...district,...data,fingerprint:(hash>>>0).toString(16),timeMs:Math.round(performance.now())};
}"""


def main():
    errors = []
    stops = [.25, .55, 1]
    render = run_inspect("m5a", positions=stops, measurement=BUILD_PROBE)
    assert_base_health(render, errors)
    frames = list(render.get("views", {}).values())
    if len(frames) != 3:
        errors.append("Missing shots on the palace and city route")
    else:
        assert_composition(frames[0], "forbidden_city", errors)
        assert_composition(frames[1], "cbd", errors)
        dusk, night = [frame.get("measurement") or {} for frame in frames[1:]]
        # M2d split the panorama into separate local coordinate systems.
        # Validate isolation and the actual reserved plots in the urban one.
        for p, frame in zip(stops, frames):
            check_location(frame,p,errors)
        streets = {key:PLOTS[key] for key in ("cbd","avenue","boulevard")}
        errors.extend(check_lots(dusk, plots=streets))
        for data in (dusk, night):
            print("City", data.get("count"), data.get("fingerprint"), data.get("timeMs"))
            # Reference layout captured in the unoptimized SDK city at ec5ad9d.
            if (data.get("count"),data.get("fingerprint")) != (5495,"e91b7123"):
                errors.append("The final arrangement changed. Check negative coordinates, neighbor cells, "
                              "placement order and random sampling.")
        if not 0 < dusk.get("illumination",0) < night.get("illumination",0):
            errors.append("Check dusk and night initialization of the urban base")
    return finish_verify("m5a-startup",render,errors)


if __name__ == "__main__":
    raise SystemExit(main())
