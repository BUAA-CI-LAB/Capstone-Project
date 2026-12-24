"""Check textured canopy volume and use of curved SDK roof profiles beyond Taihe Hall."""

from verify_common import assert_base_health, assert_composition, finish_verify, run_inspect
from verify_m2d import check_location
from verify_m2e import BANDS_PROBE

LANDSCAPE_PROBE = """() => {
    const result = (""" + BANDS_PROBE + """)();
    result.roofs = {};
    result.leaves = {};
    for(const name of ['palace_setting','park_setting','urban_base','walls']){
        const root = window.__scene.getObjectByName(name);
        let roofs=0, leaves=0;
        if(root) root.traverse(o=>{
            if(!o.isMesh || !o.visible) return;
            const n=o.isInstancedMesh?o.count:1;
            const g=o.geometry;
            if(g.attributes?.position?.count===363 && g.parameters?.widthSegments===32
                && g.parameters?.heightSegments===10)roofs+=n;
            const materials=Array.isArray(o.material)?o.material:[o.material];
            if(materials.some(m=>m?.alphaTest>0 && (m.alphaMap || m.map)))leaves+=n;
        });
        result.roofs[name]=roofs;
        result.leaves[name]=leaves;
    }
    return result;
}"""


def main():
    errors = []
    positions = [.115, .25, .48, .82]
    report = run_inspect("m5c", positions=positions, measurement=LANDSCAPE_PROBE)
    assert_base_health(report, errors)
    frames = list(report.get("views", {}).values())
    if len(frames) != len(positions):
        errors.append("Missing desktop images of palace, Guomao or Olympic Green")
    for frame, p in zip(frames, positions):
        check_location(frame, p, errors)
    if len(frames) >= 2:
        assert_composition(frames[1], "forbidden_city", errors)
        result = frames[1].get("measurement") or {}
        if min(result.get("coverage") or [0]) < 54:
            errors.append(f"Keep the tree belts continuous, coverage in percent {result.get('coverage')}")
        for name, faces in (("walls", 32), ("palace_setting", 4)):
            actual = result.get("roofs", {}).get(name, 0)
            if actual < faces:
                errors.append(f"{name} should have {faces} sloping SDK tiled surfaces, got {actual}")
        for name, minimum in (("walls", 25), ("palace_setting", 350), ("park_setting", 350),
                              ("urban_base", 60)):
            actual = result.get("leaves", {}).get(name, 0)
            if actual < minimum:
                errors.append(f"{name} expected {minimum} or more alpha-tested tree instances, got {actual}")
    return finish_verify("m5c-landscape", report, errors)


if __name__ == "__main__":
    raise SystemExit(main())
