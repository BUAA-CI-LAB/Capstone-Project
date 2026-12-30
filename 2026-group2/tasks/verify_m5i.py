"""Look for the changing mesh wings in actual rendered WebGL views."""

from verify_common import assert_base_health, assert_composition, finish_verify, run_inspect
from verify_m2d import WORLD_PROBE, check_location


WINGS = """() => {
    const data = (""" + WORLD_PROBE + """)();
    const flock = window.__scene.getObjectByName('palace_swifts');
    const camera = window.__camera, T = window.__THREE;
    const visible = [], wings = [];
    let actual = 0;
    __scene.traverseVisible(o => {
        if (!o.isMesh || !flock) return;
        let root = o;
        while (root && root !== flock) root = root.parent;
        if (!root) return;
        actual++;
        const v = new T.Vector3(), bounds = new T.Box3();
        const geo = o.geometry, shape = geo.morphAttributes.position;
        if (!shape?.length || !o.morphTargetInfluences?.length) return;
        const initial = geo.attributes.position;
        let maxShift = 0;
        for (let i=0; i<initial.count; i++) {
            v.fromBufferAttribute(shape[0], i);
            if (!geo.morphTargetsRelative) v.sub(new T.Vector3().fromBufferAttribute(initial,i));
            maxShift = Math.max(maxShift, v.length());
            o.getVertexPosition(i,v);
            bounds.expandByPoint(v.applyMatrix4(o.matrixWorld).project(camera));
        }
        const pos = bounds.getCenter(v);
        const x=(pos.x+1)*.5, y=(1-pos.y)*.5;
        const size = Math.max(innerWidth*(bounds.max.x-bounds.min.x),
                              innerHeight*(bounds.max.y-bounds.min.y))/2;
        if (maxShift>.09) wings.push(o.morphTargetInfluences[0]);
        if (pos.z>=-1 && pos.z<=1 && x>.005 && x<.995 && y>.07 && y<.55 && size>4 && size<36)
            visible.push([x,y,size]);
    });
    return {...data,actual,wings,visibleBirds:visible};
}"""


def main():
    errors = []
    stops = [0, .056, .217, .25, .35, .55, .82]
    report = run_inspect("m5i", positions=stops, measurement=WINGS)
    assert_base_health(report, errors)
    frames = list(report.get("views", {}).values())
    if len(frames) != len(stops):
        errors.append("Missing flight or district views")
    poses = []
    for p, frame in zip(stops, frames):
        check_location(frame, p, errors)
        if p == .25:
            assert_composition(frame, "forbidden_city", errors)
        data = frame.get("measurement") or {}
        wings = data.get("wings") or []
        visible = data.get("visibleBirds") or []
        if p >= .31:
            if data.get("actual"):
                errors.append(f"Flight should be over by {p}")
            continue
        if len(wings) < 6 or not all(-.001 <= m <= 1.001 for m in wings):
            errors.append(f"Expected position morphs for the flock at {p}, got {wings}")
        poses.append(wings)
        if p in (0, .25):
            side = [b for b in visible if (b[0] < .39 if p == 0 else b[0] > .60)]
            if len(side) < 5:
                errors.append(f"Check the sky and projected wing size at {p}, got {visible}")
    if len(poses) != 4 or sum(max(v) - min(v) > .12 for v in zip(*poses)) < 4:
        errors.append("Check that scrolling changes the actual wing geometry")
    return finish_verify("m5i-swifts", report, errors)


if __name__ == "__main__":
    raise SystemExit(main())
