"""Probe the street at two real animation frames, including separate moving car bodies."""

from verify_common import assert_base_health, assert_composition, finish_verify, run_inspect
from verify_m2d import WORLD_PROBE, check_location

STREET_PROBE = """async () => {
    const data = (""" + WORLD_PROBE + """)();
    const T=window.__THREE;
    const district=window.__landmarks.cbd;
    if(!district?.visible) return data;
    const m=new T.Matrix4(), box=new T.Box3(), scale=new T.Vector3();
    const groups=[];
    let patches=0;
    district.traverseVisible(o=>{
        if(!o.isMesh)return;
        const material=Array.isArray(o.material)?o.material[0]:o.material;
        if(material?.transparent && (material.map||material.alphaMap))patches+=o.isInstancedMesh?o.count:1;
        if(!o.isInstancedMesh || !o.count)return;
        const g=o.geometry;
        if(!g.boundingBox)g.computeBoundingBox();
        const initial=[];
        for(let i=0;i<o.count;i++) {
            o.getMatrixAt(i,m);
            m.premultiply(o.matrixWorld);
            box.copy(g.boundingBox).applyMatrix4(m);
            if(box.max.y>8 || box.min.y<-.3)continue;
            const dimensions=g.boundingBox.getSize(new T.Vector3()).multiply(
                scale.setFromMatrixScale(m)).toArray().sort((a,b)=>a-b);
            initial.push([i,box.getCenter(new T.Vector3()),dimensions]);
        }
        if(initial.length)groups.push([o,initial]);
    });
    for(let i=0;i<3;i++)await new Promise(requestAnimationFrame);
    let moving=0, bodies=0, east=0, west=0;
    for(const [o,entries] of groups)for(const [i,from,s] of entries){
        o.getMatrixAt(i,m);
        m.premultiply(o.matrixWorld);
        const to=box.copy(o.geometry.boundingBox).applyMatrix4(m).getCenter(new T.Vector3());
        const delta=to.sub(from);
        if(delta.length()<.001 || delta.length()>6)continue;
        moving++;
        const [height,width,length]=s;
        if(length>.68 && length<1.85 && width>.24 && width<.85 && height>.07 && height<.55){
            bodies++;
            if(delta.x>.001)east++;
            if(delta.x<-.001)west++;
        }
    }
    return {...data,patches,moving,bodies,east,west};
}"""


def main():
    problems = []
    positions = [.48, .55, .615, .94, 1]
    render = run_inspect("m5d", positions=positions, measurement=STREET_PROBE)
    assert_base_health(render, problems)
    frames = list(render.get("views", {}).values())
    if len(frames) != len(positions):
        problems.append("Missing views along the Guomao route")
    for p, frame in zip(positions, frames):
        check_location(frame, p, problems)
        if p == .55:
            assert_composition(frame, "cbd", problems)
        if p != 1:
            continue
        if (frame.get("app_state") or {}).get("mode") != "night":
            problems.append("No automatic night at the end of the tour")
        road = frame.get("measurement") or {}
        if road.get("bodies", 0)<14 or min(road.get("east",0),road.get("west",0))<1:
            problems.append(f"Expected at least 14 actual moving vehicle bodies with traffic flowing "
                            f"in both directions, observed {road}")
        if road.get("patches",0) < 4:
            problems.append("Missing the textured contact or light pools under the buildings")
    return finish_verify("m5d-twilight", render, problems)


if __name__ == "__main__":
    raise SystemExit(main())
