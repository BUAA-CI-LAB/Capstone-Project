"""Probe the Olympic venues and real water surface from directly above."""

from verify_common import assert_base_health, assert_composition, finish_verify, run_inspect
from verify_m2d import WORLD_PROBE, check_location


PARK_PROBE = """() => {
    const data = (""" + WORLD_PROBE + """)();
    const T=window.__THREE, district=window.__landmarks.olympic;
    if(!district?.visible)return data;
    const park=district.getObjectByName('olympic_park');
    const cube=district.getObjectByName('water_cube');
    const nest=district.getObjectByName('birds_nest');
    if(!park||!cube||!nest) return data;
    const ray=new T.Raycaster(),down=new T.Vector3(0,-1,0);
    const v=new T.Vector3(),box=new T.Box3();
    const masks=new Set();
    let leaves=0, glow=0, reflection=false, pitch=[], samples=0;
    park.traverseVisible(o=>{
        const m=o.material;
        if(!o.isMesh||!m)return;
        if((m.alphaMap||m.map) && m.alphaTest>0) leaves+=o.isInstancedMesh?o.count:1;
        if(o.isInstancedMesh || !m.color || m.color.b<=m.color.r || m.roughness>.56)return;
        box.setFromObject(o);
        const size=box.getSize(v);
        if(size.z>58 && size.x>5 && box.max.y<1.2)masks.add(o);
    });
    // A single hit per row can hide a missing triangle in every quad.
    // Measure the widest continuous run across the channel and inspect
    // winding in world space, independent of the material's culling mode.
    let up=0, downFacing=0;
    const a=new T.Vector3(), b=new T.Vector3(), c=new T.Vector3();
    for(const mesh of masks){
        const geometry=mesh.geometry, index=geometry.index;
        const n=index?.count ?? geometry.attributes.position.count;
        for(let i=0;i<n;i+=3){
            for(const [j,p] of [[i,a],[i+1,b],[i+2,c]]){
                mesh.getVertexPosition(index ? index.getX(j) : j,p);
                p.applyMatrix4(mesh.matrixWorld);
            }
            const y=b.sub(a).cross(c.sub(a)).y;
            if(y>1e-6) up++;
            if(y<-1e-6) downFacing++;
        }
    }
    const surfaces=[...masks], widths=[];
    for(let z=-86;z<=-24;z+=2) {
        let run=0,best=0;
        for(let x=-40;x<=-15;x+=.5){
            ray.set(v.set(x,8,z),down);
            run=ray.intersectObjects(surfaces,false).length ? run+1 : 0;
            best=Math.max(best,run);
        }
        widths.push(best*.5);
        if(best>=14)samples++;
    }
    cube.traverseVisible(o=>{
        if(!o.isMesh)return;
        const m=o.material;
        if(!m?.map && !m?.emissiveMap && !m?.alphaMap && !m?.isShaderMaterial)return;
        box.setFromObject(o);
        if(box.min.y>=-.12 && box.max.y<=1.1 && box.getSize(v).x>=8 && box.max.z>-37)reflection=true;
    });
    nest.traverseVisible(o=>{
        if(!o.isMesh)return;
        const m=o.material;
        if(!m)return;
        if(m.emissive && m.emissive.r>2*m.emissive.b && m.emissive.r*m.emissiveIntensity>.035
                && box.setFromObject(o).getSize(v).x>17 && !o.isInstancedMesh)glow++;
        if(o.isInstancedMesh || !m.map)return;
        box.setFromObject(o).getSize(v);
        if(v.x>16 && v.x<20 && v.y<.15 && box.min.y>2 && box.max.y<2.3)
            pitch=[v.x,v.z].map(x=>+x.toFixed(2));
    });
    return {...data,samples,up,downFacing,narrowest:Math.min(...widths),leaves,glow,reflection,pitch};
}"""


def main():
    errors = []
    stops = [.69, .775, .82, .89, .918]
    render = run_inspect("m5e", positions=stops, measurement=PARK_PROBE)
    assert_base_health(render, errors)
    views = list(render.get("views", {}).values())
    if len(views) != len(stops):
        errors.append("Missing Olympic frames")
    for p, frame in zip(stops, views):
        check_location(frame, p, errors)
        if p == .82:
            assert_composition(frame, "olympic", errors)
        if p != .89:
            continue
        data = frame.get("measurement") or {}
        if data.get("samples",0) < 28:
            errors.append(f"Expected a continuous upward-facing low-roughness blue lake, "
                          f"found {data.get('samples')} out of 32 cross sections")
        if data.get("up", 0) < 158 or data.get("downFacing", 0):
            errors.append(f"Check both triangles per section of the lake. "
                          f"Up {data.get('up')}, down {data.get('downFacing')}")
        if data.get("leaves",0) < 12:
            errors.append("Missing alpha-tested leafy garden crowns in the Olympic plaza")
        if not data.get("reflection"):
            errors.append("Missing a textured water reflection extending south of the Water Cube")
        if not data.get("glow"):
            errors.append("Missing a warm emissive inner bowl at night")
        pitch = data.get("pitch") or []
        if len(pitch)!=2 or abs(pitch[0]-18.36)>.35 or abs(pitch[1]-20.56)>.35:
            errors.append(f"Expected an elliptical surface about 18.36 by 20.56 inside the track, got {pitch}")
    return finish_verify("m5e-park", render, errors)


if __name__ == "__main__":
    raise SystemExit(main())
