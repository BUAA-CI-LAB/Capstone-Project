"""Geometry regression checks for stairs and parapets on the Hall of Supreme Harmony."""
from verify_common import assert_base_health, assert_composition, finish_verify, run_inspect

TERRACE_PROBE = """() => {
    const T=window.__THREE;
    const base=window.__scene.getObjectByName('taihe_hall')?.getObjectByName('terrace');
    if (!base || !T) return null;
    const counts={wrongDirection:0,duplicate:0,stairs:[],samples:[],posts:{},paving:[]};
    const seen=new Set();
    const box=new T.Box3(), matrix=new T.Matrix4(), inst=new T.Matrix4();
    const center=new T.Vector3(), size=new T.Vector3();
    base.traverseVisible(node=>{
        if (!node.isMesh || !node.geometry?.attributes?.position) return;
        const geom=node.geometry;
        if(!geom.boundingBox) geom.computeBoundingBox();
        for(let i=0; i<(node.isInstancedMesh ? node.count : 1); i++){
            matrix.copy(node.matrixWorld);
            if(node.isInstancedMesh){node.getMatrixAt(i,inst); matrix.multiply(inst);}
            box.copy(geom.boundingBox).applyMatrix4(matrix);
            box.getCenter(center);
            box.getSize(size);
            const key=[...center.toArray(),...size.toArray()].map(n=>n.toFixed(3)).join(',');
            if(seen.has(key)) counts.duplicate++;
            seen.add(key);
            for(const [halfW,halfD,y] of [[27.5,17.5,1.8],[25,15.75,3.5],[22.5,14,5.1]]){
                if(Math.abs(Math.abs(center.x)-halfW)<.35 && Math.abs(center.z-60)<halfD-.6 &&
                   center.y>y+.15 && center.y<y+1.15 && size.x>.88 && size.z<.4)
                    counts.wrongDirection++;
                if(size.x>.4 || size.z>.4 || size.y<.6 || Math.abs(center.y-y-.42)>.18) continue;
                let edge;
                if(Math.abs(Math.abs(center.x)-halfW)<.25 && Math.abs(center.z-60)<halfD-.6)
                    edge=halfW+(center.x>0?'E':'W');
                if(Math.abs(center.z-(60-halfD))<.25 && Math.abs(center.x)<halfW-.6)
                    edge=halfW+'N';
                if(edge) counts.posts[edge]=(counts.posts[edge]||0)+1;
            }
        }
    });
    // Check halfway across every tread. The top flight meets the paving
    // at world Z=74, and descends to the south over 8.64 design units.
    const ray=new T.Raycaster(new T.Vector3(),new T.Vector3(0,-1,0));
    for(const x of [26.15,23.65,21.15]){
        ray.ray.origin.set(x,8,64.65);
        const hit=ray.intersectObject(base,true)[0];
        counts.paving.push(hit?+hit.point.y.toFixed(3):null);
    }
    for(const x of [-15.5,1.52,15.5]){
        const heights=[];
        for(let i=0;i<24;i++){
            const z=74+.36*(i+.5);
            ray.ray.origin.set(x,8,z);
            const hit=ray.intersectObject(base,true)[0];
            const top=hit?+hit.point.y.toFixed(3):null;
            heights.push(top);
            if(top===null || Math.abs(top-(24-i)*.215)>.105)
                counts.stairs.push({x,z:+z.toFixed(2),got:top,expected:+((24-i)*.215).toFixed(3)});
        }
        counts.samples.push(heights);
    }
    return counts;
}"""


def check_steps(data):
    if not data:
        return ["Missing terrace under taihe_hall"]
    errors = []
    if data["wrongDirection"]:
        errors.append(f"{data['wrongDirection']} east/west panels or rails still oriented across their runs")
    if data["duplicate"] > 4:
        errors.append(f"{data['duplicate']} duplicate stone pieces. Check the north row and doubled corners.")
    if data["stairs"]:
        errors.append(f"Incorrect top surfaces at {len(data['stairs'])} of 72 step centers. "
                      f"First issues {data['stairs'][:3]}. Tread centers from local z=14.18 through 22.46.")
    return errors


def check_edges(data):
    errors = check_steps(data)
    if not data:
        return errors
    sparse = {f"{w}{face}": data["posts"].get(f"{w}{face}", 0)
              for w in [27.5, 25, 22.5] for face in "EWN"
              if data["posts"].get(f"{w}{face}", 0) < (20 if face == "N" else 14)}
    if sparse:
        errors.append(f"Unsupported marble railings, post counts by half width and side {sparse}. "
                      "Keep interior posts even when endpoints are omitted.")
    target = [1.8, 3.5, 5.16]
    if any(h is None or abs(h-t) > .018 for h,t in zip(data["paving"],target,strict=True)):
        errors.append(f"Finished paving heights {data['paving']}, expected {target} above stone bodies.")
    return errors


def main():
    errors = []
    render = run_inspect("m2b", positions=[.25], mode="day", measurement=TERRACE_PROBE)
    assert_base_health(render, errors)
    frame = render["views"].get("p025", {})
    assert_composition(frame, "forbidden_city", errors)
    errors.extend(check_steps(frame.get("measurement")))
    return finish_verify("m2b-terrace", render, errors)


if __name__ == "__main__":
    raise SystemExit(main())
