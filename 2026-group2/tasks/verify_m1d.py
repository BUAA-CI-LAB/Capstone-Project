"""Check measured building extents, street encroachment and evening initialization."""
from verify_common import assert_base_health, assert_composition, finish_verify, run_inspect

PLOTS = {
    "palace": (-55,55,21,134),
    "cbd": (38,136,-66,21),
    "olympic": (-132,-29,-106,-12),
    "avenue": (-250,250,1,23),
    "boulevard": (-4,4,-250,250),
}

EXTENTS = """() => {
 const T=window.__THREE;
 const city=__scene.getObjectByName('urban_base');
 const walls=city?.children.find(m=>m.isInstancedMesh&&m.geometry.attributes.aUvScale);
 if(!walls)return null;
 const bounds=new T.Box3(), tmp=new T.Matrix4(),g=walls.geometry;
 if(!g.boundingBox)g.computeBoundingBox();
 const lots=[];
 for (let n=0;n<walls.count;n++) {
   walls.getMatrixAt(n,tmp);
   bounds.copy(g.boundingBox).applyMatrix4(tmp.premultiply(walls.matrixWorld));
   if(bounds.max.x<-250 || bounds.min.x>250 || bounds.max.z<-250 || bounds.min.z>250)continue;
   lots.push([bounds.min.x,bounds.max.x,bounds.min.z,bounds.max.z,bounds.max.y]);
 }
 const m=walls.material;
 return {lots,count:walls.count,illumination:m.emissiveMap?m.emissiveIntensity:0};
}"""


def overlaps(a,b):
    return (a[1]>b[0]+.005 and a[0]<b[1]-.005 and
            a[3]>b[2]+.005 and a[2]<b[3]-.005)


def check_lots(data, *, plots=PLOTS):
    if not data or data["count"]<1400:
        return ["Retain the dense instanced urban_base with its aUvScale transform"]
    errors=[]
    lots=data["lots"]
    for key, bounds in plots.items():
        hits=[a for a in lots if overlaps(a,bounds)]
        if hits:
            example=[round(v,1) for v in hits[0][:4]]
            errors.append(f"{len(hits)} buildings overlap {key} {bounds}, e.g. X/X/Z/Z {example}")
    pairs=sum(any(overlaps(a,b) for b in lots[i+1:]) for i,a in enumerate(lots))
    if pairs:
        errors.append(f"{pairs} overlapping urban lots. Fit the complete footprint inside each grid cell.")
    for side in (-1,1):
        side_lots=[a for a in lots if 64<side*(a[0]+a[1])/2<136 and 38<(a[2]+a[3])/2<129]
        if len(side_lots)<5:
            errors.append(f"Only {len(side_lots)} blocks on palace side X sign {side}, expect low neighborhoods.")
        elif max(a[4] for a in side_lots)>8.1:
            errors.append(f"Palace side X sign {side} exceeds 8.1, limit the final height of these neighbors")
    return errors


def main():
    tour=run_inspect("m1d", positions=[0,.25,1], measurement=EXTENTS)
    errors=[]
    assert_base_health(tour,errors)
    views=tour.get("views") or {}
    assert_composition(views.get("p025",{}),"forbidden_city",errors)
    data=views.get("p000",{}).get("measurement")
    errors.extend(check_lots(data))
    dusk=(data or {}).get("illumination",0)
    night=(views.get("p100",{}).get("measurement") or {}).get("illumination",0)
    if not 0<dusk<night:
        errors.append(f"Check initial material in onModeChange. Expected dim dusk {dusk} before night {night}")
    return finish_verify("m1d-blocks",tour,errors)


if __name__=="__main__":
    raise SystemExit(main())
