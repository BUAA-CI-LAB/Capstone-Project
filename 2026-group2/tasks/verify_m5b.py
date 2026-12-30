"""Check the real eave profiles, ceramic relief, legible plaque and courtyard shadows."""

from verify_common import assert_base_health, assert_composition, finish_verify, run_inspect
from verify_m2c import PLAQUE_PROBE, lighting

CRAFT_PROBE = """() => {
  const T=window.__THREE;
  const group=window.__scene.getObjectByName('timber');
  const court=window.__scene.getObjectByName('court_pavement');
  if (!group || !court) return null;
  const local=new T.Matrix4(), transform=new T.Matrix4(), point=new T.Vector3();
  const lips=[new Set(),new Set()], hips=[new Set(), new Set(), new Set(), new Set()];
  group.updateWorldMatrix(true,true);
  const inverse=group.matrixWorld.clone().invert();
  let meshes=0, instances=0, valid=true, contacts=0;
  group.traverseVisible(o=>{
    if(!o.isMesh) return;
    meshes++;
    if(!o.geometry.boundingBox)o.geometry.computeBoundingBox();
    const center=o.geometry.boundingBox.getCenter(new T.Vector3());
    for(let i=0;i<(o.isInstancedMesh?o.count:1);i++){
      if(o.isInstancedMesh)o.getMatrixAt(i,local);
      else local.identity();
      transform.multiplyMatrices(inverse,o.matrixWorld).multiply(local);
      point.copy(center).applyMatrix4(transform);
      instances++;
      if(!transform.elements.every(Number.isFinite))valid=false;
      const {x,y,z}=point, u=Math.abs(x), v=Math.abs(z);
      if(z>=12.7 && z<=13.5 && y>=11.05 && y<=12.65) lips[0].add(Math.round(x*10));
      if(z>=10.9 && z<=11.7 && y>=14.35 && y<=16.5) lips[1].add(Math.round(x*10));
      if(y>15.6 && y<19.6 && v>5 && v<11.3 &&
        Math.abs(u-39*(.225+.275*v/11.2))<.67)
        hips[Number(z>0)*2+Number(x>0)].add(Math.round(v*5));
    }
  });
  court.traverseVisible(o=>{
    if(!o.isMesh || !o.material.transparent || !o.material.map)return;
    const y=o.getWorldPosition(point).y;
    if(y>.12 && y<.22)contacts++;
  });
  return {meshes,instances,valid,contacts, lips:lips.map(s=>s.size),hips:hips.map(s=>s.size),
          plaque:(""" + PLAQUE_PROBE + """)()};
}"""


def main():
    errors = []
    report = run_inspect("m5b", positions=[0, .25, .305, .35], measurement=CRAFT_PROBE)
    assert_base_health(report, errors)
    frames = list(report.get("views", {}).values())
    if len(frames) != 4:
        errors.append("Missing one of four palace shots")
    else:
        hero = frames[1]
        assert_composition(hero, "forbidden_city", errors)
        if hero.get("screenshot"):
            errors.extend(lighting(hero["screenshot"], night=False))
        observed = hero.get("measurement") or {}
        if not observed.get("valid"):
            errors.append("Missing timber or court_pavement or a nonfinite transform")
        if min(observed.get("lips", [0])) < 70:
            errors.append(f"Use repeated ceramic ends following the front of each eave. "
                          f"Counts by distinct X positions {observed.get('lips')}")
        if min(observed.get("hips", [0])) < 7:
            errors.append(f"Upper roof ornament missing on at least one hip. "
                          f"Counts by separated positions along Z {observed.get('hips')}")
        if not observed.get("contacts"):
            errors.append("Place a soft terrace shadow on top of the .12 high courtyard")
        for view in frames[1:3]:
            plaque = (view.get("measurement") or {}).get("plaque") or {}
            if plaque.get("hits", 0) < 8:
                errors.append(f"Plaque hidden by detailing at {view.get('camera')}: {plaque}")
    night = run_inspect("m5b", mode="night", positions=[.25])
    assert_base_health(night, errors)
    for view in night.get("views", {}).values():
        if view.get("screenshot"):
            errors.extend(lighting(view["screenshot"], night=True))
    report.setdefault("screenshots", []).extend(night.get("screenshots", []))
    return finish_verify("m5b-craft", report, errors)


if __name__ == "__main__":
    raise SystemExit(main())
