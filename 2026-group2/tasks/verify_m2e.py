"""Measure coverage in the strips beyond the historic walls and along Olympic Green."""

from verify_common import assert_base_health, assert_composition, finish_verify, run_inspect
from verify_m2d import WORLD_PROBE, check_location

BANDS_PROBE = """() => {
  const result = (""" + WORLD_PROBE + """)();
  const T=window.__THREE, scene=window.__scene;
  const bands=[
    ['palace_setting', -135,135, -16,10],
    ['palace_setting', -115,-68, 18,115],
    ['palace_setting', 68,115, 18,115],
    ['park_setting', -180,20, -170,-123]
  ];
  const grid=bands.map(([group,x0,x1,z0,z1])=>{
    const points=[];
    for(let x=x0; x<=x1; x+=4)for(let z=z0; z<=z1; z+=4)points.push([x,z]);
    return {group, points, n:points.length};
  });
  const wide={}, matrix=new T.Matrix4(), box=new T.Box3();
  for (const name of ['palace_setting','park_setting']) {
    wide[name]=0;
    const group=scene.getObjectByName(name);
    if(!group)continue;
    group.updateWorldMatrix(true,true);
    group.traverse(m=>{
      if (!m.isMesh || !m.visible) return;
      const geometry=m.geometry;
      if (!geometry.boundingBox)geometry.computeBoundingBox();
      if(!m.isInstancedMesh) {
        box.copy(geometry.boundingBox).applyMatrix4(m.matrixWorld);
        wide[name]=Math.max(wide[name],Math.min(box.max.x-box.min.x,box.max.z-box.min.z));
        return;
      }
      for(let i=0;i<m.count;i++){
        m.getMatrixAt(i,matrix);
        box.copy(geometry.boundingBox).applyMatrix4(matrix.premultiply(m.matrixWorld));
        if(box.max.y < 3.5 || box.max.y-box.min.y<1.5 || box.max.x-box.min.x>22) continue;
        for(const region of grid)if(region.group===name) {
          region.points=region.points.filter(([x,z])=>x<box.min.x||x>box.max.x||z<box.min.z||z>box.max.z);
        }
      }
    });
  }
  result.coverage=grid.map(g=>Math.round(100*(1-g.points.length/g.n)));
  result.ground=wide;
  return result;
}"""


def main():
    errors = []
    positions = [.115, .25, .82]
    report = run_inspect("m2e", positions=positions, measurement=BANDS_PROBE)
    assert_base_health(report, errors)
    frames = report.get("views", {})
    if len(frames) != len(positions):
        errors.append("Missing one of the landscape shots")
    for p, frame in zip(positions, frames.values()):
        check_location(frame, p, errors, complete=False)
    assert_composition(frames.get("p025", {}), "forbidden_city", errors)
    data = frames.get("p025", {}).get("measurement") or {}
    if min(data.get("coverage") or [0]) < 54:
        errors.append(f"Insufficient grove coverage for palace north/west/east and park north in percent: {data.get('coverage')}")
    if min(list((data.get("ground") or {}).values()) or [0]) < 2500:
        errors.append(f"Visible ground edge. Extend both settings to 3100 units, got {data.get('ground')}")
    return finish_verify("m2e-grove", report, errors)


if __name__ == "__main__":
    raise SystemExit(main())
