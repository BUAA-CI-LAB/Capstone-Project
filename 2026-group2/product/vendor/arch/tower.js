import * as THREE from 'three';
import { glass } from './glass.js';

// Study 04 · Tapered curtain-wall loft.
// tower(w, d, h, waist, crown, dx, dz, seed) -> Object3D
// Deformed closed CylinderGeometry (80 radial x 44 vertical segments):
// superellipse (n=10) section, linear lean, concave vessel profile.

const N = 10; // superellipse exponent

function scaleAt(t, waist, crown) {
  // Smooth concave vessel: horizontal tangent at the waist (t=0.55).
  if (t <= 0.55) {
    const f = (0.55 - t) / 0.55; // 1 at base -> 0 at waist
    return waist + (1 - waist) * f * f;
  }
  const f = (t - 0.55) / 0.45; // 0 at waist -> 1 at crown
  return waist + (crown - waist) * f * f;
}

export function tower(w = 16, d = 13, h = 48, waist = 1, crown = 1, dx = 0, dz = 0, seed = 1) {
  const geo = new THREE.CylinderGeometry(1, 1, 1, 80, 44, false);
  const pos = geo.attributes.position;
  const uv = geo.attributes.uv;
  const v = new THREE.Vector3();

  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i);
    const t = v.y + 0.5; // 0..1
    const s = scaleAt(t, waist, crown);
    const hw = (w * s) / 2, hd = (d * s) / 2;
    const r = Math.hypot(v.x, v.z);
    if (r > 1e-6) {
      // unit-circle direction -> superellipse point (L10 norm)
      const nx = v.x / r, nz = v.z / r;
      const n10 = Math.pow(Math.pow(Math.abs(nx), N) + Math.pow(Math.abs(nz), N), 1 / N);
      v.x = (nx / n10) * hw;
      v.z = (nz / n10) * hd;
    }
    // lean: center shifts linearly to (dx, dz)
    v.x += dx * t;
    v.z += dz * t;
    v.y = v.y * h + h / 2; // 0 .. h
    pos.setXYZ(i, v.x, v.y, v.z);
  }

  // UVs: keep CylinderGeometry's stock side UVs exactly as supplied
  // (u once around the building, v 0..1 base to crown).
  const perim = 2 * (w + d); // approx footprint perimeter
  const bays = Math.round(perim * 1.7);
  const floors = Math.round(h);
  geo.computeVertexNormals();

  const glassMat = glass(bays, floors, seed);
  const capMat = new THREE.MeshStandardMaterial({
    color: 0x3a424c, roughness: 0.4, metalness: 0.55, side: THREE.DoubleSide,
  });
  const mesh = new THREE.Mesh(geo, [glassMat, capMat, capMat]);
  mesh.castShadow = true;
  mesh.receiveShadow = true;

  // Brushed-silver trim slivers along the four curved vertical corners.
  const trimMat = new THREE.MeshStandardMaterial({
    color: 0xcfd4da, roughness: 0.32, metalness: 0.9,
  });
  const trim = new THREE.Group();
  for (const [sx, sz] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) {
    const pts = [];
    for (let i = 0; i <= 24; i++) {
      const t = i / 24;
      const s = scaleAt(t, waist, crown);
      const hw = (w * s) / 2, hd = (d * s) / 2;
      const n10 = Math.pow(Math.pow(Math.abs(sx), N) + Math.pow(Math.abs(sz), N), 1 / N);
      pts.push(new THREE.Vector3(
        (sx / n10) * hw + dx * t, t * h, (sz / n10) * hd + dz * t
      ));
    }
    const curve = new THREE.CatmullRomCurve3(pts);
    const tube = new THREE.Mesh(
      new THREE.TubeGeometry(curve, 24, 0.09, 5, false), trimMat
    );
    tube.castShadow = true;
    tube.receiveShadow = true;
    trim.add(tube);
  }

  const group = new THREE.Group();
  group.add(mesh, trim);
  return group;
}
