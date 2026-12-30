// grove.js — dense instanced leaf-textured forest canopies (M5c).
import * as THREE from 'three';
import { rng, instanced } from './geo_kit.js';
import { leafCanopy } from './leaf_kit.js';

// light desaturated sage/olive/yellow tints (multiplied onto the leaf texture)
const PALETTE = [0x98bd83, 0xa3c08a, 0x8fb57e, 0x9db984, 0xb0c489,
  0xa8bd7f, 0xbcc98f, 0xd2ce97, 0x93b07a, 0x8aa878, 0xa5c08d, 0xc4c98e];

// hill surface height (palace rise: sphere r=46, scale 1.6/0.24/1, center (0,-0.5,-35))
export function hillHeight(x, z) {
  const dx = x / 1.6, dz = z + 35;
  const d2 = dx * dx + dz * dz;
  if (d2 > 46 * 46) return 0;
  return 46 * 0.24 * Math.sqrt(1 - d2 / (46 * 46)) - 0.5;
}

/**
 * Fill `out` with crown transforms on a jittered ~spacing grid over a band.
 * yFn(x,z) gives terrain height; avoid(x,z) rejects a spot.
 * Crown entries use FULL width/height (w,h) with y at the crown base.
 */
function band(out, r, x0, x1, z0, z1, spacing, yFn, avoid, opts = {}) {
  const { yMin = 3, yMax = 6, tall = 0.08, dense = 1 } = opts;
  const step = spacing;
  for (let z = z0; z <= z1; z += step) {
    for (let x = x0; x <= x1; x += step) {
      if (r() > dense) continue;
      const px = x + (r() - 0.5) * step * 0.9;
      const pz = z + (r() - 0.5) * step * 0.9;
      if (avoid && avoid(px, pz)) continue;
      const y = yFn(px, pz);
      const isTall = r() < tall;
      const base = y + yMin + r() * (yMax - yMin);
      const col = new THREE.Color(PALETTE[Math.floor(r() * PALETTE.length)]);
      col.multiplyScalar(0.82 + r() * 0.4);
      // radii as before, doubled to full w/h; base lowered by half height
      const rad = isTall ? 2.2 + r() * 0.8 : 4.5 + r() * 2.3;
      const vrad = isTall ? rad * (1.6 + r() * 0.7) : 2.4 + r() * 1.7;
      out.push({
        x: px + (r() - 0.5) * 1.2,
        y: base - vrad * 0.5,
        z: pz + (r() - 0.5) * 1.2,
        w: rad * 2, h: vrad * 2,
        ry: r() * Math.PI * 2,
        tilt: (r() - 0.5) * 0.2,
        color: col.clone().multiplyScalar(0.9 + r() * 0.2),
      });
    }
  }
}

/**
 * Build a dense grove group. `bands` = [{x0,x1,z0,z1,opts}].
 * Returns { group, trunks } — trunks are pre-built instanced meshes to add.
 */
export function buildGrove(seed, bands, yFn = () => 0, avoid = null) {
  const r = rng(seed);
  const group = new THREE.Group();
  const crowns = [];
  for (const b of bands) band(crowns, r, b.x0, b.x1, b.z0, b.z1, b.spacing || 7, yFn, avoid, b.opts);
  group.add(leafCanopy(crowns));

  // older thin trunks + secondary cypresses emerging from the groves
  const trunkT = [], cypT = [];
  const trunkMat = new THREE.MeshStandardMaterial({ color: 0x2e241c, roughness: 0.95 });
  const trunkGeo = new THREE.CylinderGeometry(0.12, 0.2, 1, 5);
  trunkGeo.translate(0, 0.5, 0);
  for (const b of bands) {
    const n = Math.floor((b.x1 - b.x0) * (b.z1 - b.z0) / 900);
    for (let i = 0; i < n; i++) {
      const x = b.x0 + r() * (b.x1 - b.x0);
      const z = b.z0 + r() * (b.z1 - b.z0);
      if (avoid && avoid(x, z)) continue;
      const y = yFn(x, z);
      const h = 5 + r() * 5;
      trunkT.push({ x, y, z, sy: h, ry: r() * Math.PI });
      const col = new THREE.Color(0x98bd83).lerp(new THREE.Color(0x6f8f5a), r() * 0.6);
      cypT.push({ x, y: y + h * 0.75, z, w: 1.8 + r(), h: 5.2 + r() * 3.2,
        ry: r() * 3, color: col });
    }
  }
  if (trunkT.length) group.add(instanced(trunkGeo, trunkMat, trunkT));
  if (cypT.length) group.add(leafCanopy(cypT));
  return group;
}
