// palace_detail.js — M5b roof decorator: 110 front barrel tile ends + 10 gold
// hip creatures per upper hip + inward chiwen at ridge ends.
// Invoked AFTER tintRoof on each SDK roof group; all detail is attached INSIDE
// the group in its original 35 x 21 x 6 units (group scale handles the rest).
import * as THREE from 'three';
import { instanced } from '../geo_kit.js';

const N = 33;

function mat(color, rough = 0.45, extra = {}) {
  return new THREE.MeshStandardMaterial({ color, roughness: rough, metalness: 0.55, ...extra });
}

/* seated gold beast: low body, upright neck, head, upswept curled tail */
function beastGeo(variant) {
  const parts = [];
  const body = new THREE.SphereGeometry(0.15, 8, 6);
  body.scale(1, 0.7, 1.3);
  parts.push([body, 0, 0.12, 0]);
  const neck = new THREE.CylinderGeometry(0.045, 0.07, 0.2, 6);
  parts.push([neck, 0, 0.28, -0.09]);
  const head = new THREE.SphereGeometry(0.07, 7, 5);
  head.scale(1, 0.85, 1.2);
  parts.push([head, 0, 0.39, -0.12]);
  const tail = new THREE.TorusGeometry(0.08, 0.026, 5, 10, Math.PI * 1.25);
  tail.rotateX(-Math.PI / 2.4);
  parts.push([tail, 0, 0.14, 0.15]);
  const geo = new THREE.BufferGeometry();
  const pos = [], nor = [], idx = [];
  let off = 0;
  for (const [g, px, py, pz] of parts) {
    const p = g.attributes.position, n = g.attributes.normal;
    for (let i = 0; i < p.count; i++) {
      pos.push(p.getX(i) + px, p.getY(i) + py, p.getZ(i) + pz);
      nor.push(n.getX(i), n.getY(i), n.getZ(i));
    }
    if (g.index) for (let i = 0; i < g.index.count; i++) idx.push(g.index.getX(i) + off);
    else for (let i = 0; i < p.count; i++) idx.push(i + off);
    off += p.count;
  }
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
  geo.setIndex(idx);
  if (variant) geo.rotateZ(0.06);
  return geo;
}

/* chiwen: inward-facing gold guardian, rising tail embracing the ridge end */
function chiwenGeo() {
  const parts = [];
  const body = new THREE.SphereGeometry(0.28, 9, 7);
  body.scale(1, 0.8, 1.5);
  parts.push([body, 0, 0.20, 0]);
  const head = new THREE.SphereGeometry(0.15, 8, 6);
  head.scale(1, 0.9, 1.3);
  parts.push([head, 0, 0.48, -0.28]);
  const jaw = new THREE.BoxGeometry(0.20, 0.08, 0.24);
  parts.push([jaw, 0, 0.38, -0.34]);
  const tail = new THREE.TorusGeometry(0.32, 0.065, 6, 14, Math.PI * 1.35);
  tail.rotateX(-Math.PI / 2.1);
  parts.push([tail, 0, 0.28, 0.28]);
  const geo = new THREE.BufferGeometry();
  const pos = [], nor = [], idx = [];
  let off = 0;
  for (const [g, px, py, pz] of parts) {
    const p = g.attributes.position, n = g.attributes.normal;
    for (let i = 0; i < p.count; i++) {
      pos.push(p.getX(i) + px, p.getY(i) + py, p.getZ(i) + pz);
      nor.push(n.getX(i), n.getY(i), n.getZ(i));
    }
    if (g.index) for (let i = 0; i < g.index.count; i++) idx.push(g.index.getX(i) + off);
    else for (let i = 0; i < p.count; i++) idx.push(i + off);
    off += p.count;
  }
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
  geo.setIndex(idx);
  return geo;
}

/* read the 11 x 33 front template from the first mesh of the first child group */
function frontRows(roofGroup) {
  const face = roofGroup.children[0];
  const mesh = face.children[0];
  const p = mesh.geometry.attributes.position;
  const rows = [];
  for (let r = 0; r < 11; r++) {
    const row = [];
    for (let i = 0; i < N; i++) {
      const idx = r * N + i;
      row.push(new THREE.Vector3(p.getX(idx), p.getY(idx), p.getZ(idx)));
    }
    rows.push(row);
  }
  return rows;
}

/* main entry: decorate one SDK roof group (call after tintRoof) */
export function decorateRoof(roofGroup, withBeasts) {
  const mGold = mat(0xd4a017, 0.22, { metalness: 0.9 });
  const rows = frontRows(roofGroup);

  // ---- 110 barrel tile ends: one continuous row left->right along the
  //      OUTER edge row (index 10), interpolating all three coordinates ----
  const tileGeo = new THREE.CylinderGeometry(0.125, 0.125, 0.10, 10);
  tileGeo.rotateX(Math.PI / 2);
  const outer = rows[10];
  const tiles = [], rims = [], faces = [];
  for (let k = 0; k < 110; k++) {
    const t = (k / 109) * (N - 1);
    const i0 = Math.min(N - 2, Math.floor(t)), f = t - i0;
    const a = outer[i0], b = outer[i0 + 1];
    const x = a.x + (b.x - a.x) * f;
    const y = a.y + (b.y - a.y) * f;
    const z = a.z + (b.z - a.z) * f;
    const r = 0.11 + (k % 3) * 0.012; // subtle size rhythm, radius .11-.134
    const s = r / 0.125;
    tiles.push({ x, y: y - 0.03, z: z + 0.02, sx: s, sy: s, sz: 1 });
    rims.push({ x, y: y - 0.03, z: z + 0.075, sx: s, sy: s, sz: 1 });
    faces.push({ x, y: y - 0.03, z: z + 0.085, sx: s * 0.72, sy: s * 0.72, sz: 1 });
  }
  roofGroup.add(instanced(tileGeo, mGold, tiles));
  const mRim = mat(0x6b4a10, 0.5, { metalness: 0.4 });
  const mFace = mat(0xe0b23a, 0.42, { metalness: 0.6 });
  const rimGeo = new THREE.CylinderGeometry(0.125, 0.125, 0.012, 10);
  rimGeo.rotateX(Math.PI / 2);
  const faceGeo = new THREE.CylinderGeometry(0.125, 0.125, 0.012, 10);
  faceGeo.rotateX(Math.PI / 2);
  roofGroup.add(instanced(rimGeo, mRim, rims));
  roofGroup.add(instanced(faceGeo, mFace, faces));

  if (!withBeasts) return;

  // ---- ten gold creatures per upper hip: rows 5.5..9.9, feet on the
  //      round hip ridge (tube radius .12), facing outward via ry ----
  const gA = beastGeo(false), gB = beastGeo(true);
  const listA = [], listB = [];
  const hipPts = rows.map(row => {
    const v = row[N - 1]; // right hip (max X)
    return new THREE.Vector3(v.x, v.y, v.z);
  });
  for (const [sx, sz] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) {
    for (let k = 0; k < 10; k++) {
      const rowF = 5.5 + (k / 9) * 4.4; // 5.5 .. 9.9 inclusive
      const i0 = Math.min(9, Math.floor(rowF)), f = rowF - i0;
      const a = hipPts[i0], b = hipPts[i0 + 1];
      const dx = sx * (a.x + (b.x - a.x) * f);
      const y = a.y + (b.y - a.y) * f;
      const dz = sz * (a.z + (b.z - a.z) * f);
      // nose is on -local Z; face down the hip (toward the eave corner)
      const ry = Math.atan2(-dx, -dz);
      const s = 0.94 + (k % 3) * 0.09; // .94-1.12, beast ~.45 high
      (k % 2 ? listB : listA).push({
        x: dx, y: y + 0.12, z: dz,
        sx: s, sy: s, sz: s, ry,
      });
    }
  }
  roofGroup.add(instanced(gA, mGold, listA));
  roofGroup.add(instanced(gB, mGold, listB));

  // ---- chiwen at both ridge ends, facing inward, tail rising over the ridge ----
  const cw = chiwenGeo();
  for (const s of [-1, 1]) {
    const c = new THREE.Mesh(cw, mGold);
    c.position.set(s * 7.875, 6.18, 0);
    c.rotation.y = s > 0 ? Math.PI / 2 : -Math.PI / 2; // nose (-local Z) faces inward along X
    c.castShadow = true;
    roofGroup.add(c);
  }
}
