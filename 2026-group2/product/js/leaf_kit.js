// leaf_kit.js — shared procedural leaf texture + instanced cross-plane canopies.
import * as THREE from 'three';
import { rng } from './geo_kit.js';

let _tex = null;
/* 256px seeded leaf-cluster texture: transparent ground, ragged flecks,
   deep olive base -> sage/yellow lit tips. Grayscale-ish so instance tint works. */
export function leafTexture() {
  if (_tex) return _tex;
  const s = 256;
  const c = document.createElement('canvas');
  c.width = c.height = s;
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, s, s);
  const r = rng(1234);
  // irregular branching skeleton
  const branches = [];
  function branch(x, y, ang, len, w, depth) {
    if (depth > 4 || len < 6) return;
    const x2 = x + Math.cos(ang) * len, y2 = y + Math.sin(ang) * len;
    branches.push([x, y, x2, y2, w]);
    const n = 2 + Math.floor(r() * 2);
    for (let i = 0; i < n; i++) {
      branch(x2, y2, ang + (r() - 0.5) * 1.6, len * (0.55 + r() * 0.3), w * 0.6, depth + 1);
    }
  }
  branch(s / 2, s * 0.92, -Math.PI / 2, s * 0.28, 7, 0);
  branch(s * 0.3, s * 0.95, -Math.PI / 2 - 0.5, s * 0.2, 5, 0);
  branch(s * 0.7, s * 0.95, -Math.PI / 2 + 0.5, s * 0.2, 5, 0);
  for (const [x1, y1, x2, y2, w] of branches) {
    ctx.strokeStyle = 'rgba(70,80,45,0.55)';
    ctx.lineWidth = w;
    ctx.lineCap = 'round';
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
  }
  // hundreds of ragged leaf flecks clustered along branches
  for (let i = 0; i < 900; i++) {
    const b = branches[Math.floor(r() * branches.length)];
    const t = r();
    const cx = b[0] + (b[2] - b[0]) * t + (r() - 0.5) * 26;
    const cy = b[1] + (b[3] - b[1]) * t + (r() - 0.5) * 26;
    if (cx < 4 || cx > s - 4 || cy < 4 || cy > s - 4) continue;
    const h = cy / s; // 0 top (lit) .. 1 bottom (shade)
    const v = 150 - h * 95 + r() * 30; // light tips, deep olive base
    const g = v * (0.92 + r() * 0.1);
    const bl = v * (0.62 + r() * 0.12);
    const warm = r() < 0.22; // yellow lit tips
    ctx.fillStyle = warm
      ? `rgba(${Math.min(255, v + 40)},${Math.min(255, g + 25)},${bl * 0.55},${0.5 + r() * 0.5})`
      : `rgba(${v * 0.85},${g},${bl},${0.45 + r() * 0.55})`;
    const fw = 2 + r() * 5, fh = 1.5 + r() * 4;
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(r() * Math.PI);
    ctx.beginPath();
    ctx.ellipse(0, 0, fw, fh, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }
  _tex = new THREE.CanvasTexture(c);
  _tex.colorSpace = THREE.SRGBColorSpace;
  _tex.wrapS = _tex.wrapT = THREE.ClampToEdgeWrapping;
  _tex.generateMipmaps = true;
  _tex.minFilter = THREE.LinearMipmapLinearFilter;
  _tex.anisotropy = 4;
  return _tex;
}

const PLANE = new THREE.PlaneGeometry(1, 1);
PLANE.translate(0, 0.5, 0); // base at y=0, extends up

let _mat = null;
export function leafMaterial() {
  if (_mat) return _mat;
  _mat = new THREE.MeshStandardMaterial({
    map: leafTexture(), color: 0xffffff, roughness: 0.95, metalness: 0,
    alphaTest: 0.12, side: THREE.DoubleSide, transparent: false,
  });
  return _mat;
}

/* Build one instanced canopy mesh for many tree centers.
   centers: [{x,y,z, w, h, ry, color, tilt}] — w/h = FULL crown width/height,
   y = base of crown (trunk top). 3 planes per center at varied angles. */
export function leafCanopy(centers, { castShadow = false } = {}) {
  const per = 3;
  const mesh = new THREE.InstancedMesh(PLANE, leafMaterial(), centers.length * per);
  const m = new THREE.Matrix4(), q = new THREE.Quaternion(),
    p = new THREE.Vector3(), s = new THREE.Vector3(), e = new THREE.Euler();
  const r = rng(99);
  let i = 0;
  for (const c of centers) {
    for (let k = 0; k < per; k++) {
      const ry = (c.ry || 0) + k * (Math.PI / 3) + (r() - 0.5) * 0.5;
      const tilt = (c.tilt || 0) + (k === 1 ? 0.28 : k === 2 ? -0.22 : 0) + (r() - 0.5) * 0.12;
      e.set(tilt, ry, 0);
      q.setFromEuler(e);
      p.set(c.x, c.y, c.z);
      const wv = c.w * (0.9 + r() * 0.25), hv = c.h * (0.9 + r() * 0.2);
      s.set(wv, hv, wv);
      m.compose(p, q, s);
      mesh.setMatrixAt(i, m);
      if (c.color) mesh.setColorAt(i, c.color);
      i++;
    }
  }
  mesh.instanceMatrix.needsUpdate = true;
  if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  mesh.castShadow = castShadow;
  mesh.receiveShadow = false;
  return mesh;
}
