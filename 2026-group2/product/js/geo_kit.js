// geo_kit.js — thin barrel over arch_sdk plus shared local helpers.
import * as THREE from 'three';
import * as SDK from 'arch_sdk';

export const { roof, tower, glass, bridge, lattice, membrane, prism } = SDK;

/* ---------- seeded RNG (mulberry32) ---------- */
export function rng(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/* ---------- deterministic sRGB canvas texture ---------- */
export function makeCanvasTexture(size, painter, { srgb = true, repeat = [1, 1], anisotropy = 4 } = {}) {
  const c = document.createElement('canvas');
  c.width = c.height = size;
  const ctx = c.getContext('2d');
  painter(ctx, size);
  const tex = new THREE.CanvasTexture(c);
  if (srgb) tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(repeat[0], repeat[1]);
  tex.anisotropy = anisotropy;
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  return tex;
}

/* ---------- marble paving: fine deterministic sRGB texture ---------- */
export function marblePavingTexture(seed = 7, size = 512) {
  const r = rng(seed);
  return makeCanvasTexture(size, (ctx, s) => {
    ctx.fillStyle = '#b9b4a8';
    ctx.fillRect(0, 0, s, s);
    const tile = s / 8;
    for (let i = 0; i < 8; i++) {
      for (let j = 0; j < 8; j++) {
        const v = 176 + Math.floor(r() * 26);
        ctx.fillStyle = `rgb(${v},${v - 3},${v - 10})`;
        ctx.fillRect(i * tile + 1, j * tile + 1, tile - 2, tile - 2);
        // faint veining
        if (r() < 0.5) {
          ctx.strokeStyle = `rgba(120,116,108,${0.12 + r() * 0.15})`;
          ctx.lineWidth = 1;
          ctx.beginPath();
          const x0 = i * tile + r() * tile, y0 = j * tile + r() * tile;
          ctx.moveTo(x0, y0);
          ctx.lineTo(x0 + (r() - 0.5) * tile, y0 + (r() - 0.5) * tile);
          ctx.stroke();
        }
      }
    }
  }, { srgb: true, anisotropy: 8 });
}

/* ---------- instancing helper ---------- */
export function instanced(geo, mat, transforms) {
  const mesh = new THREE.InstancedMesh(geo, mat, transforms.length);
  const m = new THREE.Matrix4();
  const q = new THREE.Quaternion();
  const p = new THREE.Vector3();
  const s = new THREE.Vector3();
  transforms.forEach((t, i) => {
    p.set(t.x || 0, t.y || 0, t.z || 0);
    q.setFromEuler(new THREE.Euler(t.rx || 0, t.ry || 0, t.rz || 0));
    s.set(t.sx ?? 1, t.sy ?? 1, t.sz ?? 1);
    m.compose(p, q, s);
    mesh.setMatrixAt(i, m);
    if (t.color) mesh.setColorAt(i, t.color);
  });
  mesh.instanceMatrix.needsUpdate = true;
  if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

/* ---------- small color utils ---------- */
export function shade(hex, f) {
  const c = new THREE.Color(hex);
  c.multiplyScalar(f);
  return c;
}
