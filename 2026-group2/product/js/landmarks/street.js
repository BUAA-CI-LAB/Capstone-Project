// street.js — shared Guomao street group: furniture, contact shadows,
// pools of light, planting. World coordinates under the cbd root.
import * as THREE from 'three';
import { instanced, makeCanvasTexture } from '../geo_kit.js';
import { leafCanopy } from '../leaf_kit.js';

// finished leaf helper: one small tree (trunk + shared leaf_kit canopy)
export function makeTree(x, y, z, s = 1) {
  const g = new THREE.Group();
  const trunk = new THREE.Mesh(
    new THREE.CylinderGeometry(0.09 * s, 0.13 * s, 1.6 * s, 6),
    new THREE.MeshStandardMaterial({ color: 0x5a4632, roughness: 1 })
  );
  trunk.position.set(x, y + 0.8 * s, z);
  const crown = leafCanopy([{
    x, y: y + 1.5 * s, z,
    w: 1.9 * s, h: 2.1 * s,
    color: new THREE.Color(0xa3c08a),
  }], { castShadow: true });
  g.add(trunk, crown);
  return g;
}

// one shared radial alpha texture for feathered contact shadows / light pools
let _radial = null;
function radialTex() {
  if (_radial) return _radial;
  _radial = makeCanvasTexture(128, (ctx, s) => {
    const g = ctx.createRadialGradient(s / 2, s / 2, 0, s / 2, s / 2, s / 2);
    g.addColorStop(0, 'rgba(255,255,255,1)');
    g.addColorStop(0.55, 'rgba(255,255,255,0.55)');
    g.addColorStop(1, 'rgba(255,255,255,0)');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, s, s);
  }, { srgb: false });
  return _radial;
}

// feathered contact shadow quad (dark, white radial map fades to zero)
export function contactShadow(x, z, w, d, opacity = 0.35) {
  const m = new THREE.Mesh(
    new THREE.PlaneGeometry(w, d),
    new THREE.MeshBasicMaterial({
      color: 0x000000, map: radialTex(), transparent: true,
      opacity, depthWrite: false,
    })
  );
  m.rotation.x = -Math.PI / 2;
  m.position.set(x, 0.155, z);
  m.renderOrder = 1;
  return m;
}

// warm pool of light on pavement (additive, no point lights)
export function lightPool(x, z, w, d, intensity = 1) {
  const m = new THREE.Mesh(
    new THREE.PlaneGeometry(w, d),
    new THREE.MeshBasicMaterial({
      color: 0xffc887, map: radialTex(), transparent: true,
      opacity: 0.0, blending: THREE.AdditiveBlending, depthWrite: false,
    })
  );
  m.rotation.x = -Math.PI / 2;
  m.position.set(x, 0.17, z);
  m.renderOrder = 2;
  m.userData.poolIntensity = intensity;
  return m;
}

// low stone planter with soil + hedge
export function planter(x, z, w, d, ry = 0) {
  const g = new THREE.Group();
  const stone = new THREE.MeshStandardMaterial({ color: 0x8d8a82, roughness: 0.9 });
  const soil = new THREE.MeshStandardMaterial({ color: 0x4c6a3c, roughness: 1 });
  const hedge = new THREE.MeshStandardMaterial({ color: 0x4a6b35, roughness: 0.95, flatShading: true });
  const base = new THREE.Mesh(new THREE.BoxGeometry(w, 0.55, d), stone);
  base.position.y = 0.28;
  base.castShadow = base.receiveShadow = true;
  const s = new THREE.Mesh(new THREE.BoxGeometry(w - 0.3, 0.15, d - 0.3), soil);
  s.position.y = 0.58;
  const h = new THREE.Mesh(new THREE.BoxGeometry(w - 0.5, 0.4, d - 0.5), hedge);
  h.position.y = 0.8;
  h.castShadow = true;
  g.add(base, s, h);
  g.position.set(x, 0, z);
  g.rotation.y = ry;
  return g;
}

// small bollard / lantern: dark post + warm head (returns a Group)
export function bollards(points, headMat) {
  const g = new THREE.Group();
  const postGeo = new THREE.CylinderGeometry(0.06, 0.07, 0.7, 6);
  const postMat = new THREE.MeshStandardMaterial({ color: 0x3a3d40, metalness: 0.6, roughness: 0.5 });
  const headGeo = new THREE.SphereGeometry(0.09, 8, 8);
  const t = points.map(([x, z]) => ({ x, y: 0.35, z }));
  const h = points.map(([x, z]) => ({ x, y: 0.74, z }));
  g.add(instanced(postGeo, postMat, t), instanced(headGeo, headMat, h));
  return g;
}

// tidy planting row: instanced low hedge cubes
export function hedgeRow(x0, z0, x1, z1, n = 8) {
  const mat = new THREE.MeshStandardMaterial({ color: 0x4a6b35, roughness: 0.95, flatShading: true });
  const t = [];
  for (let i = 0; i < n; i++) {
    const f = i / (n - 1);
    t.push({
      x: x0 + (x1 - x0) * f, y: 0.3, z: z0 + (z1 - z0) * f,
      sx: 0.9, sy: 0.55, sz: 0.9,
      ry: Math.atan2(x1 - x0, z1 - z0),
    });
  }
  return instanced(new THREE.BoxGeometry(1, 1, 1), mat, t);
}
