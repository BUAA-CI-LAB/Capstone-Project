// forbidden_city_court.js — outer court pavement, imperial way, contact shadows.
import * as THREE from 'three';
import { rng, makeCanvasTexture, instanced } from '../geo_kit.js';

/* one shared soft radial contact-shadow texture */
let _shadowTex = null;
export function contactShadowTexture() {
  if (_shadowTex) return _shadowTex;
  _shadowTex = makeCanvasTexture(128, (ctx, s) => {
    const g = ctx.createRadialGradient(s / 2, s / 2, 4, s / 2, s / 2, s / 2);
    g.addColorStop(0, 'rgba(0,0,0,0.55)');
    g.addColorStop(0.6, 'rgba(0,0,0,0.28)');
    g.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = g; ctx.fillRect(0, 0, s, s);
  });
  return _shadowTex;
}

export function contactShadow(x, z, sx, sz, y = 0.145) {
  // court pavement top is at y=.12 — every shadow plane must sit just above it
  const m = new THREE.Mesh(
    new THREE.PlaneGeometry(1, 1),
    new THREE.MeshBasicMaterial({ map: contactShadowTexture(), transparent: true, depthWrite: false }));
  m.rotation.x = -Math.PI / 2;
  m.position.set(x, Math.max(y, 0.14), z);
  m.scale.set(sx, sz, 1);
  m.renderOrder = 1;
  return m;
}

/* weathered grey paver tile, subtle per-tile variation via vertex color */
function paverTexture() {
  const r = rng(31);
  return makeCanvasTexture(256, (ctx, s) => {
    ctx.fillStyle = '#8d8a82'; ctx.fillRect(0, 0, s, s);
    for (let i = 0; i < 700; i++) {
      const v = 118 + Math.floor(r() * 46);
      ctx.fillStyle = `rgb(${v},${v - 2},${v - 6})`;
      ctx.fillRect(r() * s, r() * s, 1 + r() * 4, 1 + r() * 4);
    }
    ctx.strokeStyle = 'rgba(40,38,34,0.5)'; ctx.lineWidth = 5;
    ctx.strokeRect(0, 0, s, s);
  }, { srgb: true, repeat: [1, 1] });
}

/* pale imperial-way slab with lateral carved borders */
function imperialWayTexture() {
  const r = rng(57);
  return makeCanvasTexture(256, (ctx, s) => {
    ctx.fillStyle = '#cfc8b4'; ctx.fillRect(0, 0, s, s);
    for (let i = 0; i < 500; i++) {
      const v = 190 + Math.floor(r() * 30);
      ctx.fillStyle = `rgb(${v},${v - 4},${v - 14})`;
      ctx.fillRect(r() * s, r() * s, 1 + r() * 3, 1 + r() * 3);
    }
    // lateral borders
    ctx.strokeStyle = '#a89f86'; ctx.lineWidth = 10;
    ctx.strokeRect(14, 14, s - 28, s - 28);
    ctx.strokeStyle = 'rgba(120,110,88,0.6)'; ctx.lineWidth = 3;
    ctx.strokeRect(26, 26, s - 52, s - 52);
    // faint cloud scroll
    ctx.strokeStyle = 'rgba(140,130,104,0.5)'; ctx.lineWidth = 4;
    ctx.beginPath(); ctx.arc(s / 2, s / 2, s * 0.16, 0.4, 4.6); ctx.stroke();
    ctx.beginPath(); ctx.arc(s / 2, s / 2, s * 0.09, 2.2, 6.4); ctx.stroke();
  }, { srgb: true });
}

/* court pavement x -48..48, z 28..126; top at y=.12 (clears plaza .02, below .14).
   Canal slot (z 115.5..122.5) is left open — water sits above .02. */
export function buildCourtPavement() {
  const g = new THREE.Group();
  g.name = 'court_pavement';
  const r = rng(9);
  const mPaver = new THREE.MeshStandardMaterial({ map: paverTexture(), roughness: 0.95 });
  const mWay = new THREE.MeshStandardMaterial({ map: imperialWayTexture(), roughness: 0.9 });
  mWay.map.wrapS = mWay.map.wrapT = THREE.RepeatWrapping;
  mWay.map.repeat.set(1, 9);

  const X0 = -48, X1 = 48, Z0 = 28, Z1 = 126;
  const CZ0 = 115.5, CZ1 = 122.5; // canal slot
  const WAY = 10; // imperial way width

  const pavers = [];
  const tile = 2.4;
  for (let z = Z0; z < Z1; z += tile) {
    const zc = z + tile / 2;
    if (zc > CZ0 - tile / 2 && zc < CZ1 + tile / 2) continue; // skip canal row
    for (let x = X0; x < X1; x += tile) {
      const xc = x + tile / 2;
      if (Math.abs(xc) < WAY / 2) continue; // imperial way strip
      const v = 0.82 + r() * 0.22;
      pavers.push({ x: xc, y: 0.06, z: zc, sx: tile - 0.06, sy: 0.12, sz: tile - 0.06,
        color: new THREE.Color(v, v * 0.99, v * 0.96) });
    }
  }
  g.add(instanced(new THREE.BoxGeometry(1, 1, 1), mPaver, pavers));

  // imperial way: continuous pale slabs, z 28..115.5 (stops at canal)
  const wayLen = CZ0 - Z0;
  const way = new THREE.Mesh(new THREE.BoxGeometry(WAY, 0.12, wayLen), mWay);
  way.position.set(0, 0.06, Z0 + wayLen / 2);
  way.receiveShadow = true;
  g.add(way);
  // way continues south of canal to wall
  const way2 = new THREE.Mesh(new THREE.BoxGeometry(WAY, 0.12, Z1 - CZ1), mWay);
  way2.position.set(0, 0.06, CZ1 + (Z1 - CZ1) / 2);
  way2.receiveShadow = true;
  g.add(way2);
  // lateral border strips flanking the way
  const mBorder = new THREE.MeshStandardMaterial({ color: 0x9a9484, roughness: 0.95 });
  for (const sx of [-1, 1]) {
    const b1 = new THREE.Mesh(new THREE.BoxGeometry(0.7, 0.13, wayLen), mBorder);
    b1.position.set(sx * (WAY / 2 + 0.35), 0.065, Z0 + wayLen / 2);
    g.add(b1);
    const b2 = new THREE.Mesh(new THREE.BoxGeometry(0.7, 0.13, Z1 - CZ1), mBorder);
    b2.position.set(sx * (WAY / 2 + 0.35), 0.065, CZ1 + (Z1 - CZ1) / 2);
    g.add(b2);
  }

  // soft grounding shadow around the principal terrace base
  g.add(contactShadow(0, 60, 66, 46, 0.145));
  return g;
}
