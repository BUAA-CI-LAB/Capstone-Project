// forbidden_city_halls.js — reusable colonnaded pavilion + flanking court halls.
import * as THREE from 'three';
import { roof, rng, makeCanvasTexture, instanced } from '../geo_kit.js';
import { contactShadow } from './forbidden_city_court.js';

const C = {
  vermilion: 0x9e2b20, vermilionDark: 0x7c1f16, ochre: 0xb07a2e,
  gold: 0xc9a227, teal: 0x1f6f6b, soffit: 0x2a1c14,
};

function mat(color, rough = 0.7, extra = {}) {
  return new THREE.MeshStandardMaterial({ color, roughness: rough, metalness: 0.05, ...extra });
}

/* shared fine decorated panel texture (lattice over shadowed interior) */
let _panelTex = null;
function panelTexture() {
  if (_panelTex) return _panelTex;
  _panelTex = makeCanvasTexture(256, (ctx, s) => {
    ctx.fillStyle = '#140d08'; ctx.fillRect(0, 0, s, s);
    ctx.strokeStyle = '#b8932a'; ctx.lineWidth = 3;
    const n = 6, t = s / n;
    for (let i = -n; i < 2 * n; i++) {
      ctx.beginPath(); ctx.moveTo(i * t, 0); ctx.lineTo(i * t + s, s); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(i * t, s); ctx.lineTo(i * t + s, 0); ctx.stroke();
    }
  }, { srgb: true });
  return _panelTex;
}

/* shared painted beam band (lapis / malachite with gold hairlines) */
let _bandTex = null;
function bandTexture() {
  if (_bandTex) return _bandTex;
  _bandTex = makeCanvasTexture(256, (ctx, s) => {
    ctx.fillStyle = '#16325f'; ctx.fillRect(0, 0, s, s);
    const rows = [['#1f6f6b', 0, 0.33], ['#1c3f7a', 0.33, 0.66], ['#2e8f86', 0.66, 1]];
    for (const [c, a, b] of rows) { ctx.fillStyle = c; ctx.fillRect(0, a * s, s, (b - a) * s); }
    ctx.fillStyle = '#c9a227';
    for (const f of [0.33, 0.66]) ctx.fillRect(0, f * s - 1.5, s, 3);
  }, { srgb: true, repeat: [6, 1] });
  return _bandTex;
}

/* neutral-white tint for textured roof tiles only; bare ridges keep SDK gold */
function tintRoof(roofGroup) {
  const mats = [];
  roofGroup.traverse(o => {
    if (o.isMesh && o.material) {
      const m = o.material.clone();
      m.roughness = 0.39; m.metalness = 0.20;
      if (m.map) {
        m.color.set(0xffffff);
        m.emissiveMap = m.map;
        m.emissive = new THREE.Color(0xfff2d0);
        m.emissiveIntensity = 0.48;
      } else {
        m.emissive = new THREE.Color(0x3a2c08);
        m.emissiveIntensity = 0.30;
      }
      o.material = m;
      mats.push(m);
    }
  });
  return mats;
}

/* one reusable colonnaded pavilion.
   w/d: post-grid width/depth, h: eave height, tiers: 1 or 2 roof tiers,
   body: wall color, roofH: roof rise, seed: variation */
export function buildPavilion({ w = 12, d = 8, h = 4.6, tiers = 1, body = C.vermilion, roofH = 2.6, seed = 1 }) {
  const g = new THREE.Group();
  const r = rng(seed);
  const mBody = mat(body, 0.65);
  const mBodyD = mat(C.vermilionDark, 0.7);
  const mGold = mat(C.gold, 0.4, { metalness: 0.6 });
  const mTeal = mat(C.teal, 0.55);
  const mSoffit = mat(C.soffit, 0.9);
  const mPanel = new THREE.MeshStandardMaterial({ map: panelTexture(), roughness: 0.8 });
  const mBand = new THREE.MeshStandardMaterial({ map: bandTexture(), roughness: 0.6 });

  const xL = -w / 2, xR = w / 2, zF = d / 2, zB = -d / 2;
  const colR = 0.26;
  const nBays = Math.max(3, Math.round(w / 2.4));
  const bayX = i => xL + (w * i) / nBays;

  // white stone stair foundation
  const mStone = mat(0xd8d3c6, 0.85);
  const base = new THREE.Mesh(new THREE.BoxGeometry(w + 3.4, 0.55, d + 3.4), mStone);
  base.position.y = 0.275;
  g.add(base);
  const step = new THREE.Mesh(new THREE.BoxGeometry(w + 4.6, 0.28, d + 4.6), mStone);
  step.position.y = 0.14;
  g.add(step);
  // front stair flight: three descending treads from the foundation front
  for (let k = 0; k < 3; k++) {
    const top = 0.12 + (2 - k) * 0.12;
    const tread = new THREE.Mesh(new THREE.BoxGeometry(3.4, top, 0.57), mStone);
    tread.position.set(0, top / 2, d / 2 + 1.7 + 0.285 + k * 0.57);
    g.add(tread);
  }

  // colonnade: front + back + sides
  const colGeo = new THREE.CylinderGeometry(colR, colR * 1.06, 1, 12);
  const plinthGeo = new THREE.CylinderGeometry(colR * 1.5, colR * 1.7, 0.3, 12);
  const cols = [], plinths = [];
  for (let i = 0; i <= nBays; i++) {
    for (const z of [zF, zB]) {
      cols.push({ x: bayX(i), y: 0.55 + h / 2, z, sy: h });
      plinths.push({ x: bayX(i), y: 0.7, z });
    }
  }
  for (const x of [xL, xR]) {
    for (let j = 1; j <= 2; j++) {
      const z = zB + (d * j) / 3;
      cols.push({ x, y: 0.55 + h / 2, z, sy: h });
      plinths.push({ x, y: 0.7, z });
    }
  }
  g.add(instanced(colGeo, mBody, cols));
  g.add(instanced(plinthGeo, mBodyD, plinths));

  // recessed dark walls with panel/door bays
  const wallZ = zF - 1.1;
  const wallH = h - 0.4;
  const wall = new THREE.Mesh(new THREE.BoxGeometry(w + 0.8, wallH, 0.4), mBodyD);
  wall.position.set(0, 0.55 + wallH / 2, wallZ);
  g.add(wall);
  const bayW = w / nBays;
  for (let i = 0; i < nBays; i++) {
    const cx = xL + bayW * (i + 0.5);
    const pw = bayW * 0.72, ph = wallH * 0.78;
    const panel = new THREE.Mesh(new THREE.BoxGeometry(pw, ph, 0.1), mPanel);
    panel.position.set(cx, 0.55 + ph / 2 + 0.25, wallZ + 0.26);
    g.add(panel);
  }
  for (const x of [xL - 0.4, xR + 0.4]) {
    const ew = new THREE.Mesh(new THREE.BoxGeometry(0.8, wallH, d + 0.8), mBody);
    ew.position.set(x, 0.55 + wallH / 2, 0);
    g.add(ew);
  }
  const nw = new THREE.Mesh(new THREE.BoxGeometry(w + 0.8, wallH, 0.4), mBodyD);
  nw.position.set(0, 0.55 + wallH / 2, zB + 1.1);
  g.add(nw);

  // teal-gold bracket belt beneath the roof
  const dgGeo = new THREE.BoxGeometry(0.4, 0.24, 0.4);
  const dgs = [], dgsG = [];
  for (let i = 0; i <= nBays; i++) {
    for (const z of [zF, zB]) {
      dgs.push({ x: bayX(i), y: h + 0.55 - 0.9, z });
      dgsG.push({ x: bayX(i), y: h + 0.55 - 0.62, z, sx: 0.7, sz: 0.7 });
    }
  }
  g.add(instanced(dgGeo, mTeal, dgs));
  g.add(instanced(dgGeo, mGold, dgsG));

  // soffit + painted band + roof tier(s)
  const roofMats = [];
  let y = 0.55 + h;
  for (let t = 0; t < tiers; t++) {
    const shrink = t * 0.22;
    const rw = w + 3.2 - shrink * w, rd = d + 3.2 - shrink * d;
    const soffit = new THREE.Mesh(new THREE.BoxGeometry(rw + 0.6, 0.26, rd + 0.6), mSoffit);
    soffit.position.y = y - 0.13;
    g.add(soffit);
    const band = new THREE.Mesh(new THREE.BoxGeometry(rw - 0.4, 0.42, rd - 0.4), mBand);
    band.position.y = y - 0.5;
    g.add(band);
    const rf = roof(rw, rd, roofH * (1 - t * 0.25));
    rf.position.y = y;
    g.add(rf);
    roofMats.push(...tintRoof(rf));
    // gold finial at ridge tip
    const fin = new THREE.Mesh(new THREE.ConeGeometry(0.16, 0.7, 6), mGold);
    fin.position.y = y + roofH * (1 - t * 0.25) + 0.3;
    g.add(fin);
    y += roofH * (1 - t * 0.25) * 0.55 + 1.1;
  }

  g.userData.roofMats = roofMats;
  g.userData.mBody = mBody;
  g.userData.mBodyD = mBodyD;
  g.userData.mGold = mGold;
  g.userData.mBand = mBand;
  g.userData.mPanel = mPanel;
  return g;
}

/* place the flanking pavilions 弘义阁 / 体仁阁 and small north court halls */
export function buildCourtHalls(atmosphere) {
  const g = new THREE.Group();
  g.name = 'court_halls';
  const applyModes = [];
  const sync = (pav) => {
    const f = () => {
      const m = atmosphere ? atmosphere.mode : 'dusk';
      const e = m === 'night' ? 0.36 : m === 'dusk' ? 0.48 : 0.025;
      for (const mat of pav.userData.roofMats) mat.emissiveIntensity = e;
      pav.userData.mBody.emissive = new THREE.Color(0x8a2a18);
      pav.userData.mBody.emissiveIntensity = m === 'night' ? 0.5 : m === 'dusk' ? 0.4 : 0.05;
      pav.userData.mBodyD.emissive = new THREE.Color(0x4a1810);
      pav.userData.mBodyD.emissiveIntensity = m === 'night' ? 0.45 : m === 'dusk' ? 0.35 : 0.05;
      pav.userData.mGold.emissive = new THREE.Color(0x4a3a10);
      pav.userData.mGold.emissiveIntensity = m === 'night' ? 0.35 : m === 'dusk' ? 0.16 : 0.0;
      pav.userData.mBand.emissiveMap = pav.userData.mBand.map;
      pav.userData.mBand.emissive = new THREE.Color(0xfff2d0);
      pav.userData.mBand.emissiveIntensity = m === 'night' ? 0.2 : m === 'dusk' ? 0.07 : 0.0;
      pav.userData.mPanel.emissive = new THREE.Color(0x2a1a08);
      pav.userData.mPanel.emissiveIntensity = m === 'night' ? 0.22 : m === 'dusk' ? 0.09 : 0.0;
    };
    f();
    if (atmosphere) atmosphere.onModeChange(f);
    applyModes.push(f);
  };

  // facing pavilions at x=±36, z=72
  const hy = buildPavilion({ w: 11, d: 8, h: 4.4, tiers: 1, body: C.vermilion, roofH: 2.5, seed: 41 });
  hy.position.set(-36, 0, 72);
  hy.name = 'hongyi_pavilion';
  const tr = buildPavilion({ w: 11, d: 8, h: 4.4, tiers: 1, body: C.vermilion, roofH: 2.5, seed: 42 });
  tr.position.set(36, 0, 72);
  tr.name = 'tiren_pavilion';
  g.add(hy, tr);
  g.add(contactShadow(-36, 72, 18, 14, 0.145));
  g.add(contactShadow(36, 72, 18, 14, 0.145));
  sync(hy); sync(tr);

  // smaller red + ochre court halls north of the main platform
  const n1 = buildPavilion({ w: 9, d: 7, h: 3.8, tiers: 1, body: C.vermilion, roofH: 2.1, seed: 51 });
  n1.position.set(-16, 0, 34);
  const n2 = buildPavilion({ w: 9, d: 7, h: 3.8, tiers: 1, body: C.ochre, roofH: 2.1, seed: 52 });
  n2.position.set(16, 0, 34);
  const n3 = buildPavilion({ w: 10, d: 7, h: 4.0, tiers: 2, body: C.ochre, roofH: 2.2, seed: 53 });
  n3.position.set(0, 0, 30);
  g.add(n1, n2, n3);
  g.add(contactShadow(-16, 34, 15, 12, 0.145));
  g.add(contactShadow(16, 34, 15, 12, 0.145));
  g.add(contactShadow(0, 30, 16, 12, 0.145));
  sync(n1); sync(n2); sync(n3);

  g.userData.applyMode = () => applyModes.forEach(f => f());
  return g;
}
