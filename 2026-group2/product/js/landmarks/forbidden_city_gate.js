// forbidden_city_gate.js — Gate of Supreme Harmony (taihe_gate) at (0,0,108).
import * as THREE from 'three';
import { roof, rng, makeCanvasTexture, instanced } from '../geo_kit.js';
import { contactShadow } from './forbidden_city_court.js';

const C = {
  vermilion: 0x9e2b20, vermilionDark: 0x7c1f16, crimson: 0x6e1a12,
  gold: 0xc9a227, teal: 0x1f6f6b, soffit: 0x2a1c14, marble: 0xd8d3c6,
};

function mat(color, rough = 0.7, extra = {}) {
  return new THREE.MeshStandardMaterial({ color, roughness: rough, metalness: 0.05, ...extra });
}

let _doorTex = null;
function doorTexture() {
  if (_doorTex) return _doorTex;
  _doorTex = makeCanvasTexture(256, (ctx, s) => {
    ctx.fillStyle = '#5e140d'; ctx.fillRect(0, 0, s, s);
    ctx.strokeStyle = '#3a0c07'; ctx.lineWidth = 4;
    for (let i = 1; i < 4; i++) { ctx.beginPath(); ctx.moveTo(i * s / 4, 0); ctx.lineTo(i * s / 4, s); ctx.stroke(); }
    ctx.fillStyle = '#c9a227';
    for (let r = 0; r < 5; r++) for (let c = 0; c < 4; c++) {
      ctx.beginPath(); ctx.arc(s * (0.125 + c * 0.25), s * (0.12 + r * 0.18), 5, 0, 7); ctx.fill();
    }
  }, { srgb: true });
  return _doorTex;
}

let _bandTex = null;
function bandTexture() {
  if (_bandTex) return _bandTex;
  _bandTex = makeCanvasTexture(256, (ctx, s) => {
    ctx.fillStyle = '#16325f'; ctx.fillRect(0, 0, s, s);
    const rows = [['#1f6f6b', 0, 0.33], ['#1c3f7a', 0.33, 0.66], ['#2e8f86', 0.66, 1]];
    for (const [c, a, b] of rows) { ctx.fillStyle = c; ctx.fillRect(0, a * s, s, (b - a) * s); }
    ctx.fillStyle = '#c9a227';
    for (const f of [0.33, 0.66]) ctx.fillRect(0, f * s - 1.5, s, 3);
  }, { srgb: true, repeat: [8, 1] });
  return _bandTex;
}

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

/* antique bronze guardian sculpture (stylized lion) */
function guardian(x) {
  const g = new THREE.Group();
  const mBronze = mat(0x4a4436, 0.5, { metalness: 0.75, roughness: 0.45 });
  const mStone = mat(C.marble, 0.85);
  const plinth = new THREE.Mesh(new THREE.BoxGeometry(1.5, 0.7, 1.5), mStone);
  plinth.position.y = 0.35;
  g.add(plinth);
  const body = new THREE.Mesh(new THREE.SphereGeometry(0.75, 12, 10), mBronze);
  body.scale.set(1, 0.85, 1.25);
  body.position.y = 1.25;
  g.add(body);
  const head = new THREE.Mesh(new THREE.SphereGeometry(0.42, 10, 8), mBronze);
  head.position.set(0, 1.95, 0.55);
  g.add(head);
  const mane = new THREE.Mesh(new THREE.TorusGeometry(0.4, 0.12, 6, 12), mBronze);
  mane.position.set(0, 1.95, 0.35);
  g.add(mane);
  g.position.set(x, 0, 0);
  g.userData.mBronze = mBronze;
  return g;
}

export function buildTaiheGate(atmosphere) {
  const g = new THREE.Group();
  g.name = 'taihe_gate';
  const W = 22, D = 11, H = 6.4; // body height; total with eaves+finials ~11.8
  const mVerm = mat(C.vermilion, 0.65);
  const mVermD = mat(C.vermilionDark, 0.7);
  const mGold = mat(C.gold, 0.4, { metalness: 0.6 });
  const mTeal = mat(C.teal, 0.55);
  const mSoffit = mat(C.soffit, 0.9);
  const mMarble = mat(C.marble, 0.85);
  const mBand = new THREE.MeshStandardMaterial({ map: bandTexture(), roughness: 0.6 });
  const mDoor = new THREE.MeshStandardMaterial({ map: doorTexture(), roughness: 0.55 });
  mDoor.emissiveMap = mDoor.map;
  mDoor.emissive = new THREE.Color(0xfff2d0);

  // broad white marble terrace + stairs (kept inside the 28-wide gate root)
  const terr = new THREE.Mesh(new THREE.BoxGeometry(33, 0.9, 12), mMarble);
  terr.position.y = 0.45;
  g.add(terr);
  const step1 = new THREE.Mesh(new THREE.BoxGeometry(34, 0.45, 12.6), mMarble);
  step1.position.y = 0.225;
  g.add(step1);
  const stair = new THREE.Mesh(new THREE.BoxGeometry(10, 0.9, 1.2), mMarble);
  stair.position.set(0, 0.45, 6.75);
  g.add(stair);
  const stair2 = new THREE.Mesh(new THREE.BoxGeometry(10, 0.45, 1.2), mMarble);
  stair2.position.set(0, 0.225, 7.95);
  g.add(stair2);

  // recessed crimson doors
  const doorW = 2.6, doorH = 3.6;
  for (let i = -2; i <= 2; i++) {
    const d = new THREE.Mesh(new THREE.BoxGeometry(doorW, doorH, 0.12), mDoor);
    d.position.set(i * 4.4, 0.9 + doorH / 2 + 0.3, D / 2 + 0.1);
    g.add(d);
  }

  // delicate round columns
  const colGeo = new THREE.CylinderGeometry(0.3, 0.34, 1, 12);
  const cols = [];
  for (let i = 0; i <= 6; i++) {
    const x = -W / 2 + (W * i) / 6;
    cols.push({ x, y: 0.9 + H / 2, z: D / 2, sy: H });
    cols.push({ x, y: 0.9 + H / 2, z: -D / 2, sy: H });
  }
  g.add(instanced(colGeo, mVerm, cols));

  // wall body between columns
  const wall = new THREE.Mesh(new THREE.BoxGeometry(W, H - 0.6, 0.5), mVermD);
  wall.position.set(0, 0.9 + (H - 0.6) / 2, D / 2 - 1.2);
  g.add(wall);
  for (const x of [-W / 2 - 0.5, W / 2 + 0.5]) {
    const ew = new THREE.Mesh(new THREE.BoxGeometry(1.0, H, D), mVerm);
    ew.position.set(x, 0.9 + H / 2, 0);
    g.add(ew);
  }
  const nw = new THREE.Mesh(new THREE.BoxGeometry(W, H - 0.6, 0.5), mVermD);
  nw.position.set(0, 0.9 + (H - 0.6) / 2, -D / 2 + 1.2);
  g.add(nw);

  // teal-gold bracket belt
  const dgGeo = new THREE.BoxGeometry(0.42, 0.26, 0.42);
  const dgs = [], dgsG = [];
  for (let i = 0; i <= 6; i++) {
    const x = -W / 2 + (W * i) / 6;
    for (const z of [D / 2, -D / 2]) {
      dgs.push({ x, y: 0.9 + H - 0.9, z });
      dgsG.push({ x, y: 0.9 + H - 0.6, z, sx: 0.7, sz: 0.7 });
    }
  }
  g.add(instanced(dgGeo, mTeal, dgs));
  g.add(instanced(dgGeo, mGold, dgsG));

  // layered eaves: two flowing imperial-tile roof tiers
  const roofMats = [];
  let y = 0.9 + H;
  for (let t = 0; t < 2; t++) {
    const rw = W + 4 - t * 4, rd = D + 4 - t * 2.4;
    const soffit = new THREE.Mesh(new THREE.BoxGeometry(rw - 0.5, 0.28, rd - 0.5), mSoffit);
    soffit.position.y = y - 0.14;
    g.add(soffit);
    const band = new THREE.Mesh(new THREE.BoxGeometry(rw - 0.5, 0.46, rd - 0.5), mBand);
    band.position.y = y - 0.52;
    g.add(band);
    const rf = roof(rw, rd, 2.6 - t * 0.5);
    rf.position.y = y;
    g.add(rf);
    roofMats.push(...tintRoof(rf));
    const fin = new THREE.Mesh(new THREE.ConeGeometry(0.18, 0.8, 6), mGold);
    fin.position.y = y + 2.6 - t * 0.5 + 0.35;
    g.add(fin);
    y += 2.0 + 1.0;
  }

  // pair of bronze guardians flanking the stair
  const gl = guardian(-6.5), gr = guardian(6.5);
  gl.position.z = 6.1;
  gr.position.z = 6.1;
  g.add(gl, gr);

  g.position.set(0, 0, 108);
  g.add(contactShadow(0, 0, 35, 14, 0.032));

  // side galleries connecting to the compound (separate group, outside the gate root)
  const galleries = new THREE.Group();
  galleries.name = 'taihe_gate_galleries';
  for (const sx of [-1, 1]) {
    const gal = new THREE.Mesh(new THREE.BoxGeometry(14, 3.4, 3.2), mVerm);
    gal.position.set(sx * (W / 2 + 7), 0.9 + 1.7 - 0.8, 0);
    galleries.add(gal);
    const gcap = new THREE.Mesh(new THREE.BoxGeometry(14.6, 0.3, 3.8), mGold);
    gcap.position.set(sx * (W / 2 + 7), 0.9 + 3.55 - 0.8, 0);
    galleries.add(gcap);
  }
  galleries.position.set(0, 0, 108);

  const outer = new THREE.Group();
  outer.add(g, galleries);

  const f = () => {
    const m = atmosphere ? atmosphere.mode : 'dusk';
    const e = m === 'night' ? 0.36 : m === 'dusk' ? 0.48 : 0.025;
    for (const rm of roofMats) rm.emissiveIntensity = e;
    mVerm.emissive = new THREE.Color(0x8a2a18);
    mVerm.emissiveIntensity = m === 'night' ? 0.5 : m === 'dusk' ? 0.4 : 0.05;
    mVermD.emissive = new THREE.Color(0x4a1810);
    mVermD.emissiveIntensity = m === 'night' ? 0.45 : m === 'dusk' ? 0.35 : 0.05;
    mGold.emissive = new THREE.Color(0x4a3a10);
    mGold.emissiveIntensity = m === 'night' ? 0.35 : m === 'dusk' ? 0.16 : 0.0;
    mBand.emissiveMap = mBand.map;
    mBand.emissive = new THREE.Color(0xfff2d0);
    mBand.emissiveIntensity = m === 'night' ? 0.2 : m === 'dusk' ? 0.07 : 0.0;
    mDoor.emissiveIntensity = m === 'night' ? 0.2 : m === 'dusk' ? 0.07 : 0.0;
    gl.userData.mBronze.emissive = new THREE.Color(0x1a160c);
    gl.userData.mBronze.emissiveIntensity = m === 'night' ? 0.2 : 0.0;
    gr.userData.mBronze.emissive = new THREE.Color(0x1a160c);
    gr.userData.mBronze.emissiveIntensity = m === 'night' ? 0.2 : 0.0;
  };
  f();
  if (atmosphere) atmosphere.onModeChange(f);
  g.userData.applyMode = f;
  return outer;
}
