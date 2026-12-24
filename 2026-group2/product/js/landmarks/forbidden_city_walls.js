// forbidden_city_walls.js — vermilion walls, bastions, corner towers, cypresses.
import * as THREE from 'three';
import { rng, makeCanvasTexture, instanced, roof } from '../geo_kit.js';
import { contactShadow } from './forbidden_city_court.js';
import { leafCanopy } from '../leaf_kit.js';

const C = {
  vermilion: 0x9e2b20, vermilionDark: 0x7c1f16,
  gold: 0xc9a227, brick: 0x8a8578, stone: 0xb7b1a2,
};

function mat(color, rough = 0.7, extra = {}) {
  return new THREE.MeshStandardMaterial({ color, roughness: rough, metalness: 0.05, ...extra });
}

/* grey brick battered foundation with weathering near foot */
function brickTexture() {
  const r = rng(77);
  return makeCanvasTexture(256, (ctx, s) => {
    ctx.fillStyle = '#8a8578'; ctx.fillRect(0, 0, s, s);
    const bh = 14;
    for (let y = 0; y < s; y += bh) {
      const off = (y / bh) % 2 ? bh / 2 : 0;
      for (let x = -bh; x < s; x += 28) {
        const v = 118 + Math.floor(r() * 30);
        ctx.fillStyle = `rgb(${v},${v - 3},${v - 10})`;
        ctx.fillRect(x + off + 1, y + 1, 26, bh - 2);
      }
    }
    // weathering near foot (bottom of texture)
    const grad = ctx.createLinearGradient(0, s * 0.55, 0, s);
    grad.addColorStop(0, 'rgba(40,44,40,0)');
    grad.addColorStop(1, 'rgba(40,44,40,0.5)');
    ctx.fillStyle = grad; ctx.fillRect(0, 0, s, s);
  }, { srgb: true, repeat: [8, 1] });
}

/* one wall segment: brick base + vermilion body + gold tile cap */
function wallSegment(len, axis) {
  const g = new THREE.Group();
  const mBrick = new THREE.MeshStandardMaterial({ map: brickTexture(), roughness: 0.95 });
  const mVerm = mat(C.vermilion, 0.7);
  const mGold = mat(C.gold, 0.4, { metalness: 0.5 });
  const base = new THREE.Mesh(new THREE.BoxGeometry(axis === 'x' ? len : 2.6, 2.2, axis === 'x' ? 2.6 : len), mBrick);
  base.position.y = 1.1;
  g.add(base);
  const body = new THREE.Mesh(new THREE.BoxGeometry(axis === 'x' ? len : 2.0, 4.6, axis === 'x' ? 2.0 : len), mVerm);
  body.position.y = 2.2 + 2.3;
  g.add(body);
  const cap = new THREE.Mesh(new THREE.BoxGeometry(axis === 'x' ? len + 0.5 : 2.6, 0.28, axis === 'x' ? 2.6 : len + 0.5), mGold);
  cap.position.y = 2.2 + 4.6 + 0.14;
  g.add(cap);
  g.userData.mVerm = mVerm;
  return g;
}

/* intricate double-eaved corner tower with cross wings and gold finials */
function cornerTower() {
  const g = new THREE.Group();
  const mVerm = mat(C.vermilion, 0.65);
  const mVermD = mat(C.vermilionDark, 0.7);
  const mGold = mat(C.gold, 0.4, { metalness: 0.6 });
  const mStone = mat(C.stone, 0.85);
  const mSoffit = mat(0x2a1c14, 0.9);

  // stone base
  const base = new THREE.Mesh(new THREE.BoxGeometry(7, 1.0, 7), mStone);
  base.position.y = 0.5;
  g.add(base);
  // main body with cross wings
  const body = new THREE.Mesh(new THREE.BoxGeometry(4.4, 3.4, 4.4), mVerm);
  body.position.y = 1.0 + 1.7;
  g.add(body);
  for (const [dx, dz, ry] of [[3.4, 0, 0], [-3.4, 0, 0], [0, 3.4, Math.PI / 2], [0, -3.4, Math.PI / 2]]) {
    const wing = new THREE.Mesh(new THREE.BoxGeometry(2.6, 2.6, 1.6), mVermD);
    wing.position.set(dx, 1.0 + 1.3, dz);
    wing.rotation.y = ry;
    g.add(wing);
  }
  // lower eave + SDK curved-hip roof 10.6 x 10.6, rise 1.75 from y=4.52
  const soffit = new THREE.Mesh(new THREE.BoxGeometry(9.4, 0.24, 9.4), mSoffit);
  soffit.position.y = 4.4;
  g.add(soffit);
  const roofL = roof(10.6, 10.6, 1.75);
  roofL.position.y = 4.52;
  g.add(roofL);
  // upper drum + double eave
  const drum = new THREE.Mesh(new THREE.BoxGeometry(2.8, 1.6, 2.8), mVerm);
  drum.position.y = 6.2;
  g.add(drum);
  const soffit2 = new THREE.Mesh(new THREE.BoxGeometry(5.6, 0.2, 5.6), mSoffit);
  soffit2.position.y = 7.0;
  g.add(soffit2);
  // upper SDK roof 6.4 x 6, rise 2.1 from y=7.10
  const roofU = roof(6.4, 6, 2.1);
  roofU.position.y = 7.10;
  g.add(roofU);
  g.userData.mVerm = mVerm;
  g.userData.mGold = mGold;
  return g;
}

/* small square bastion with gold cap */
function bastion() {
  const g = new THREE.Group();
  const mBrick = new THREE.MeshStandardMaterial({ map: brickTexture(), roughness: 0.95 });
  const mVerm = mat(C.vermilion, 0.7);
  const mGold = mat(C.gold, 0.4, { metalness: 0.5 });
  const base = new THREE.Mesh(new THREE.BoxGeometry(4.4, 2.4, 4.4), mBrick);
  base.position.y = 1.2;
  g.add(base);
  const body = new THREE.Mesh(new THREE.BoxGeometry(3.6, 4.4, 3.6), mVerm);
  body.position.y = 2.4 + 2.2;
  g.add(body);
  const cap = new THREE.Mesh(new THREE.BoxGeometry(4.2, 0.3, 4.2), mGold);
  cap.position.y = 2.4 + 4.4 + 0.15;
  g.add(cap);
  g.userData.mVerm = mVerm;
  return g;
}

/* narrow upright cypresses: tapered trunks + leaf-textured crowns */
function cypressCluster(x, z, n = 5, spread = 3.2) {
  const g = new THREE.Group();
  const r = rng(Math.floor(x * 7 + z * 13));
  const mTrunk = new THREE.MeshStandardMaterial({ color: 0x4a3a28, roughness: 0.95 });
  const trunkGeo = new THREE.CylinderGeometry(0.05, 0.16, 1, 5);
  trunkGeo.translate(0, 0.5, 0);
  const trs = [], crowns = [];
  const cCol = new THREE.Color();
  for (let i = 0; i < n; i++) {
    const a = r() * Math.PI * 2, d = r() * spread;
    const s = 0.7 + r() * 0.7;
    const cx = x + Math.cos(a) * d, cz = z + Math.sin(a) * d;
    const h = 4.2 * s, w = 1.8 * s * (0.85 + r() * 0.3);
    trs.push({ x: cx, y: 0, z: cz, sy: s, sx: s, sz: s });
    crowns.push({ x: cx, y: 0.6 * s, z: cz, w, h: h - 0.6 * s, ry: r() * Math.PI,
      color: cCol.setHex(0x98bd83).lerp(new THREE.Color(0x6f8f5a), r() * 0.6).clone() });
  }
  g.add(instanced(trunkGeo, mTrunk, trs));
  g.add(leafCanopy(crowns, { castShadow: true }));
  g.add(contactShadow(x, z, spread * 2.6, spread * 2.6, 0.034));
  g.userData.mLeaf = mTrunk;
  return g;
}

export function buildWalls(atmosphere) {
  const g = new THREE.Group();
  g.name = 'walls';
  const syncs = [];
  const sync = (o) => {
    const f = () => {
      const m = atmosphere ? atmosphere.mode : 'dusk';
      if (o.userData.mVerm) {
        o.userData.mVerm.emissive = new THREE.Color(0x8a2a18);
        o.userData.mVerm.emissiveIntensity = m === 'night' ? 0.45 : m === 'dusk' ? 0.35 : 0.04;
      }
      if (o.userData.mGold) {
        o.userData.mGold.emissive = new THREE.Color(0x4a3a10);
        o.userData.mGold.emissiveIntensity = m === 'night' ? 0.3 : m === 'dusk' ? 0.14 : 0.0;
      }
      if (o.userData.mLeaf) {
        o.userData.mLeaf.emissive = new THREE.Color(0x0a1408);
        o.userData.mLeaf.emissiveIntensity = m === 'night' ? 0.12 : 0.0;
      }
    };
    f();
    if (atmosphere) atmosphere.onModeChange(f);
    syncs.push(f);
  };

  const X = 48, ZS = 28, ZN = 126;
  const mStonePier = mat(C.stone, 0.85);
  const GATE = 40; // wide southern opening for five bridges
  // south wall (z=126): two half segments flanking the central opening
  const sL = wallSegment((X - GATE / 2), 'x'); sL.position.set(-(GATE / 2 + (X - GATE / 2) / 2), 0, ZN);
  const sR = wallSegment((X - GATE / 2), 'x'); sR.position.set(GATE / 2 + (X - GATE / 2) / 2, 0, ZN);
  const nW = wallSegment(2 * X, 'x'); nW.position.set(0, 0, ZS);
  const wW = wallSegment(ZN - ZS, 'z'); wW.position.set(-X, 0, (ZS + ZN) / 2);
  const eW = wallSegment(ZN - ZS, 'z'); eW.position.set(X, 0, (ZS + ZN) / 2);
  g.add(sL, sR, nW, wW, eW);
  [sL, sR, nW, wW, eW].forEach(sync);

  // four bastions interrupting the walls
  const bast = [
    [0, ZS], [-24, ZN], [24, ZN],
  ];
  for (const [x, z] of bast) {
    const b = bastion();
    b.position.set(x, 0, z);
    g.add(b);
    sync(b);
  }

  // four double-eaved corner towers at wall corners
  for (const [x, z] of [[-X, ZS], [X, ZS], [-X, ZN], [X, ZN]]) {
    const t = cornerTower();
    t.position.set(x, 6.9, z);
    // solid 7x7 pier from grade up to the raised tower base
    const pier = new THREE.Mesh(new THREE.BoxGeometry(7, 6.9, 7), mStonePier);
    pier.position.set(x, 3.45, z);
    g.add(pier);
    g.add(t);
    sync(t);
  }

  // cypress clusters around edges and beyond walls, not in central plaza
  const spots = [
    [-40, 40, 5], [40, 40, 5], [-40, 100, 5], [40, 100, 5],
    [-56, 36, 6], [56, 36, 6], [-56, 118, 6], [56, 118, 6],
    [-20, 134, 5], [20, 134, 5],
    [-30, 20, 4], [30, 20, 4],
  ];
  for (const [x, z, n] of spots) {
    const c = cypressCluster(x, z, n);
    g.add(c);
    sync(c);
  }

  g.userData.applyMode = () => syncs.forEach(f => f());
  return g;
}
