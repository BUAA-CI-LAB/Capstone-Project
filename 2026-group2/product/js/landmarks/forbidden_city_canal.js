// forbidden_city_canal.js — Golden Water canal + five marble bridges.
import * as THREE from 'three';
import { bridge, rng, makeCanvasTexture, instanced } from '../geo_kit.js';

const C = { marble: 0xd8d3c6, marbleDark: 0xb7b1a2, water: 0x14283a };

function mat(color, rough = 0.7, extra = {}) {
  return new THREE.MeshStandardMaterial({ color, roughness: rough, metalness: 0.05, ...extra });
}

/* dark rippled water with reflected sky tint */
function waterTexture() {
  const r = rng(101);
  return makeCanvasTexture(256, (ctx, s) => {
    ctx.fillStyle = '#14283a'; ctx.fillRect(0, 0, s, s);
    for (let i = 0; i < 260; i++) {
      const v = 24 + Math.floor(r() * 30);
      ctx.strokeStyle = `rgba(${v + 20},${v + 40},${v + 60},0.5)`;
      ctx.lineWidth = 1 + r() * 1.5;
      const y = r() * s, x = r() * s, w = 10 + r() * 40;
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.quadraticCurveTo(x + w / 2, y + (r() - 0.5) * 6, x + w, y);
      ctx.stroke();
    }
  }, { srgb: true, repeat: [6, 1] });
}

/* fine baluster + post along a bank line */
function balustrade(x0, x1, z, y) {
  const g = new THREE.Group();
  const mMarble = mat(C.marble, 0.8);
  const mPost = mat(C.marbleDark, 0.8);
  const rail = new THREE.Mesh(new THREE.BoxGeometry(x1 - x0, 0.1, 0.16), mMarble);
  rail.position.set((x0 + x1) / 2, y + 0.55, z);
  g.add(rail);
  const balGeo = new THREE.CylinderGeometry(0.05, 0.07, 0.5, 6);
  const postGeo = new THREE.CylinderGeometry(0.09, 0.11, 0.62, 8);
  const bals = [], posts = [];
  for (let x = x0; x <= x1 + 0.01; x += 0.9) bals.push({ x, y: y + 0.28, z });
  for (let x = x0; x <= x1 + 0.01; x += 3.6) posts.push({ x, y: y + 0.31, z });
  g.add(instanced(balGeo, mMarble, bals));
  g.add(instanced(postGeo, mMarble, posts));
  return g;
}

export function buildGoldenWater(atmosphere) {
  const g = new THREE.Group();
  g.name = 'golden_water';
  const ZC = 119; // canal centerline
  const mMarble = mat(C.marble, 0.8);
  const mMarbleD = mat(C.marbleDark, 0.85);

  // curved banks: two narrow raised marble strips, top at y=.16 (above water .06)
  const bankGeo = new THREE.BoxGeometry(96, 0.16, 1.0);
  const bankN = new THREE.Mesh(bankGeo, mMarble);
  bankN.position.set(0, 0.08, ZC + 3.25);
  const bankS = new THREE.Mesh(bankGeo, mMarble);
  bankS.position.set(0, 0.08, ZC - 3.25);
  g.add(bankN, bankS);
  // curved coping stones along the waterline
  const copGeo = new THREE.BoxGeometry(96, 0.1, 0.5);
  const copN = new THREE.Mesh(copGeo, mMarbleD);
  copN.position.set(0, 0.17, ZC + 2.8);
  const copS = new THREE.Mesh(copGeo, mMarbleD);
  copS.position.set(0, 0.17, ZC - 2.8);
  g.add(copN, copS);

  // water: blue-jade rippled, top at y=.06 (above plaza .02, below banks .16)
  const mWater = new THREE.MeshStandardMaterial({
    map: waterTexture(), color: 0x9fd8c8, roughness: 0.15, metalness: 0.55,
    emissive: new THREE.Color(0x0a2a24), emissiveIntensity: 0.25,
  });
  const water = new THREE.Mesh(new THREE.PlaneGeometry(96, 5.7), mWater);
  water.rotation.x = -Math.PI / 2;
  water.position.set(0, 0.06, ZC);
  g.add(water);

  // bank balustrades split into segments so they never cross a bridge
  const bxs = [0, -7.3, 7.3, -14.6, 14.6];
  const segs = [];
  let prev = -48;
  for (const x of [...bxs].sort((a, b) => a - b)) {
    segs.push([prev, x - 1.9]);
    prev = x + 1.9;
  }
  segs.push([prev, 48]);
  for (const [a, b] of segs) {
    g.add(balustrade(a, b, ZC + 3.1, 0.16));
    g.add(balustrade(a, b, ZC - 3.1, 0.16));
  }

  // five white marble bridges, along Z, length ~8.8, shallow rise ~.95
  const bridges = new THREE.Group();
  bridges.name = 'golden_bridges';
  const xs = [0, -7.3, 7.3, -14.6, 14.6];
  for (const x of xs) {
    const central = x === 0;
    const b = bridge(central ? 3.4 : 2.6, 8.8, 0.95);
    b.position.set(x, 0.16, ZC);
    b.traverse(o => {
      if (o.isMesh && o.material) {
        const m = o.material.clone();
        m.color.set(central ? 0xe4dfd2 : 0xd8d3c6);
        m.roughness = 0.75;
        o.material = m;
      }
    });
    bridges.add(b);
    // ornate extra finial posts on the central bridge
    if (central) {
      const mGold = mat(0xc9a227, 0.4, { metalness: 0.6 });
      const finGeo = new THREE.ConeGeometry(0.12, 0.6, 6);
      const fins = [
        { x: x - 1.4, y: 1.35, z: ZC - 4.4 }, { x: x + 1.4, y: 1.35, z: ZC - 4.4 },
        { x: x - 1.4, y: 1.35, z: ZC + 4.4 }, { x: x + 1.4, y: 1.35, z: ZC + 4.4 },
      ];
      bridges.add(instanced(finGeo, mGold, fins));
    }
  }
  g.add(bridges);

  const f = () => {
    const m = atmosphere ? atmosphere.mode : 'dusk';
    mWater.emissiveIntensity = m === 'night' ? 0.4 : m === 'dusk' ? 0.3 : 0.12;
  };
  f();
  if (atmosphere) atmosphere.onModeChange(f);
  g.userData.applyMode = f;
  return g;
}
