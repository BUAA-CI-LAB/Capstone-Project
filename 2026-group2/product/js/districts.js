// districts.js — per-district natural settings + visibility controller.
import * as THREE from 'three';
import { rng, instanced, marblePavingTexture, makeCanvasTexture, roof } from './geo_kit.js';
import { buildGrove, hillHeight } from './grove.js';
import { leafCanopy } from './leaf_kit.js';
import { createSwifts } from './swifts.js';

const C = h => new THREE.Color(h);

/* ---------- shared tree generator (elongated soft canopies, dark trunks) ---------- */
function treeBelt(group, opts) {
  const { seed, count, x0, x1, z0, z1, hMin = 4, hMax = 8, avoid = null } = opts;
  const r = rng(seed);
  const trunkT = [], canopyT = [];
  const trunkMat = new THREE.MeshStandardMaterial({ color: 0x2e241c, roughness: 0.95 });
  const trunkGeo = new THREE.CylinderGeometry(0.14, 0.22, 1, 5);
  trunkGeo.translate(0, 0.5, 0);
  for (let i = 0; i < count; i++) {
    let x, z, tries = 0;
    do {
      x = x0 + r() * (x1 - x0);
      z = z0 + r() * (z1 - z0);
      tries++;
    } while (avoid && avoid(x, z) && tries < 24);
    if (avoid && avoid(x, z)) continue;
    const h = hMin + r() * (hMax - hMin);
    const cypress = r() < 0.45;
    trunkT.push({ x, y: 0, z, sy: h * 0.55, ry: r() * Math.PI });
    canopyT.push({
      x, y: h * 0.45, z,
      w: cypress ? 1.6 : 3.4, h: cypress ? h * 0.6 : h * 0.62,
      ry: r() * Math.PI,
      color: C(cypress ? 0x8fb57e : 0xa3c08a).multiplyScalar(0.85 + r() * 0.35),
    });
  }
  group.add(instanced(trunkGeo, trunkMat, trunkT));
  group.add(leafCanopy(canopyT));
}

/* ---------- palace_setting ---------- */
function buildPalaceSetting(scene) {
  const g = new THREE.Group();
  g.name = 'palace_setting';
  const r = rng(11);
  // broad low ground, moss + warm grey with organic variation
  const groundTex = makeCanvasTexture(512, (ctx, s) => {
    const rr = rng(77);
    ctx.fillStyle = '#5c6249';
    ctx.fillRect(0, 0, s, s);
    for (let i = 0; i < 2600; i++) {
      const v = 0.8 + rr() * 0.45;
      ctx.fillStyle = `rgba(${Math.floor(88 * v)},${Math.floor(98 * v)},${Math.floor(70 * v)},0.5)`;
      const rad = 2 + rr() * 14;
      ctx.beginPath();
      ctx.ellipse(rr() * s, rr() * s, rad, rad * (0.5 + rr()), rr() * 3.14, 0, 6.283);
      ctx.fill();
    }
  }, { repeat: [26, 26], anisotropy: 4 });
  const ground = new THREE.Mesh(
    new THREE.PlaneGeometry(3100, 3100),
    new THREE.MeshStandardMaterial({ map: groundTex, roughness: 1 }),
  );
  ground.rotation.x = -Math.PI / 2;
  ground.receiveShadow = true;
  g.add(ground);
  // stone apron under the compound
  const apron = new THREE.Mesh(
    new THREE.BoxGeometry(106, 0.03, 108),
    new THREE.MeshStandardMaterial({ map: marblePavingTexture(3), roughness: 0.85 }),
  );
  apron.position.set(0, 0.015, 77);
  apron.receiveShadow = true;
  g.add(apron);
  // open approach path from the south
  const path = new THREE.Mesh(
    new THREE.BoxGeometry(14, 0.02, 60),
    new THREE.MeshStandardMaterial({ map: marblePavingTexture(9), roughness: 0.9 }),
  );
  path.position.set(0, 0.012, 166);
  path.receiveShadow = true;
  g.add(path);
  // moat: blue-green water just outside E/W/N walls with stone banks
  const waterMat = new THREE.MeshStandardMaterial({ color: 0x4a7d70, roughness: 0.15, metalness: 0.3 });
  const bankMat = new THREE.MeshStandardMaterial({ color: 0x9a9484, roughness: 0.9 });
  const water = (w, d, x, z) => {
    const m = new THREE.Mesh(new THREE.BoxGeometry(w, 0.14, d), waterMat);
    m.position.set(x, 0.03, z);
    g.add(m);
  };
  const bank = (w, d, x, z) => {
    const m = new THREE.Mesh(new THREE.BoxGeometry(w, 0.22, d), bankMat);
    m.position.set(x, 0.06, z);
    m.receiveShadow = true;
    g.add(m);
  };
  water(112, 5, 0, -21); bank(118, 1.4, 0, -24.2); bank(118, 1.4, 0, -17.8);
  water(5, 112, -55, 55); bank(1.4, 118, -58.2, 55);
  water(5, 112, 55, 55); bank(1.4, 118, 58.2, 55);
  // dense forest canopy: main belt + flanking bands + thick wall-back rows
  const avoid = (x, z) => Math.abs(x) < 62 && z > 15 && z < 138;
  const wallBack = (x, z) =>
    (Math.abs(x) < 60 && z < -14 && z > -30) || // behind N wall, beyond moat
    (Math.abs(x) > 60 && Math.abs(x) < 78 && z > -10 && z < 120); // behind E/W walls
  const grove = buildGrove(21, [
    { x0: -210, x1: 210, z0: -175, z1: 14, spacing: 7.5, opts: { dense: 1 } },
    { x0: 65, x1: 210, z0: 12, z1: 200, spacing: 7.5, opts: { dense: 0.95 } },
    { x0: -210, x1: -65, z0: 12, z1: 200, spacing: 7.5, opts: { dense: 0.95 } },
  ], hillHeight, avoid);
  g.add(grove);
  treeBelt(g, { seed: 21, count: 520, x0: -170, x1: 170, z0: -120, z1: 200, avoid });
  // receding low courtyard roofs, slate gray, beyond the belts
  const roofMat = new THREE.MeshStandardMaterial({ color: 0x4a5058, roughness: 0.9 });
  const roofT = [];
  for (let i = 0; i < 60; i++) {
    const side = r();
    let x, z;
    if (side < 0.4) { x = -160 + r() * 320; z = -110 + r() * 60; }
    else if (side < 0.7) { x = -160 + r() * 320; z = 190 + r() * 70; }
    else { x = (r() < 0.5 ? -1 : 1) * (120 + r() * 60); z = -60 + r() * 220; }
    roofT.push({ x, y: 0.6, z, sx: 6 + r() * 8, sy: 1.6 + r() * 1.4, sz: 5 + r() * 6, ry: (r() - 0.5) * 0.4 });
  }
  const roofGeo = new THREE.ConeGeometry(1, 1, 4);
  roofGeo.rotateY(Math.PI / 4);
  roofGeo.translate(0, 0.5, 0);
  g.add(instanced(roofGeo, roofMat, roofT));
  // wooded rise to the north with a small pavilion at the crest
  const rise = new THREE.Mesh(
    new THREE.SphereGeometry(46, 24, 12, 0, Math.PI * 2, 0, Math.PI / 2),
    new THREE.MeshStandardMaterial({ color: 0x33422f, roughness: 1 }),
  );
  rise.scale.set(1.6, 0.24, 1);
  rise.position.set(0, -0.5, -35);
  rise.receiveShadow = true;
  g.add(rise);
  // canopy following the hill's upper surface, keeping the summit pavilion clear
  const hillAvoid = (x, z) => {
    const dx = x / 1.6, dz = z + 35;
    return (dx * dx + dz * dz) < 12 * 12; // keep summit + pavilion visible
  };
  const hillGrove = buildGrove(55, [
    { x0: -75, x1: 75, z0: -85, z1: 15, spacing: 6, opts: { dense: 1.1, yMin: 2.5, yMax: 5 } },
  ], hillHeight, hillAvoid);
  g.add(hillGrove);
  treeBelt(g, { seed: 33, count: 90, x0: -60, x1: 60, z0: -62, z1: -10, hMin: 3, hMax: 6 });
  const pav = new THREE.Group();
  const pavBase = new THREE.Mesh(new THREE.BoxGeometry(5, 1.4, 5), new THREE.MeshStandardMaterial({ color: 0x7a6a55, roughness: 0.9 }));
  pavBase.position.y = 0.7;
  const pavHall = new THREE.Mesh(new THREE.BoxGeometry(7, 7, 7), new THREE.MeshStandardMaterial({ color: 0x8a2f22, roughness: 0.85 }));
  pavHall.position.y = 1.4 + 3.5;
  const pavRoof = roof(12, 11, 3.1);
  pavRoof.position.y = 1.4 + 7;
  pav.add(pavBase, pavHall, pavRoof);
  pav.position.set(0, 10.2, -35);
  pav.traverse(o => { o.castShadow = true; });
  g.add(pav);
  scene.add(g);
  return g;
}

/* ---------- park_setting ---------- */
function buildParkSetting(scene) {
  const g = new THREE.Group();
  g.name = 'park_setting';
  const field = new THREE.Mesh(
    new THREE.PlaneGeometry(3100, 3100),
    new THREE.MeshStandardMaterial({ color: 0x55684a, roughness: 1 }),
  );
  field.rotation.x = -Math.PI / 2;
  field.receiveShadow = true;
  g.add(field);
  // dense canopy bands around the venue plot; inside kept completely clear
  const avoid = (x, z) =>
    (x > -142 && x < -19 && z > -116 && z < -2) || // 10m margin around plot
    (z > -12 && z < 40); // clear the future Olympic camera corridor
  const parkGrove = buildGrove(41, [
    { x0: -280, x1: 135, z0: -260, z1: -119, spacing: 8, opts: { dense: 1 } },
    { x0: -280, x1: -146, z0: -119, z1: 70, spacing: 8, opts: { dense: 0.95 } },
    { x0: -15, x1: 135, z0: -119, z1: 70, spacing: 8, opts: { dense: 0.95 } },
  ], () => 0, avoid);
  g.add(parkGrove);
  treeBelt(g, { seed: 41, count: 160, x0: -260, x1: 120, z0: -260, z1: 120, hMin: 3.5, hMax: 7, avoid });
  scene.add(g);
  return g;
}

/* ---------- visibility controller ---------- */
const BANDS = [
  { from: 0, to: 0.40, roots: ['forbidden_city'], setting: 'palace_setting' },
  { from: 0.40, to: 0.69, roots: ['cbd'], setting: 'urban_base' },
  { from: 0.69, to: 0.925, roots: ['olympic'], setting: 'park_setting' },
  { from: 0.925, to: 1.0001, roots: ['cbd'], setting: 'urban_base' },
];

export function createDistricts(scene, landmarks, atmosphere) {
  const palace = buildPalaceSetting(scene);
  const park = buildParkSetting(scene);
  const settings = { palace_setting: palace, park_setting: park };
  const urban = scene.getObjectByName('urban_base');
  const swifts = createSwifts(palace);
  let lastKey = null;
  function apply(p) {
    const band = BANDS.find(b => p >= b.from && p < b.to) || BANDS[BANDS.length - 1];
    const key = band.setting;
    for (const [name, grp] of Object.entries(settings)) grp.visible = name === key;
    if (urban) urban.visible = key === 'urban_base';
    for (const id in landmarks) landmarks[id].visible = band.roots.includes(id);
    if (key !== lastKey) {
      lastKey = key;
      atmosphere.bakeShadows();
    }
    swifts.apply(p, atmosphere.mode);
  }
  apply(0); // first frame correct before the loop
  return { apply };
}
