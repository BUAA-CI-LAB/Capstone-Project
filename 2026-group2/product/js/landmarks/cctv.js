// cctv.js — CCTV Headquarters: the closed silver loop (M3a).
// Four prism volumes (two slanted legs, front overhang, folded return)
// joined into one continuous circuit, plus L-shaped podium and forecourt.
import * as THREE from 'three';
import { prism } from 'arch_sdk';
import { makeTree, contactShadow, lightPool } from './street.js';

const SEED = 7;

// [minX, maxX, minZ, maxZ, elevation | [NW,NE,SE,SW]]
const VOLUMES = [
  { lower: [-16.5, -5.5, 3.7, 13.7, 0], upper: [-13.3, -2.3, 0.5, 10.5, 32], pitch: 5.4 }, // west leg
  { lower: [6.5, 16.5, -14.2, -4.2, 0], upper: [3.3, 13.3, -11, -1, 32], pitch: 5.4 },     // east leg
  { lower: [-13.3, 13.3, 0.5, 10.5, 32], upper: [-11.8, 12.3, -0.5, 9.5, [47, 44, 44, 47]], pitch: 3.5 }, // front overhang
  { lower: [3.3, 13.3, -11, 0.5, 32], upper: [2.3, 12.3, -10, -0.5, [40.245, 39, 44, 45.245]], pitch: 3.5 }, // folded return
];

function buildPodium() {
  const g = new THREE.Group();
  g.name = 'cctv_podium';
  const mat = new THREE.MeshStandardMaterial({ color: 0x9a9a94, roughness: 0.85, metalness: 0.05 });
  const box = (w, h, d, x, y, z, m = mat) => {
    const b = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), m);
    b.position.set(x, y, z);
    b.castShadow = b.receiveShadow = true;
    return b;
  };
  // L-shape: rear (west) arm + west arm, max height 5
  g.add(box(34, 5, 8, -1, 2.5, -10.5));   // rear arm along X
  g.add(box(8, 5, 24, -14, 2.5, 1.5));    // west arm along Z
  // horizontal ribbon of lobby glazing on the front (east-facing) side
  const lobby = new THREE.MeshStandardMaterial({
    color: 0x2a3a46, roughness: 0.15, metalness: 0.5,
    emissive: 0xffb877, emissiveIntensity: 0.0,
  });
  g.add(box(26, 2.6, 0.35, -1, 1.5, -6.35, lobby));
  // slim mullions across the ribbon
  const mull = new THREE.MeshStandardMaterial({ color: 0x55585c, metalness: 0.7, roughness: 0.4 });
  for (let i = 0; i < 13; i++) {
    g.add(box(0.12, 2.6, 0.4, -13.5 + i * 2.25, 1.5, -6.35, mull));
  }
  // shaded entrance canopy over the central bay
  const canopy = box(9, 0.22, 2.6, 4, 3.1, -5.4,
    new THREE.MeshStandardMaterial({ color: 0x3c3e40, metalness: 0.6, roughness: 0.5 }));
  g.add(canopy);
  // metal posts
  const postGeo = new THREE.CylinderGeometry(0.08, 0.08, 3.1, 6);
  const postMat = new THREE.MeshStandardMaterial({ color: 0x6a6e72, metalness: 0.8, roughness: 0.35 });
  for (const px of [0.2, 7.8]) {
    const p = new THREE.Mesh(postGeo, postMat);
    p.position.set(px, 1.55, -4.3);
    p.castShadow = true;
    g.add(p);
  }
  // warm indoor light plane just behind the glazing
  const warm = new THREE.MeshBasicMaterial({ color: 0xffc887, transparent: true, opacity: 0.0 });
  const warmPlane = new THREE.Mesh(new THREE.PlaneGeometry(25, 2.2), warm);
  warmPlane.position.set(-1, 1.5, -6.55);
  warmPlane.rotation.y = Math.PI;
  g.add(warmPlane);
  g.userData.lobby = lobby;
  g.userData.warm = warm;
  // subdued dark blue glass ribbon wrapping the exposed west-arm end
  const endGlass = new THREE.MeshStandardMaterial({
    color: 0x1e2c38, roughness: 0.2, metalness: 0.5,
    emissive: 0x88aacc, emissiveIntensity: 0.0,
  });
  g.add(box(8.05, 4.55, 0.25, -14, 2.6, 13.77, endGlass));
  for (let i = 0; i < 6; i++) {
    g.add(box(0.09, 4.6, 0.1, -17.9 + i * 1.56, 2.6, 13.93, mull));
  }
  g.userData.endGlass = endGlass;
  // garden roofs
  const garden = new THREE.MeshStandardMaterial({ color: 0x5d7a4a, roughness: 1 });
  g.add(box(32, 0.5, 6, -1, 5.25, -10.5, garden));
  g.add(box(6, 0.5, 22, -14, 5.25, 1.5, garden));
  return g;
}

function buildForecourt() {
  const g = new THREE.Group();
  g.name = 'cctv_forecourt';
  const plaza = new THREE.Mesh(
    new THREE.BoxGeometry(35, 0.3, 16),
    new THREE.MeshStandardMaterial({ color: 0x8d8a82, roughness: 0.95 })
  );
  plaza.position.set(0, 0.15, 8);
  plaza.receiveShadow = true;
  g.add(plaza);
  // planted terraces: two narrow strips along the sides
  const soil = new THREE.MeshStandardMaterial({ color: 0x4c6a3c, roughness: 1 });
  const edge = new THREE.MeshStandardMaterial({ color: 0x7d7a72, roughness: 0.9 });
  const terraces = [
    [-15, 5, 4, 5], [-15, 12, 4, 5], [15, 5, 4, 5], [15, 12, 4, 5],
  ];
  for (const [x, z, w, d] of terraces) {
    const t = new THREE.Mesh(new THREE.BoxGeometry(w, 1.2, d), edge);
    t.position.set(x, 0.6, z);
    t.castShadow = t.receiveShadow = true;
    const s = new THREE.Mesh(new THREE.BoxGeometry(w - 0.8, 0.4, d - 0.8), soil);
    s.position.set(x, 1.3, z);
    g.add(t, s);
  }
  // four small trees on the entrance terraces (shared leaf helper)
  for (const [x, z] of [[-15, 5], [-15, 12], [15, 5], [15, 12]]) {
    g.add(makeTree(x, 1.5, z, 1.5));
  }
  return g;
}

export function buildCCTV(atmosphere) {
  const g = new THREE.Group();
  g.name = 'cctv_hq';
  g.position.set(55, 0, -31);

  const glassMats = [];
  for (const v of VOLUMES) {
    const p = prism(v.lower, v.upper, v.pitch, SEED);
    p.traverse(o => {
      if (o.isMesh && Array.isArray(o.material)) {
        for (const m of o.material) {
          if (m && m.emissiveMap && !glassMats.includes(m)) glassMats.push(m);
        }
      }
    });
    g.add(p);
  }
  const podium = buildPodium();
  g.add(podium);
  g.add(buildForecourt());

  // street-level detail: contact shadows + warm pool at the entrance
  g.add(contactShadow(4, -4.2, 10, 3.4, 0.3));
  const pool = lightPool(4, -3.6, 12, 4, 1);
  g.add(pool);

  // pale wash on the inside faces of the two sloping piers (no point lights)
  const washMat = new THREE.MeshBasicMaterial({
    color: 0xcfd8ff, transparent: true, opacity: 0,
    blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide,
  });
  const washGeo = new THREE.PlaneGeometry(10, 26);
  const washA = new THREE.Mesh(washGeo, washMat);
  washA.position.set(-8.5, 16, 7);
  washA.rotation.set(0, 0.9, 0.09);
  const washB = new THREE.Mesh(washGeo, washMat);
  washB.position.set(8.5, 16, -7);
  washB.rotation.set(0, -0.9, -0.09);
  g.add(washA, washB);

  const apply = () => {
    const m = atmosphere ? atmosphere.mode : 'dusk';
    // lift the loop's cool sky reflection so it reads against the night sky
    const glass = m === 'night' ? 2.4 : m === 'dusk' ? 0.9 : 0.2;
    for (const gm of glassMats) gm.emissiveIntensity = glass;
    washMat.opacity = m === 'night' ? 0.10 : m === 'dusk' ? 0.04 : 0;
    podium.userData.lobby.emissiveIntensity = m === 'night' ? 1.1 : m === 'dusk' ? 0.4 : 0.05;
    podium.userData.endGlass.emissiveIntensity = m === 'night' ? 0.5 : m === 'dusk' ? 0.2 : 0.02;
    podium.userData.warm.opacity = m === 'night' ? 0.55 : m === 'dusk' ? 0.22 : 0.0;
    pool.material.opacity = (m === 'night' ? 0.42 : m === 'dusk' ? 0.2 : 0.0) * pool.userData.poolIntensity;
  };
  apply();
  if (atmosphere) atmosphere.onModeChange(apply);

  return g;
}
