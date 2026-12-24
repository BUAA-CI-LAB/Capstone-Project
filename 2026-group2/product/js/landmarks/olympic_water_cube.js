// olympic_water_cube.js — Water Cube ETFE volume at (-105,0,-51).
import * as THREE from 'three';
import { membrane } from 'arch_sdk';
import { instanced } from '../geo_kit.js';

const X = -105, Z = -51;
const W = 25, H = 4.6, D = 25;

export function buildWaterCube(atmosphere) {
  const g = new THREE.Group();
  g.name = 'water_cube';
  g.position.set(X, 0, Z);

  const mat = membrane();
  const seams = mat.userData.seams;

  // clone textures with cropped UVs for the side walls (vertical slice),
  // preserving map/emissiveMap and displacementMap/bumpMap pairings.
  function sideMaterial() {
    const m = mat.clone();
    const colorT = mat.map.clone();
    colorT.wrapS = THREE.MirroredRepeatWrapping;
    colorT.repeat.set(2, 0.368); // 18 cells across, ~3.3 rows
    colorT.offset.set(0, 0.316);
    colorT.needsUpdate = true;
    const heightT = mat.displacementMap.clone();
    heightT.wrapS = THREE.MirroredRepeatWrapping;
    heightT.repeat.set(2, 0.368);
    heightT.offset.set(0, 0.316);
    heightT.needsUpdate = true;
    m.map = colorT;
    m.emissiveMap = colorT;
    m.displacementMap = heightT;
    m.bumpMap = heightT;
    m.userData.seams = seams;
    return m;
  }

  /* ---------- shallow reflective pool (thin, near plaza level) ---------- */
  const poolMat = new THREE.MeshStandardMaterial({
    color: 0x0a1e33, roughness: 0.06, metalness: 0.6,
    emissive: 0x0a2a4a, emissiveIntensity: 0.0,
  });
  // basin: 32 x 35 centered local z=3 (front edge z=20.5, west edge x=-16)
  const pool = new THREE.Mesh(new THREE.BoxGeometry(32, 0.16, 35), poolMat);
  pool.position.set(0, 0.09, 3);
  pool.receiveShadow = true;
  g.add(pool);

  /* ---------- shimmering faded reflection strips (real texture) ---------- */
  function reflectionTexture() {
    const src = mat.map.image; // 1024x1024 membrane canvas
    const c = document.createElement('canvas');
    c.width = 512; c.height = 256;
    const g2 = c.getContext('2d');
    g2.fillStyle = '#04121f';
    g2.fillRect(0, 0, 512, 256);
    // bright reflected ETFE: same source band as the wall, mirrored pair of
    // 256px copies, thin rows with slight horizontal shift, alpha .82 -> .06
    for (let y = 0; y < 256; y++) {
      const sy = 1023 - (y / 256) * 300;
      const shift = Math.sin(y * 0.11) * 6 + y * 0.05;
      const a = 0.82 - (y / 255) * 0.76;
      g2.globalAlpha = a;
      g2.drawImage(src, 0, sy, 1024, 2, shift, y, 256, 1);
      g2.drawImage(src, 0, sy, 1024, 2, 256 - shift, y, 256, 1);
    }
    g2.globalAlpha = 1;
    const t = new THREE.CanvasTexture(c);
    t.colorSpace = THREE.SRGBColorSpace;
    return t;
  }
  const reflMat = new THREE.MeshBasicMaterial({
    map: reflectionTexture(), transparent: true, opacity: 0.9, depthWrite: false,
  });
  const reflFront = new THREE.Mesh(new THREE.PlaneGeometry(32, 7.2), reflMat);
  reflFront.rotation.x = -Math.PI / 2;
  reflFront.position.set(0, 0.175, 16.9);
  g.add(reflFront);
  const reflWest = new THREE.Mesh(new THREE.PlaneGeometry(28, 2.7), reflMat);
  reflWest.rotation.x = -Math.PI / 2;
  reflWest.rotation.z = Math.PI / 2; // long axis along world Z, bright edge (local +Y) to +X
  reflWest.position.set(-14.65, 0.175, -0.7);
  g.add(reflWest);

  /* ---------- white sill podium + warm edge ---------- */
  const sillMat = new THREE.MeshStandardMaterial({ color: 0xe8e6df, roughness: 0.7 });
  const sill = new THREE.Mesh(new THREE.BoxGeometry(W + 1.6, 0.5, D + 1.6), sillMat);
  sill.position.y = 0.75;
  sill.castShadow = sill.receiveShadow = true;
  g.add(sill);
  // warm-white highlight along the front sill edge
  const edgeMat = new THREE.MeshStandardMaterial({
    color: 0xfff2dd, emissive: 0xffd9a0, emissiveIntensity: 0.0,
  });
  const sillEdge = new THREE.Mesh(new THREE.BoxGeometry(W + 1.7, 0.06, 0.1), edgeMat);
  sillEdge.position.set(0, 0.99, D / 2 + 0.8);
  g.add(sillEdge);
  // recessed solid foundation under the sill down to the pool
  const found = new THREE.Mesh(new THREE.BoxGeometry(W + 1.6, 0.7, D + 1.6), sillMat);
  found.position.y = 0.35;
  g.add(found);
  // real descending staircase with solid risers from pool y=.16 up to landing top .31
  const stepT = [];
  const tops = [0.89, 0.75, 0.61, 0.47];
  for (let i = 0; i < 4; i++) {
    const z = D / 2 + 1.0 + i * 0.5;
    stepT.push({ x: 0, y: (tops[i] + 0.16) / 2, z, sx: 5, sy: tops[i] - 0.16, sz: 0.5 });
  }
  stepT.push({ x: 0, y: 0.235, z: D / 2 + 3.3, sx: 5.6, sy: 0.15, sz: 1.2 }); // landing, top .31
  g.add(instanced(new THREE.BoxGeometry(1, 1, 1), sillMat, stepT));

  /* ---------- luminous ETFE volume ---------- */
  const baseY = 1.0;
  // roof: subdivided panel with displacement, full pattern
  const roofMat = mat;
  const roof = new THREE.Mesh(new THREE.PlaneGeometry(W, D, 144, 144), roofMat);
  roof.rotation.x = -Math.PI / 2;
  roof.position.y = baseY + H;
  roof.castShadow = true;
  g.add(roof);

  // side panels: 144 x 28 segments, cropped vertical slice
  const sMat = sideMaterial();
  const sideGeo = new THREE.PlaneGeometry(W, H, 144, 28);
  const sides = [
    { z: D / 2, ry: 0 }, { z: -D / 2, ry: Math.PI },
  ];
  for (const s of sides) {
    const m = new THREE.Mesh(sideGeo, sMat);
    m.position.set(0, baseY + H / 2, s.z);
    m.rotation.y = s.ry;
    m.castShadow = true;
    g.add(m);
  }
  const sideGeoN = new THREE.PlaneGeometry(D, H, 144, 28);
  for (const s of [{ x: W / 2, ry: Math.PI / 2 }, { x: -W / 2, ry: -Math.PI / 2 }]) {
    const m = new THREE.Mesh(sideGeoN, sMat);
    m.position.set(s.x, baseY + H / 2, 0);
    m.rotation.y = s.ry;
    m.castShadow = true;
    g.add(m);
  }

  /* ---------- raised seam network fitted to polygon edges ---------- */
  const seamPts = [];
  const seen = new Set();
  for (const [x1, y1, x2, y2] of seams) {
    const key = [x1, y1, x2, y2].map(v => v.toFixed(4)).join(',');
    const keyR = [x2, y2, x1, y1].map(v => v.toFixed(4)).join(',');
    if (seen.has(key) || seen.has(keyR)) continue;
    seen.add(key);
    seamPts.push(x1 * W - W / 2, baseY + H + 0.02, y1 * D - D / 2, x2 * W - W / 2, baseY + H + 0.02, y2 * D - D / 2);
  }
  const seamGeo = new THREE.BufferGeometry();
  seamGeo.setAttribute('position', new THREE.Float32BufferAttribute(seamPts, 3));
  const seamMat = new THREE.LineBasicMaterial({ color: 0xdff0ff, transparent: true, opacity: 0.5 });
  g.add(new THREE.LineSegments(seamGeo, seamMat));

  /* ---------- edge trim + continuous sill band ---------- */
  const trimMat = new THREE.MeshStandardMaterial({ color: 0xf2f4f6, roughness: 0.5, metalness: 0.3 });
  const trimT = [
    { x: 0, y: baseY + H, z: D / 2, sx: W + 0.3, sy: 0.22, sz: 0.3 },
    { x: 0, y: baseY + H, z: -D / 2, sx: W + 0.3, sy: 0.22, sz: 0.3 },
    { x: W / 2, y: baseY + H, z: 0, sx: 0.3, sy: 0.22, sz: D + 0.3 },
    { x: -W / 2, y: baseY + H, z: 0, sx: 0.3, sy: 0.22, sz: D + 0.3 },
    { x: 0, y: baseY + 0.05, z: D / 2, sx: W + 0.3, sy: 0.14, sz: 0.3 },
    { x: 0, y: baseY + 0.05, z: -D / 2, sx: W + 0.3, sy: 0.14, sz: 0.3 },
    { x: W / 2, y: baseY + 0.05, z: 0, sx: 0.3, sy: 0.14, sz: D + 0.3 },
    { x: -W / 2, y: baseY + 0.05, z: 0, sx: 0.3, sy: 0.14, sz: D + 0.3 },
  ];
  g.add(instanced(new THREE.BoxGeometry(1, 1, 1), trimMat, trimT));

  /* ---------- slim glazed entry slot: dark-blue glass + mullions ---------- */
  const entryMat = new THREE.MeshStandardMaterial({
    color: 0x0d2440, roughness: 0.08, metalness: 0.7,
    emissive: 0x1a4a80, emissiveIntensity: 0.0,
  });
  const entry = new THREE.Mesh(new THREE.BoxGeometry(5, 1.5, 0.35), entryMat);
  entry.position.set(0, baseY + 0.75, D / 2 + 0.12);
  g.add(entry);
  // slim mullions across the glazed slot
  const mullMat = new THREE.MeshStandardMaterial({ color: 0x1c2a38, roughness: 0.5, metalness: 0.6 });
  const mullT = [];
  for (let i = 0; i <= 5; i++) {
    mullT.push({ x: -2.5 + i, y: baseY + 0.75, z: D / 2 + 0.3, sx: 0.08, sy: 1.5, sz: 0.08 });
  }
  mullT.push({ x: 0, y: baseY + 1.5, z: D / 2 + 0.3, sx: 5.1, sy: 0.08, sz: 0.08 });
  mullT.push({ x: 0, y: baseY, z: D / 2 + 0.3, sx: 5.1, sy: 0.08, sz: 0.08 });
  g.add(instanced(new THREE.BoxGeometry(1, 1, 1), mullMat, mullT));
  // narrow metal canopy over the glazing
  const canopy = new THREE.Mesh(new THREE.BoxGeometry(5.6, 0.08, 1.1), mullMat);
  canopy.position.set(0, baseY + 1.62, D / 2 + 0.7);
  canopy.castShadow = true;
  g.add(canopy);
  // walkway from landing across the pool to the dry plaza, with edge lights
  const walkMat = new THREE.MeshStandardMaterial({ color: 0xd8d5cc, roughness: 0.75 });
  const walk = new THREE.Mesh(new THREE.BoxGeometry(4.4, 0.1, 12), walkMat);
  walk.position.set(0, 0.26, D / 2 + 9.5);
  walk.receiveShadow = true;
  g.add(walk);
  const lampMat = new THREE.MeshStandardMaterial({
    color: 0x2a2a2e, emissive: 0xffc880, emissiveIntensity: 0.0,
  });
  const lampT = [];
  for (let i = 0; i < 4; i++) {
    const z = D / 2 + 4.5 + i * 3;
    lampT.push({ x: -2.3, y: 0.55, z, sx: 0.1, sy: 0.8, sz: 0.1 });
    lampT.push({ x: 2.3, y: 0.55, z, sx: 0.1, sy: 0.8, sz: 0.1 });
  }
  g.add(instanced(new THREE.BoxGeometry(1, 1, 1), lampMat, lampT));

  /* ---------- blue accent light (mode-driven) ---------- */
  const blue = new THREE.PointLight(0x3d8fff, 0, 34, 2);
  blue.position.set(0, 3.5, 0);
  g.add(blue);

  g.setGlow = (v) => {
    roofMat.emissiveIntensity = 0.48 + v * 0.9;
    sMat.emissiveIntensity = 0.48 + v * 0.72; // slightly toned-down cyan at night
    blue.intensity = v * 14;
    poolMat.emissiveIntensity = v * 0.5;
    entryMat.emissiveIntensity = v * 1.4;
    seamMat.opacity = 0.35 + v * 0.4;
    edgeMat.emissiveIntensity = v * 1.6;
    lampMat.emissiveIntensity = v * 2.2;
    reflMat.opacity = 0.55 + v * 0.35;
  };
  return g;
}
