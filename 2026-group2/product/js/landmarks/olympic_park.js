// olympic_park.js — Olympic Green park: dragon lake, embankments, bridges,
// promenades, totem columns, treelines. Setting x -130..-30, z -103..-13.
import * as THREE from 'three';
import { rng, instanced, marblePavingTexture, makeCanvasTexture } from '../geo_kit.js';
import { leafCanopy } from '../leaf_kit.js';

export function buildOlympicPark(atmosphere) {
  const g = new THREE.Group();
  g.name = 'olympic_park';
  const r = rng(777001);

  /* ---------- stone-paved promenades (fine small joints) ---------- */
  const paveTex = marblePavingTexture(42, 512);
  paveTex.wrapS = paveTex.wrapT = THREE.RepeatWrapping;
  paveTex.repeat.set(30, 27);
  const paveMat = new THREE.MeshStandardMaterial({ map: paveTex, roughness: 0.85 });
  const prom = new THREE.Mesh(new THREE.PlaneGeometry(96, 88), paveMat);
  prom.rotation.x = -Math.PI / 2;
  prom.position.set(-80, 0.02, -58);
  prom.receiveShadow = true;
  g.add(prom);
  // low irregular planted gardens along the straight sides (no flat green skirt)
  const gardenMat = new THREE.MeshStandardMaterial({ color: 0x4c6a38, roughness: 1 });
  const edgeMat = new THREE.MeshStandardMaterial({ color: 0x9a9484, roughness: 0.9 });
  const hedgeMat = new THREE.MeshStandardMaterial({ color: 0x3f5a30, roughness: 1 });
  const gardenT = [], edgeT = [], hedgeT = [];
  const side = (x0, x1, z, dir) => {
    for (let x = x0; x < x1; x += 4.5) {
      const w = 3.2 + r() * 2.2, d = 2.2 + r() * 1.6;
      gardenT.push({ x: x + w / 2, y: 0.12, z, sx: w, sy: 0.24, sz: d });
      edgeT.push({ x: x + w / 2, y: 0.05, z: z + dir * (d / 2 - 0.15), sx: w + 0.3, sy: 0.1, sz: 0.3 });
      if (r() < 0.7) hedgeT.push({ x: x + w / 2 + (r() - 0.5) * 1.5, y: 0.32, z: z + dir * (d / 2 - 0.7), sx: 1.6 + r() * 1.4, sy: 0.5 + r() * 0.3, sz: 0.9 + r() * 0.5 });
    }
  };
  side(-128, -32, -103.5, 1);   // north
  side(-128, -32, -12.5, -1);    // south
  const sideV = (z0, z1, x, dir) => {
    for (let z = z0; z < z1; z += 4.5) {
      const w = 2.2 + r() * 1.6, d = 3.2 + r() * 2.2;
      gardenT.push({ x, y: 0.12, z: z + d / 2, sx: w, sy: 0.24, sz: d });
      edgeT.push({ x: x + dir * (w / 2 - 0.15), y: 0.05, z: z + d / 2, sx: 0.3, sy: 0.1, sz: d + 0.3 });
      if (r() < 0.7) hedgeT.push({ x: x + dir * (w / 2 - 0.7), y: 0.32, z: z + d / 2 + (r() - 0.5) * 1.5, sx: 0.9 + r() * 0.5, sy: 0.5 + r() * 0.3, sz: 1.6 + r() * 1.4 });
    }
  };
  sideV(-103, -13, -128.5, 1);   // west
  sideV(-103, -96, -31.5, -1);    // east (stops before the lake channel)
  sideV(-15, -13, -31.5, -1);
  g.add(instanced(new THREE.BoxGeometry(1, 1, 1), gardenMat, gardenT));
  g.add(instanced(new THREE.BoxGeometry(1, 1, 1), edgeMat, edgeT));
  g.add(instanced(new THREE.BoxGeometry(1, 1, 1), hedgeMat, hedgeT));
  // contact shade where landscaping and buildings meet the ground
  const shadeMat = new THREE.MeshBasicMaterial({
    map: makeCanvasTexture(128, (c, s) => {
      const g2 = c.createRadialGradient(s / 2, s / 2, s * 0.06, s / 2, s / 2, s / 2);
      g2.addColorStop(0, 'rgba(0,0,0,0.55)');
      g2.addColorStop(0.6, 'rgba(0,0,0,0.28)');
      g2.addColorStop(1, 'rgba(0,0,0,0)');
      c.fillStyle = g2;
      c.fillRect(0, 0, s, s);
    }, { srgb: false }),
    transparent: true, depthWrite: false,
  });
  const shadeT = [
    { x: -64, y: 0.032, z: -48, sx: 62, sz: 70 },   // stadium
    { x: -105, y: 0.032, z: -51, sx: 30, sz: 30 },  // water cube
    { x: -84, y: 0.032, z: -86, sx: 10, sz: 10 },   // tower
  ];
  for (const t of shadeT) {
    const s = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), shadeMat);
    s.rotation.x = -Math.PI / 2;
    s.scale.set(t.sx, t.sz, 1);
    s.position.set(t.x, t.y, t.z);
    g.add(s);
  }

  /* ---------- broad ceremonial plaza in front of the stadium (south) ---------- */
  const plazaMat = new THREE.MeshStandardMaterial({
    color: 0xcfc9bb, roughness: 0.8,
    emissive: 0x2a2015, emissiveIntensity: 0.0,
  });
  const plaza = new THREE.Mesh(new THREE.PlaneGeometry(70, 26), plazaMat);
  plaza.rotation.x = -Math.PI / 2;
  plaza.position.set(-72, 0.03, -14);
  plaza.receiveShadow = true;
  g.add(plaza);
  // plaza inlay bands
  const inlayMat = new THREE.MeshStandardMaterial({ color: 0x8a8272, roughness: 0.85 });
  const inlayT = [];
  for (let i = 0; i < 5; i++) {
    inlayT.push({ x: -104 + i * 16, y: 0.035, z: -14, sx: 0.5, sy: 0.02, sz: 26 });
  }
  g.add(instanced(new THREE.BoxGeometry(1, 1, 1), inlayMat, inlayT));

  /* ---------- sinuous deep-teal lake strip, east of stadium, x ~ -28, z -95..-16 ---------- */
  const lakeCenter = t => -28 + Math.sin(t * Math.PI * 1.6) * 4 + Math.sin(t * 5.1) * 1.2;
  const lakeHalf = t => 5 + Math.sin(t * Math.PI) * 1.2;
  const N = 96;
  const verts = [], idx = [];
  for (let i = 0; i < N; i++) {
    const t = i / (N - 1);
    const z = -95 + t * 79;
    const x = lakeCenter(t), w = lakeHalf(t);
    verts.push(x - w, 0.055, z, x + w, 0.055, z);
    if (i < N - 1) {
      const a = i * 2;
      idx.push(a, a + 2, a + 1, a + 1, a + 2, a + 3);
    }
  }
  const lakeGeo = new THREE.BufferGeometry();
  lakeGeo.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
  lakeGeo.setIndex(idx);
  lakeGeo.computeVertexNormals();
  const waterMat = new THREE.MeshStandardMaterial({
    color: 0x0d3a42, roughness: 0.06, metalness: 0.7,
    emissive: 0x0a2038, emissiveIntensity: 0.0,
    envMapIntensity: 1.8,
  });
  const lake = new THREE.Mesh(lakeGeo, waterMat);
  lake.receiveShadow = true;
  g.add(lake);

  /* ---------- continuous low stone + grass borders following the water ---------- */
  const bankMat = new THREE.MeshStandardMaterial({ color: 0x8a8474, roughness: 0.95 });
  const grassMat = new THREE.MeshStandardMaterial({ color: 0x55703c, roughness: 1 });
  const bankT = [], grassT = [];
  for (let i = 0; i < N - 1; i++) {
    const t0 = i / (N - 1), t1 = (i + 1) / (N - 1);
    const z0 = -95 + t0 * 79, z1 = -95 + t1 * 79;
    const x0 = lakeCenter(t0), w0 = lakeHalf(t0);
    const x1 = lakeCenter(t1), w1 = lakeHalf(t1);
    const dz = z1 - z0;
    for (const s of [-1, 1]) {
      // each short instance centered on its segment, aligned to the bank tangent
      const ax = x0 + s * w0, bx = x1 + s * w1;
      const mx = (ax + bx) / 2, mz = (z0 + z1) / 2;
      const len = Math.hypot(bx - ax, dz) * 1.06;
      const ry = Math.atan2(bx - ax, dz);
      bankT.push({ x: mx + s * 0.35, y: 0.06, z: mz, sx: 0.7, sy: 0.12, sz: len, ry });
      grassT.push({ x: mx + s * 1.1, y: 0.05, z: mz, sx: 1.0, sy: 0.1, sz: len, ry });
    }
  }
  g.add(instanced(new THREE.BoxGeometry(1, 1, 1), bankMat, bankT));
  g.add(instanced(new THREE.BoxGeometry(1, 1, 1), grassMat, grassT));

  /* ---------- slim footbridges recentered on the water, with railings + steps ---------- */
  const bridgeMat = new THREE.MeshStandardMaterial({
    color: 0xd8d2c4, roughness: 0.6, emissive: 0xffc873, emissiveIntensity: 0.0,
  });
  const railMat = new THREE.MeshStandardMaterial({ color: 0x3a3a40, roughness: 0.5, metalness: 0.6 });
  for (const t of [0.32, 0.72]) {
    const z = -95 + t * 79;
    const x = lakeCenter(t), w = lakeHalf(t);
    const deck = new THREE.Mesh(new THREE.BoxGeometry(w * 2 + 2.4, 0.18, 1.8), bridgeMat);
    deck.position.set(x, 0.55, z);
    deck.castShadow = true;
    g.add(deck);
    for (const s of [-1, 1]) {
      const rail = new THREE.Mesh(new THREE.BoxGeometry(w * 2 + 2.4, 0.06, 0.06), railMat);
      rail.position.set(x, 1.15, z + s * 0.85);
      g.add(rail);
      for (const px of [-1, 0, 1]) {
        const post = new THREE.Mesh(new THREE.BoxGeometry(0.07, 0.6, 0.07), railMat);
        post.position.set(x + px * (w + 0.6), 0.85, z + s * 0.85);
        g.add(post);
      }
    }
    // short steps down to the banks at both ends: .4-deep blocks advancing
    // .4 in X beyond the deck, 1.8 wide across Z, grounded at y=.02
    for (const s of [-1, 1]) {
      for (let i = 0; i < 3; i++) {
        const top = 0.49 - i * 0.15;
        const st = new THREE.Mesh(new THREE.BoxGeometry(0.4, top - 0.02, 1.8), bridgeMat);
        st.position.set(x + s * (w + 1.2 + 0.2 + i * 0.4), 0.02 + (top - 0.02) / 2, z);
        g.add(st);
      }
    }
  }

  /* ---------- slim luminaries with dark bases + sparse human-scale furniture ---------- */
  const lumBaseMat = new THREE.MeshStandardMaterial({ color: 0x2a2a30, roughness: 0.6, metalness: 0.5 });
  const lumHeadMat = new THREE.MeshStandardMaterial({
    color: 0xd8d2c4, roughness: 0.5, emissive: 0xffc873, emissiveIntensity: 0.0,
  });
  const benchMat = new THREE.MeshStandardMaterial({ color: 0x6a5a48, roughness: 0.9 });
  const lumT = [], benchT = [];
  for (let i = 0; i < 6; i++) {
    const x = -112 + i * 10;
    lumT.push({ x, y: 0.55, z: -24, sx: 0.16, sy: 1.1, sz: 0.16 });
    if (i % 2) benchT.push({ x: x + 2.5, y: 0.25, z: -24, sx: 1.8, sy: 0.5, sz: 0.5 });
  }
  for (const [x, z] of [[-46, -40], [-46, -60], [-120, -40], [-120, -60]]) {
    lumT.push({ x, y: 0.55, z, sx: 0.16, sy: 1.1, sz: 0.16 });
  }
  g.add(instanced(new THREE.CylinderGeometry(0.5, 0.5, 1, 8), lumBaseMat,
    lumT.map(t => ({ x: t.x, y: 0.06, z: t.z, sx: 0.3, sy: 0.12, sz: 0.3 }))));
  g.add(instanced(new THREE.CylinderGeometry(0.5, 0.5, 1, 8), lumHeadMat,
    lumT.map(t => ({ x: t.x, y: t.y, z: t.z, sx: t.sx, sy: t.sy, sz: t.sz }))));
  g.add(instanced(new THREE.BoxGeometry(1, 1, 1), benchMat, benchT));

  /* ---------- leafy treelines (shared leaf_kit) + shrub groups ---------- */
  const trunkMat = new THREE.MeshStandardMaterial({ color: 0x5a4632, roughness: 0.9 });
  const trunkT = [];
  const centers = [];
  const treeSpots = [
    [-126, -98], [-114, -100],
    [-100, -98], [-86, -100], [-72, -98], [-58, -100], [-46, -98], [-128, -60],
    [-126, -44], [-128, -76], [-34, -100], [-34, -14], [-34, -58],
  ];
  for (const [x, z] of treeSpots) {
    const jx = x + (r() - 0.5) * 2, jz = z + (r() - 0.5) * 2;
    const h = 2.2 + r() * 1.4;
    trunkT.push({ x: jx, y: h / 2, z: jz, sx: 0.22, sy: h, sz: 0.22 });
    centers.push({ x: jx, y: h * 0.78, z: jz, w: 2.6 + r() * 1.2, h: 2.2 + r() * 1.0, ry: r() * Math.PI });
  }
  // small shrub groups near edges, the lake and the tower
  const shrubSpots = [
    [-124, -96], [-110, -97], [-94, -97], [-80, -97], [-64, -97], [-50, -97],
    [-124, -30], [-124, -52], [-124, -72], [-36, -90], [-36, -70], [-34, -36],
    [-92, -80], [-96, -74], [-88, -78],
    [-33, -20], [-33, -26], [-33, -32], [-33, -38], [-33, -44], [-33, -50],
    [-33, -56], [-33, -62], [-33, -68], [-33, -74], [-33, -80], [-33, -86],
    [-122, -20], [-122, -26], [-122, -32], [-122, -38], [-122, -44], [-122, -50],
    [-122, -56], [-122, -62], [-122, -68], [-122, -74], [-122, -80], [-122, -86],
    [-40, -18], [-44, -18], [-48, -18], [-52, -18], [-56, -18], [-60, -18],
    [-64, -18], [-68, -18], [-72, -18], [-76, -18], [-80, -18], [-84, -18],
    [-88, -18], [-92, -18], [-96, -18], [-100, -18], [-104, -18], [-108, -18],
    [-112, -18], [-116, -18], [-120, -18],
    [-40, -14], [-44, -14], [-48, -14], [-52, -14], [-56, -14], [-60, -14],
    [-64, -14], [-68, -14], [-72, -14], [-76, -14], [-80, -14], [-84, -14],
    [-88, -14], [-92, -14], [-96, -14], [-100, -14], [-104, -14], [-108, -14],
    [-112, -14], [-116, -14], [-120, -14],
    [-40, -10], [-44, -10], [-48, -10], [-52, -10], [-56, -10], [-60, -10],
    [-64, -10], [-68, -10], [-72, -10], [-76, -10], [-80, -10], [-84, -10],
    [-88, -10], [-92, -10], [-96, -10], [-100, -10], [-104, -10], [-108, -10],
    [-112, -10], [-116, -10], [-120, -10],
    [-40, -6], [-44, -6], [-48, -6], [-52, -6], [-56, -6], [-60, -6],
    [-64, -6], [-68, -6], [-72, -6], [-76, -6], [-80, -6], [-84, -6],
    [-88, -6], [-92, -6], [-96, -6], [-100, -6], [-104, -6], [-108, -6],
    [-112, -6], [-116, -6], [-120, -6],
    [-40, -2], [-44, -2], [-48, -2], [-52, -2], [-56, -2], [-60, -2],
    [-64, -2], [-68, -2], [-72, -2], [-76, -2], [-80, -2], [-84, -2],
    [-88, -2], [-92, -2], [-96, -2], [-100, -2], [-104, -2], [-108, -2],
    [-112, -2], [-116, -2], [-120, -2],
  ];
  for (const [x, z] of shrubSpots) {
    const jx = x + (r() - 0.5) * 1.5, jz = z + (r() - 0.5) * 1.5;
    centers.push({ x: jx, y: 0.02, z: jz, w: 1.4 + r() * 0.8, h: 0.9 + r() * 0.5, ry: r() * Math.PI });
  }
  // NOTE: shrub canopies are instanced leaf clusters; keep them low and grounded.
  g.add(instanced(new THREE.CylinderGeometry(0.5, 0.6, 1, 6), trunkMat, trunkT));
  g.add(leafCanopy(centers, { castShadow: true }));

  /* ---------- park lights (mode-driven) ---------- */
  const warm = new THREE.PointLight(0xffb35c, 0, 40, 2);
  warm.position.set(-80, 3, -30);
  g.add(warm);
  const cool = new THREE.PointLight(0x66aaff, 0, 40, 2);
  cool.position.set(-39, 3, -55);
  g.add(cool);

  g.setGlow = (v) => {
    lumHeadMat.emissiveIntensity = v * 1.6;
    bridgeMat.emissiveIntensity = v * 1.2;
    waterMat.emissiveIntensity = v * 0.45;
    warm.intensity = v * 12;
    cool.intensity = v * 10;
  };

  // gentle water shimmer via time-based normal offset
  const clock = new THREE.Clock();
  g.update = () => {
    const t = clock.getElapsedTime();
    waterMat.roughness = 0.06 + Math.sin(t * 0.8) * 0.015;
  };
  return g;
}
