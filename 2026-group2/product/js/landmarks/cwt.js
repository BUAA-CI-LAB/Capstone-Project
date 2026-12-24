// cwt.js — China World Trade Center III A/B + six filler office towers.
// SDK tower supplies glazing (slot 0, with map + emissiveMap) and corner
// trims; we only clone the glazing to tint it. No hand-made fin cages.
import * as THREE from 'three';
import { tower } from 'arch_sdk';

function tintGlazing(root, tint) {
  // clone SDK glazing (slot 0) to tint; keep maps shared, keep caps/trims
  const mats = [];
  root.traverse(o => {
    if (o.isMesh && Array.isArray(o.material) && o.material[0] && o.material[0].emissiveMap) {
      const src = o.material[0];
      const c = src.clone();
      c.color = new THREE.Color(tint);
      o.material[0] = c;
      mats.push(c);
    }
  });
  return mats;
}

// ---- CWT III A: taut crystalline blue-grey shaft, narrow stepped crown ----
function buildCWT_A() {
  const g = new THREE.Group();
  g.name = 'cwt_a';
  const body = tower(12.5, 12.5, 57, 0.975, 0.92, 0, 0, 5);
  g.add(body);
  // narrow stepped crown: same mapped glass as the body, closely spaced
  // vertical ribs, slim champagne edge light between the two tiers.
  const c1 = tower(7.4, 7.4, 4.5, 1, 1, 0, 0, 5);
  c1.position.y = 57; // 57 .. 61.5
  const c2 = tower(5.2, 5.2, 3.5, 1, 1, 0, 0, 5);
  c2.position.y = 61.5; // 61.5 .. 65
  g.add(c1, c2);
  const ribMat = new THREE.MeshStandardMaterial({ color: 0xc9ced4, metalness: 0.85, roughness: 0.3 });
  const ribGeo = new THREE.BoxGeometry(0.1, 4.5, 0.1);
  const ribGeo2 = new THREE.BoxGeometry(0.1, 3.5, 0.1);
  const m4 = new THREE.Matrix4();
  const r1 = new THREE.InstancedMesh(ribGeo, ribMat, 16);
  const r2 = new THREE.InstancedMesh(ribGeo2, ribMat, 16);
  for (let i = 0; i < 16; i++) {
    const a = (i / 16) * Math.PI * 2;
    m4.makeTranslation(Math.cos(a) * 3.72, 59.25, Math.sin(a) * 3.72);
    r1.setMatrixAt(i, m4);
    m4.makeTranslation(Math.cos(a) * 2.62, 63.25, Math.sin(a) * 2.62);
    r2.setMatrixAt(i, m4);
  }
  g.add(r1, r2);
  const edge = new THREE.Mesh(new THREE.BoxGeometry(7.5, 0.12, 7.5),
    new THREE.MeshStandardMaterial({ color: 0xd8c49a, metalness: 0.6, roughness: 0.35, emissive: 0xd8c49a, emissiveIntensity: 0.25 }));
  edge.position.y = 61.5;
  g.add(edge);
  return g;
}

// ---- CWT III B: gently bowed curtain, glowing rooftop screen ----
function buildCWT_B() {
  const g = new THREE.Group();
  g.name = 'cwt_b';
  const body = tower(12, 12, 54, 1.03, 0.94, 0, 0, 9);
  g.add(body);
  // screen + cap touching the body top: 54 .. 56
  const screen = new THREE.Mesh(new THREE.BoxGeometry(10.5, 1.2, 10.5),
    new THREE.MeshStandardMaterial({ color: 0x22303c, emissive: 0x9fd4ff, emissiveIntensity: 0.5 }));
  screen.position.y = 54.6; // 54 .. 55.2
  const cap = new THREE.Mesh(new THREE.BoxGeometry(11.2, 0.8, 11.2),
    new THREE.MeshStandardMaterial({ color: 0x8f979f, metalness: 0.7, roughness: 0.4 }));
  cap.position.y = 55.6; // 55.2 .. 56
  g.add(screen, cap);
  return g;
}

// ---- street-level recessed lobby: dark glass, slim ribs, brushed canopy ----
function buildLobby(root, x, z) {
  const g = new THREE.Group();
  g.name = 'cwt_lobby';
  const dark = new THREE.MeshStandardMaterial({ color: 0x14181c, roughness: 0.25, metalness: 0.7 });
  const rib = new THREE.MeshStandardMaterial({ color: 0xb8bdc4, metalness: 0.9, roughness: 0.35 });
  const canopy = new THREE.MeshStandardMaterial({ color: 0x9aa0a8, metalness: 0.85, roughness: 0.45 });
  const warm = new THREE.MeshStandardMaterial({ color: 0x2a2018, emissive: 0xffb066, emissiveIntensity: 0.6, roughness: 0.6 });
  // recessed dark glass lobby, 3.2 high, inset from the 12.5/12 plan
  const box = new THREE.Mesh(new THREE.BoxGeometry(11.4, 3.2, 11.4), dark);
  box.position.y = 1.6;
  g.add(box);
  // warm interior glow plane just inside the glass
  const glow = new THREE.Mesh(new THREE.BoxGeometry(10.6, 2.6, 10.6), warm);
  glow.position.y = 1.5;
  g.add(glow);
  // slim metal ribs catching warm light, 12 around the perimeter
  const ribGeo = new THREE.BoxGeometry(0.12, 3.2, 0.12);
  const ribs = new THREE.InstancedMesh(ribGeo, rib, 12);
  const m4 = new THREE.Matrix4();
  for (let i = 0; i < 12; i++) {
    const a = (i / 12) * Math.PI * 2;
    m4.makeTranslation(Math.cos(a) * 5.78, 1.6, Math.sin(a) * 5.78);
    ribs.setMatrixAt(i, m4);
  }
  ribs.castShadow = true;
  g.add(ribs);
  // small brushed metal canopy
  const cap = new THREE.Mesh(new THREE.CylinderGeometry(6.1, 6.1, 0.18, 24), canopy);
  cap.position.y = 3.35;
  cap.castShadow = true;
  g.add(cap);
  g.position.set(x, 0, z);
  return g;
}

// ---- filler offices: one prototype, cloned with transforms ----
function buildFillers() {
  const g = new THREE.Group();
  g.name = 'cbd_fillers';
  const proto = tower(10, 10, 30, 0.85, 0.7, 0, 0, 21);
  const podium = new THREE.Mesh(new THREE.BoxGeometry(14, 4, 14),
    new THREE.MeshStandardMaterial({ color: 0x9b9890, roughness: 0.85 }));
  podium.position.y = 2;
  podium.castShadow = podium.receiveShadow = true;
  const protoG = new THREE.Group();
  protoG.add(proto, podium);
  const ph = new THREE.Mesh(new THREE.BoxGeometry(6, 3, 6),
    new THREE.MeshStandardMaterial({ color: 0x8d949c, metalness: 0.5, roughness: 0.4 }));
  ph.position.y = 31.5;
  const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.1, 0.1, 3, 6),
    new THREE.MeshStandardMaterial({ color: 0x666c72, metalness: 0.8, roughness: 0.4 }));
  mast.position.y = 34.5;
  protoG.add(ph, mast);

  const tints = [0xa9b6c2, 0xb3b0a6, 0x9fb0bd, 0xb0a89e, 0xa4aeb8, 0xb6b2a8];
  // plot x 38..136, z -66..21; foreground (z>0) reserved for highway;
  // behind CCTV (64,-52) kept under 25; (79,-55) short, off the approach.
  const spots = [
    [64, -52, 0.8, 0.7],   // behind CCTV, short (<25)
    [118, -58, 0.9, 1.1],
    [132, -12, 0.85, 0.8],
    [79, -55, 0.7, 0.6],   // short, clear of camera approach
    [105, -40, 0.72, 0.72],
    [96, -66, 1.05, 0.85],
  ];
  spots.forEach(([x, z, sx, sy], i) => {
    const c = protoG.clone();
    c.position.set(x, 0, z);
    c.scale.set(sx, sy, sx);
    c.rotation.y = (i % 3) * 0.35;
    tintGlazing(c, tints[i]);
    g.add(c);
  });
  return g;
}

export function buildCWT(atmosphere) {
  const g = new THREE.Group();
  g.name = 'cbd_towers';
  const a = buildCWT_A();
  a.position.set(108, 0, -6);
  const b = buildCWT_B();
  b.position.set(120, 0, -33);
  g.add(a, b, buildFillers());
  g.add(buildLobby(a, 108, -6), buildLobby(b, 120, -33));

  const heroMats = [...tintGlazing(a, 0xaebcc9), ...tintGlazing(b, 0xa8b8c6)];
  const apply = () => {
    const m = atmosphere ? atmosphere.mode : 'dusk';
    for (const hm of heroMats) {
      hm.emissiveIntensity = m === 'night' ? 7.5 : m === 'dusk' ? 0.5 : 0.08;
      hm.emissive.setHex(m === 'night' ? 0xffe9c4 : m === 'dusk' ? 0xffb877 : 0x8899aa);
      hm.envMapIntensity = m === 'night' ? 2.4 : 1.0;
    }
  };
  // dim the filler clones so the four real buildings read above the background
  const fillers = g.getObjectByName('cbd_fillers');
  const fillerMats = [];
  fillers.traverse(o => {
    if (o.isMesh && Array.isArray(o.material) && o.material[0] && o.material[0].emissiveMap) {
      fillerMats.push(o.material[0]);
    }
  });
  const applyFillers = () => {
    const m = atmosphere ? atmosphere.mode : 'dusk';
    for (const fm of fillerMats) {
      fm.emissiveIntensity = m === 'night' ? 0.35 : m === 'dusk' ? 0.18 : 0.05;
      fm.emissive.setHex(0x667788);
    }
  };
  applyFillers();
  if (atmosphere) atmosphere.onModeChange(applyFillers);
  apply();
  if (atmosphere) atmosphere.onModeChange(apply);
  return g;
}
