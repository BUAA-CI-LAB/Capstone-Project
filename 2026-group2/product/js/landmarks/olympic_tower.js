// olympic_tower.js — Olympic Tower: five tree-like shafts with saucer decks.
import * as THREE from 'three';
import { instanced } from '../geo_kit.js';

const X = -84, Z = -86;
const DECKS = [50, 37.5, 40, 43, 46];

export function buildOlympicTower(atmosphere) {
  const g = new THREE.Group();
  g.name = 'olympic_tower';
  g.position.set(X, 0, Z);

  const steel = new THREE.MeshStandardMaterial({ color: 0xcfd4d8, roughness: 0.35, metalness: 0.85 });
  const glass = new THREE.MeshStandardMaterial({
    color: 0x223444, roughness: 0.12, metalness: 0.6,
    emissive: 0x88aacc, emissiveIntensity: 0.0,
  });
  const goldRing = new THREE.MeshStandardMaterial({
    color: 0xe8d9a8, roughness: 0.3, metalness: 0.7,
    emissive: 0xffe9b0, emissiveIntensity: 0.0,
  });
  const stone = new THREE.MeshStandardMaterial({ color: 0xb5afa2, roughness: 0.85 });

  /* ---------- rounded stone base + radial paving ---------- */
  const base = new THREE.Mesh(new THREE.CylinderGeometry(9, 10, 1.1, 32), stone);
  base.position.y = 0.55;
  base.castShadow = base.receiveShadow = true;
  g.add(base);
  const paveT = [];
  for (let i = 0; i < 12; i++) {
    const a = (i / 12) * Math.PI * 2;
    paveT.push({ x: Math.cos(a) * 11.5, y: 0.05, z: Math.sin(a) * 11.5, ry: -a, sx: 3.4, sy: 0.1, sz: 1.1 });
  }
  g.add(instanced(new THREE.BoxGeometry(1, 1, 1), stone, paveT));

  /* ---------- five tapered shafts branching like trees ---------- */
  const offsets = [
    [0, 0], [4.2, 2.6], [-4.0, 2.2], [2.4, -4.4], [-2.6, -3.8],
  ];
  const ringT = [];
  offsets.forEach(([ox, oz], i) => {
    const h = DECKS[i];
    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 1.15, h, 12), steel);
    shaft.position.set(ox, h / 2, oz);
    shaft.castShadow = true;
    g.add(shaft);
    // anchored branching braces: shaft centre at 0.78h to deck underside at r=2.3
    for (let b = 0; b < 3; b++) {
      const a = (b / 3) * Math.PI * 2 + i;
      const y0 = h * 0.78, y1 = h - 0.75;
      const x0 = ox, z0 = oz, x1 = ox + Math.cos(a) * 2.3, z1 = oz + Math.sin(a) * 2.3;
      const dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
      const len = Math.sqrt(dx * dx + dy * dy + dz * dz);
      const br = new THREE.Mesh(new THREE.CylinderGeometry(0.09, 0.2, len, 6), steel);
      br.position.set((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2);
      br.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0),
        new THREE.Vector3(dx, dy, dz).normalize());
      br.castShadow = true;
      g.add(br);
    }
    /* saucer deck: dark glazed band + glass disc + inverted cone struts */
    const deckY = h;
    const band = new THREE.Mesh(new THREE.CylinderGeometry(2.6, 2.6, 1.1, 24, 1, true), glass);
    band.position.set(ox, deckY, oz);
    g.add(band);
    const disc = new THREE.Mesh(new THREE.CylinderGeometry(3.1, 2.7, 0.35, 24), steel);
    disc.position.set(ox, deckY + 0.7, oz);
    disc.castShadow = true;
    g.add(disc);
    const under = new THREE.Mesh(new THREE.ConeGeometry(2.7, 1.4, 24, 1, true), steel);
    under.rotation.x = Math.PI;
    under.position.set(ox, deckY - 0.75, oz);
    g.add(under);
    // fine radial struts under the saucer, tilting toward the axis at the bottom
    for (let s = 0; s < 12; s++) {
      const a = (s / 12) * Math.PI * 2;
      const br = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.05, 1.35, 4), steel);
      br.position.set(ox + Math.cos(a) * 1.35, deckY - 0.75, oz + Math.sin(a) * 1.35);
      br.rotation.z = Math.cos(a) * 0.42;
      br.rotation.x = -Math.sin(a) * 0.42;
      g.add(br);
    }
    // narrow ivory-gold light ring
    const ring = new THREE.Mesh(new THREE.TorusGeometry(2.75, 0.06, 6, 32), goldRing);
    ring.rotation.x = Math.PI / 2;
    ring.position.set(ox, deckY + 0.35, oz);
    g.add(ring);
  });
  /* ---------- rooftop mast + interlocking rings on tallest deck ---------- */
  const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.1, 2.6, 6), steel);
  mast.position.set(0, 51.3, 0);
  g.add(mast);
  const ringMat = new THREE.MeshStandardMaterial({ color: 0xd8dde2, roughness: 0.3, metalness: 0.9 });
  for (let i = 0; i < 3; i++) {
    const r = new THREE.Mesh(new THREE.TorusGeometry(0.55, 0.05, 6, 24), ringMat);
    r.position.set(-0.5 + i * 0.5, 52.7, 0);
    r.rotation.y = i * 0.5;
    g.add(r);
  }

  g.setGlow = (v) => {
    glass.emissiveIntensity = v * 0.9;
    goldRing.emissiveIntensity = v * 2.2;
  };
  return g;
}
