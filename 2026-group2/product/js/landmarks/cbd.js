// cbd.js — Guomao CBD cluster: China Zun, CCTV HQ, China World Twin Towers,
// Guomao interchange, background office fabric.
import * as THREE from 'three';
import { buildChinaZun } from './china_zun.js';
import { buildCCTV } from './cctv.js';
import { buildCWT } from './cwt.js';
import { buildInterchange } from './interchange.js';
import { contactShadow, lightPool, planter, hedgeRow, bollards } from './street.js';

// shared street group: furniture, contact shadows, pools of light, planting
function buildStreet(atmosphere) {
  const g = new THREE.Group();
  g.name = 'cbd_street';
  // paving transition: darker granite apron around the four tower feet
  const apron = new THREE.Mesh(
    new THREE.BoxGeometry(70, 0.12, 52),
    new THREE.MeshStandardMaterial({ color: 0x6f6d68, roughness: 0.95 })
  );
  apron.position.set(88, 0.06, -26);
  apron.receiveShadow = true;
  g.add(apron);
  // light granite plaza slab in front of CCTV (visible at .48)
  const plaza = new THREE.Mesh(
    new THREE.BoxGeometry(44, 0.1, 26),
    new THREE.MeshStandardMaterial({ color: 0x9a968e, roughness: 0.9 })
  );
  plaza.position.set(55, 0.05, -14);
  plaza.receiveShadow = true;
  g.add(plaza);
  // paving joint strips across the plaza
  const joint = new THREE.MeshStandardMaterial({ color: 0x55534e, roughness: 0.95 });
  for (let i = 0; i < 4; i++) {
    const j = new THREE.Mesh(new THREE.BoxGeometry(44, 0.02, 0.25), joint);
    j.position.set(55, 0.12, -24 + i * 7); // top .13, just above the .12 apron
    g.add(j);
  }
  // short service drives (dark asphalt strips, top ~.14 above apron)
  const drive = new THREE.MeshStandardMaterial({ color: 0x3c3e42, roughness: 0.9 });
  const d1 = new THREE.Mesh(new THREE.BoxGeometry(46, 0.06, 5), drive);
  d1.position.set(88, 0.11, -4);
  const d2 = new THREE.Mesh(new THREE.BoxGeometry(5, 0.06, 34), drive);
  d2.position.set(118, 0.11, -22);
  g.add(d1, d2);
  // planted strips along the apron edges
  g.add(hedgeRow(56, -2, 120, -2, 14));
  g.add(hedgeRow(56, -50, 120, -50, 14));
  // low stone planters at the tower feet
  g.add(planter(74, -14, 5, 2));
  g.add(planter(98, -14, 5, 2));
  g.add(planter(74, -40, 5, 2));
  g.add(planter(98, -40, 5, 2));
  // tidy planting rows around the building feet
  g.add(hedgeRow(100, -12, 116, -12, 6));
  g.add(hedgeRow(112, -40, 128, -40, 6));
  g.add(hedgeRow(78, -32, 94, -32, 6));
  // bollards / lanterns along the main approach
  const headMat = new THREE.MeshStandardMaterial({
    color: 0xffd9a0, emissive: 0xffb066, emissiveIntensity: 0, roughness: 0.4,
  });
  const pts = [];
  for (let i = 0; i < 7; i++) pts.push([62 + i * 9, -6.5]);
  g.add(bollards(pts, headMat));
  // lantern row flanking the CCTV plaza approach
  const pts2 = [];
  for (let i = 0; i < 5; i++) { pts2.push([40 + i * 8, -4]); pts2.push([40 + i * 8, -24]); }
  g.add(bollards(pts2, headMat));
  // feathered contact shadows under the four landmark towers
  g.add(contactShadow(86, -24, 26, 26, 0.4));
  g.add(contactShadow(55, -31, 38, 34, 0.35));
  g.add(contactShadow(108, -6, 16, 16, 0.4));
  g.add(contactShadow(120, -33, 16, 16, 0.4));
  // warm pools of light at the entries
  const pools = [
    lightPool(86, -12, 14, 5, 1),
    lightPool(108, 2, 10, 4, 0.9),
    lightPool(120, -25, 10, 4, 0.9),
    lightPool(55, -20, 12, 4, 0.8),
  ];
  for (const p of pools) g.add(p);
  const apply = () => {
    const m = atmosphere ? atmosphere.mode : 'dusk';
    const k = m === 'night' ? 1 : m === 'dusk' ? 0.45 : 0.0;
    headMat.emissiveIntensity = m === 'night' ? 1.4 : m === 'dusk' ? 0.5 : 0;
    for (const p of pools) p.material.opacity = 0.38 * k * p.userData.poolIntensity;
  };
  apply();
  if (atmosphere) atmosphere.onModeChange(apply);
  return g;
}

export function buildCBD(scene, registerLandmark, atmosphere) {
  const g = new THREE.Group();
  g.name = 'cbd';
  g.add(buildChinaZun(atmosphere));
  g.add(buildCCTV(atmosphere));
  g.add(buildCWT(atmosphere));
  const ix = buildInterchange(atmosphere);
  g.add(ix);
  g.add(buildStreet(atmosphere));
  scene.add(g);
  registerLandmark('cbd', g, ix.update);
  return g;
}
