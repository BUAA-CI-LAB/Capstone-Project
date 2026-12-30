// palace_craft.js — M5b painted timber craft: real dougong, column height
// shading, bronze feet + post-base contact shadows. (Roof ornament lives in
// palace_detail.js; no duplicate roof code here.)
import * as THREE from 'three';
import { instanced, makeCanvasTexture } from '../geo_kit.js';

function mat(color, rough = 0.5, extra = {}) {
  return new THREE.MeshStandardMaterial({ color, roughness: rough, metalness: 0.1, ...extra });
}

/* ---------- real dougong: lapis lower arms, bottle-green diagonal blocks
   rising into wider gilded beam ends, deep shadow line behind.
   Alternating directions, stepping forward out of the facade as they rise.
   All blocks project OUTSIDE the beam face (z offset >= 0.22). ---------- */
export function buildDougong(g, mGold, mTeal, mLapis, positions, yBase, out) {
  const armGeo = new THREE.BoxGeometry(0.66, 0.15, 0.22);
  const blockGeo = new THREE.BoxGeometry(0.30, 0.30, 0.30);
  const beamGeo = new THREE.BoxGeometry(0.52, 0.15, 0.20);
  const shadowGeo = new THREE.BoxGeometry(0.56, 0.05, 0.07);
  const arms = [], blocks = [], beams = [], shadows = [];
  for (const [x, z, alt] of positions) {
    const outDir = z >= 0 ? 1 : -1; // always project OUT of the facade
    for (let t = 0; t < 3; t++) {
      const y = yBase + t * 0.34;
      const outZ = 0.24 + t * 0.24; // step forward as brackets rise
      const dir = alt ? 1 : -1; // lateral variation of the diagonal block
      arms.push({ x, y, z: z + outDir * outZ });
      blocks.push({ x: x + dir * 0.30, y: y + 0.17, z: z + outDir * (outZ + 0.16), ry: dir * 0.62 });
      beams.push({ x, y: y + 0.31, z: z + outDir * (outZ + 0.34) });
      shadows.push({ x, y: y - 0.10, z: z + outDir * outZ });
    }
  }
  out.push(instanced(armGeo, mLapis, arms));
  out.push(instanced(blockGeo, mTeal, blocks));
  out.push(instanced(beamGeo, mGold, beams));
  out.push(instanced(shadowGeo, mat(0x140d08, 0.95), shadows));
}

/* ---------- column height shading: soft contact darkening at the foot,
   luminous core, strong shade under the eave (8+ gradient stops) ---------- */
export function columnShadeTexture() {
  return makeCanvasTexture(64, (ctx, s) => {
    const gr = ctx.createLinearGradient(0, s, 0, 0);
    gr.addColorStop(0.00, '#4a120c');
    gr.addColorStop(0.08, '#5e150e');
    gr.addColorStop(0.20, '#8a241a');
    gr.addColorStop(0.42, '#a83222');
    gr.addColorStop(0.55, '#b03a26');
    gr.addColorStop(0.70, '#8a241a');
    gr.addColorStop(0.88, '#54140d');
    gr.addColorStop(1.00, '#38100a');
    ctx.fillStyle = gr;
    ctx.fillRect(0, 0, s, s);
  }, { srgb: true });
}

/* ---------- bronze column feet + subtle post-base contact shadows ---------- */
export function columnFeet(g, mBronze, posts, deckY) {
  const footGeo = new THREE.CylinderGeometry(0.52, 0.60, 0.22, 14);
  g.add(instanced(footGeo, mBronze, posts.map(p => ({ x: p.x, y: deckY + 0.39, z: p.z })))); // on top of the short plinth
  const blob = makeCanvasTexture(128, (ctx, s) => {
    const gr = ctx.createRadialGradient(s / 2, s / 2, 4, s / 2, s / 2, s / 2);
    gr.addColorStop(0, 'rgba(0,0,0,0.40)');
    gr.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = gr;
    ctx.fillRect(0, 0, s, s);
  });
  const mBlob = new THREE.MeshBasicMaterial({ map: blob, transparent: true, depthWrite: false });
  const blobGeo = new THREE.PlaneGeometry(1.5, 1.5);
  blobGeo.rotateX(-Math.PI / 2);
  g.add(instanced(blobGeo, mBlob, posts.map(p => ({ x: p.x, y: deckY + 0.012, z: p.z }))));
}
