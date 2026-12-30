import * as THREE from 'three';
import { glass } from './glass.js';

// Study 07 · Glazed slanted volume.
// prism(lower, upper, spacing = 5, seed = 1) -> closed Mesh
// One unsegmented BoxGeometry, deformed in place into two stacked
// slanted sections (lower / upper) with a baked graphite diagrid.

const diagridCache = new Map();

// Bake two crossing ±45° graphite line families onto the glass map.
function diagridMaterial(spacing, seed) {
  const key = seed + ':' + spacing;
  if (diagridCache.has(key)) return diagridCache.get(key);
  const mat = glass(46, 54, seed);
  const map = mat.map;
  const c = map.image;
  const g = c.getContext('2d');
  const W = c.width, H = c.height; // 1024 x 2048, 42.67 px per world unit
  const pitch = spacing * (W / 24); // px between parallel lines
  const draw = (slope) => {
    for (let b = -H; b <= W + H; b += pitch) {
      // line: y = slope * x + b, full horizontal range; canvas clips
      g.strokeStyle = 'rgba(190,200,212,0.55)';
      g.lineWidth = 9;
      g.beginPath(); g.moveTo(0, slope * 0 + b); g.lineTo(W, slope * W + b); g.stroke();
      g.strokeStyle = 'rgba(16,19,24,0.9)';
      g.lineWidth = 6;
      g.beginPath(); g.moveTo(0, slope * 0 + b); g.lineTo(W, slope * W + b); g.stroke();
    }
  };
  draw(1);
  draw(-1);
  map.wrapS = map.wrapT = THREE.RepeatWrapping;
  mat.emissiveMap.wrapS = mat.emissiveMap.wrapT = THREE.RepeatWrapping;
  // slightly paler silvery slate for the CCTV facade
  mat.color = new THREE.Color(0xdfe4ea);
  mat.needsUpdate = true;
  map.needsUpdate = true;
  diagridCache.set(key, mat);
  return mat;
}

function cornerHeight(elev, xNeg, zNeg) {
  if (typeof elev === 'number') return elev;
  if (xNeg && zNeg) return elev[0]; // NW
  if (!xNeg && zNeg) return elev[1]; // NE
  if (!xNeg && !zNeg) return elev[2]; // SE
  return elev[3]; // SW
}

export function prism(lower, upper, spacing = 5, seed = 1) {
  const geo = new THREE.BoxGeometry(1, 1, 1);
  const pos = geo.attributes.position;
  const uv = geo.attributes.uv;
  const nrm = geo.attributes.normal;
  const v = new THREE.Vector3();

  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i);
    const ox = v.x, oy = v.y, oz = v.z;
    const oU = uv.getX(i);
    const nx = nrm.getX(i), nz = nrm.getZ(i);
    const lowerSec = oy < 0;
    const [minX, maxX, minZ, maxZ, elev] = lowerSec ? lower : upper;
    const xNeg = ox < 0, zNeg = oz < 0;
    const x = xNeg ? minX : maxX;
    const z = zNeg ? minZ : maxZ;
    const y = cornerHeight(elev, xNeg, zNeg);
    // wall width: X-normal walls run along Z, Z-normal walls along X
    const width = Math.abs(nx) > 0.5 ? (maxZ - minZ) : (maxX - minX);
    pos.setXYZ(i, x, y, z);
    uv.setXY(i, oU * (width / 24), Math.abs(y) / 48);
  }
  geo.computeVertexNormals();

  const steel = new THREE.MeshStandardMaterial({
    color: 0x2b2f34, roughness: 0.5, metalness: 0.7,
  });
  const glaze = diagridMaterial(spacing, seed);
  const mesh = new THREE.Mesh(geo, [glaze, glaze, steel, steel, glaze, glaze]);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}
