// urban_base.js — dense procedural Beijing fabric: ground map, boulevards,
// instanced buildings, trees, street lights, traffic.
import * as THREE from 'three';
import { rng, makeCanvasTexture, marblePavingTexture } from './geo_kit.js';
import { leafCanopy } from './leaf_kit.js';

const PLOTS = [
  { x0: 38, x1: 136, z0: -66, z1: 21 },   // CBD
];
const LOWZONES = [
  { x0: 43, x1: 132, z0: 22, z1: 115 },
  { x0: -146, x1: -28, z0: -16, z1: 52 },
];
const EXT = 900; // ground half-extent
const GRID = 24; // block size

function inPlot(x, z, pad = 4) {
  return PLOTS.some(p => x > p.x0 - pad && x < p.x1 + pad && z > p.z0 - pad && z < p.z1 + pad);
}
function inLowZone(x, z) {
  return LOWZONES.some(p => x > p.x0 && x < p.x1 && z > p.z0 && z < p.z1);
}

/* ---------------- ground canvas map ---------------- */
function paintGround(ctx, S) {
  const r = rng(1234);
  const W = EXT * 2;
  const px = S / W;
  const X = x => (x + EXT) * px;
  const Z = z => (z + EXT) * px;
  // base asphalt-concrete
  ctx.fillStyle = '#8f8c84';
  ctx.fillRect(0, 0, S, S);
  // block paving tint (subtle, low contrast)
  for (let bx = -EXT; bx < EXT; bx += GRID) {
    for (let bz = -EXT; bz < EXT; bz += GRID) {
      const v = 142 + Math.floor(r() * 10);
      ctx.fillStyle = `rgba(${v},${v - 2},${v - 6},0.35)`;
      ctx.fillRect(X(bx + 3), Z(bz + 3), (GRID - 6) * px, (GRID - 6) * px);
    }
  }
  // fine asphalt grain
  for (let i = 0; i < 9000; i++) {
    const v = 120 + Math.floor(r() * 60);
    ctx.fillStyle = `rgba(${v},${v},${v - 4},0.18)`;
    ctx.fillRect(r() * S, r() * S, 1.5, 1.5);
  }
  // parks (patchy green)
  for (let i = 0; i < 60; i++) {
    const x = (r() - 0.5) * 2 * (EXT - 60), z = (r() - 0.5) * 2 * (EXT - 60);
    if (inPlot(x, z, 10)) continue;
    const w = 20 + r() * 40, h = 20 + r() * 40;
    ctx.fillStyle = `rgb(${70 + r() * 20},${95 + r() * 25},${60 + r() * 15})`;
    ctx.beginPath();
    ctx.ellipse(X(x), Z(z), w * px, h * px, r() * 3, 0, 6.283);
    ctx.fill();
  }
  // fine road grid
  ctx.fillStyle = '#55534e';
  for (let g = -EXT; g <= EXT; g += GRID) {
    ctx.fillRect(X(g - 2.2), 0, 4.4 * px, S);
    ctx.fillRect(0, Z(g - 2.2), S, 4.4 * px);
  }
  // lane dashes on fine grid
  ctx.strokeStyle = 'rgba(230,225,205,0.5)';
  ctx.lineWidth = Math.max(1, 0.35 * px);
  ctx.setLineDash([3 * px, 3 * px]);
  for (let g = -EXT; g <= EXT; g += GRID) {
    ctx.beginPath(); ctx.moveTo(X(g), 0); ctx.lineTo(X(g), S); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, Z(g)); ctx.lineTo(S, Z(g)); ctx.stroke();
  }
  ctx.setLineDash([]);
  // Chang'an boulevard: broad, divided, tree-lined, z = 12
  const cz = 12;
  ctx.fillStyle = '#4c4a46';
  ctx.fillRect(0, Z(cz - 11), S, 22 * px);
  // median
  ctx.fillStyle = '#6d7a5a';
  ctx.fillRect(0, Z(cz - 1.6), S, 3.2 * px);
  // sidewalks
  ctx.fillStyle = '#9a968c';
  ctx.fillRect(0, Z(cz - 13.5), S, 2.5 * px);
  ctx.fillRect(0, Z(cz + 11), S, 2.5 * px);
  // double yellow center + white lane lines
  ctx.strokeStyle = '#c8a83c'; ctx.lineWidth = Math.max(1, 0.4 * px);
  ctx.beginPath(); ctx.moveTo(0, Z(cz - 0.5)); ctx.lineTo(S, Z(cz - 0.5)); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(0, Z(cz + 0.5)); ctx.lineTo(S, Z(cz + 0.5)); ctx.stroke();
  ctx.strokeStyle = 'rgba(235,230,215,0.55)';
  for (const off of [-6.5, 6.5]) {
    ctx.setLineDash([4 * px, 4 * px]);
    ctx.beginPath(); ctx.moveTo(0, Z(cz + off)); ctx.lineTo(S, Z(cz + off)); ctx.stroke();
  }
  ctx.setLineDash([]);
  // central axis x=0 (north-south)
  ctx.fillStyle = '#504e4a';
  ctx.fillRect(X(-4), 0, 8 * px, S);
  ctx.strokeStyle = 'rgba(230,225,205,0.45)';
  ctx.setLineDash([3 * px, 3 * px]);
  ctx.beginPath(); ctx.moveTo(X(0), 0); ctx.lineTo(X(0), S); ctx.stroke();
  ctx.setLineDash([]);
  // crossings at Chang'an x grid
  for (let g = -EXT; g <= EXT; g += GRID) {
    if (Math.abs(g) < 8) continue;
    ctx.fillStyle = 'rgba(235,230,215,0.5)';
    for (let s = 0; s < 5; s++) {
      ctx.fillRect(X(g - 3 + s * 1.3), Z(cz - 9), 0.7 * px, 18 * px);
    }
  }
}

/* ---------------- building facade atlas ----------------
   One atlas tile = one building face: 10 window columns x 12 floors.
   Day and night textures share the exact same window rectangles so the
   emissive mask aligns pixel-for-pixel with the color map. */
const ATLAS_COLS = 10, ATLAS_ROWS = 12;
function paintFacade(ctx, S) {
  const r = rng(77);
  const cw = S / ATLAS_COLS, ch = S / ATLAS_ROWS;
  // concrete mullion base
  ctx.fillStyle = '#9a968e';
  ctx.fillRect(0, 0, S, S);
  for (let i = 0; i < ATLAS_COLS; i++) {
    for (let j = 0; j < ATLAS_ROWS; j++) {
      // slightly inset ribbon window with thin spandrel band
      const wx = i * cw + cw * 0.08, wy = j * ch + ch * 0.10;
      const ww = cw * 0.84, wh = ch * 0.58;
      // rich dark blue glass in varying tones
      const g = 96 + Math.floor(r() * 30);
      ctx.fillStyle = `rgb(${g - 34},${g - 16},${g + 22})`;
      ctx.fillRect(wx, wy, ww, wh);
      // faint diagonal glass highlight
      ctx.fillStyle = 'rgba(255,255,255,0.08)';
      ctx.fillRect(wx, wy, ww * 0.3, wh);
      // thin internal mullions
      ctx.fillStyle = 'rgba(60,62,66,0.85)';
      ctx.fillRect(wx + ww * 0.33, wy, Math.max(1, cw * 0.018), wh);
      ctx.fillRect(wx + ww * 0.66, wy, Math.max(1, cw * 0.018), wh);
      // darker strip along upper edge of each window
      ctx.fillStyle = 'rgba(38,40,46,0.9)';
      ctx.fillRect(wx, wy, ww, Math.max(1, ch * 0.045));
      // deep spandrel band under each window
      ctx.fillStyle = 'rgba(52,50,48,0.8)';
      ctx.fillRect(wx, wy + wh, ww, ch * 0.16);
    }
  }
  // a few reflected streaks down the building
  for (let k = 0; k < 4; k++) {
    const sx = r() * S, sw = 2 + r() * 5;
    const grad = ctx.createLinearGradient(0, 0, 0, S);
    grad.addColorStop(0, 'rgba(255,255,255,0)');
    grad.addColorStop(0.3 + r() * 0.4, 'rgba(255,255,255,0.05)');
    grad.addColorStop(1, 'rgba(255,255,255,0)');
    ctx.fillStyle = grad;
    ctx.fillRect(sx, 0, sw, S);
  }
}
function paintFacadeNight(ctx, S) {
  const r = rng(99);
  const cw = S / ATLAS_COLS, ch = S / ATLAS_ROWS;
  ctx.fillStyle = '#000000';
  ctx.fillRect(0, 0, S, S);
  for (let i = 0; i < ATLAS_COLS; i++) {
    for (let j = 0; j < ATLAS_ROWS; j++) {
      const wx = i * cw + cw * 0.08, wy = j * ch + ch * 0.10;
      const ww = cw * 0.84, wh = ch * 0.58;
      // sparse, subdued office lights: mostly neutral/cool, few warm
      const roll = r();
      if (roll < 0.10) {
        // neutral grey-white offices
        const v = 150 + Math.floor(r() * 40);
        ctx.fillStyle = `rgba(${v},${v},${v - 10},0.55)`;
        ctx.fillRect(wx, wy, ww, wh);
      } else if (roll < 0.17) {
        // cool blue offices
        ctx.fillStyle = 'rgba(170,195,235,0.5)';
        ctx.fillRect(wx, wy, ww, wh);
      } else if (roll < 0.21) {
        // a few warm offices, dimmer than before
        const warm = 170 + Math.floor(r() * 30);
        ctx.fillStyle = `rgba(255,${warm},${warm * 0.6},0.45)`;
        ctx.fillRect(wx, wy, ww, wh);
      }
    }
  }
}

/* ---------------- main builder ---------------- */
export function buildUrbanBase(scene, atmosphere, renderer) {
  const group = new THREE.Group();
  group.name = 'urban_base';
  const r = rng(2024);

  // ground
  const groundTex = makeCanvasTexture(2048, paintGround, { srgb: true, anisotropy: 8 });
  const ground = new THREE.Mesh(
    new THREE.PlaneGeometry(EXT * 2, EXT * 2),
    new THREE.MeshStandardMaterial({ map: groundTex, roughness: 0.95, metalness: 0 })
  );
  ground.rotation.x = -Math.PI / 2;
  ground.receiveShadow = true;
  group.add(ground);

  // marble plaza in the three reserved plots
  const plazaTex = marblePavingTexture(5, 512);
  plazaTex.repeat.set(14, 14);
  const plazaMat = new THREE.MeshStandardMaterial({ map: plazaTex, roughness: 0.85, metalness: 0.02 });
  for (const p of PLOTS) {
    const w = p.x1 - p.x0, d = p.z1 - p.z0;
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, d), plazaMat);
    m.rotation.x = -Math.PI / 2;
    m.position.set((p.x0 + p.x1) / 2, 0.02, (p.z0 + p.z1) / 2);
    m.receiveShadow = true;
    group.add(m);
  }

  // facade materials: single shared material, per-instance tone variation
  const facadeTex = makeCanvasTexture(512, paintFacade, { srgb: true, anisotropy: 4 });
  const facadeNightTex = makeCanvasTexture(512, paintFacadeNight, { srgb: true, anisotropy: 4 });
  const facadeMats = [new THREE.MeshStandardMaterial({ map: facadeTex, roughness: 0.85, metalness: 0.05 })];
  const facadeNightMats = [new THREE.MeshStandardMaterial({
    map: facadeTex, roughness: 0.85, metalness: 0.05,
    emissive: 0xffd9a0, emissiveMap: facadeNightTex, emissiveIntensity: 0,
  })];
  const facadeDuskMats = [new THREE.MeshStandardMaterial({
    map: facadeTex, roughness: 0.85, metalness: 0.05,
    emissive: 0xffd9a0, emissiveMap: facadeNightTex, emissiveIntensity: 0.35,
  })];
  const roofMat = new THREE.MeshStandardMaterial({ color: 0x3c3a38, roughness: 0.95, metalness: 0.02 });
  const roofMat2 = new THREE.MeshStandardMaterial({ color: 0x4a4642, roughness: 0.95, metalness: 0.02 });



  // building placement: one main slab or a pair on separated lots, no overlap
  const boxGeo = new THREE.BoxGeometry(1, 1, 1);
  boxGeo.translate(0, 0.5, 0);
  const roofGeo = new THREE.BoxGeometry(1, 1, 1);
  const transforms = [], roofTransforms = [];
  const roofTall = [];
  // spatial buckets: every earlier building whose center could overlap the
  // candidate lives in the candidate's cell or one of its eight neighbors
  // (GRID 24 >= max side 16, rotations are multiples of 90 degrees).
  const buckets = new Map();
  const cellKey = (cx, cz) => cx + 100000 + ',' + (cz + 100000);
  const satOverlap = (x, z, w, d, ry, b) => {
    // SAT test of two rotated rectangles
    const c1x = Math.cos(ry), s1x = Math.sin(ry), c2x = Math.cos(b.ry), s2x = Math.sin(b.ry);
    const hw1 = w / 2, hd1 = d / 2, hw2 = b.w / 2, hd2 = b.d / 2;
    const dx = x - b.x, dz = z - b.z;
    const axes = [[c1x, s1x], [-s1x, c1x], [c2x, s2x], [-s2x, c2x]];
    for (const [ax, az] of axes) {
      const proj1 = Math.abs(dx * ax + dz * az);
      const r1 = hw1 * Math.abs(c1x * ax + s1x * az) + hd1 * Math.abs(-s1x * ax + c1x * az);
      const r2 = hw2 * Math.abs(c2x * ax + s2x * az) + hd2 * Math.abs(-s2x * ax + c2x * az);
      if (proj1 > r1 + r2) return false;
    }
    return true;
  };
  const overlaps = (x, z, w, d, ry) => {
    const cx = Math.floor(x / GRID), cz = Math.floor(z / GRID);
    for (let ix = cx - 1; ix <= cx + 1; ix++) {
      for (let iz = cz - 1; iz <= cz + 1; iz++) {
        const cell = buckets.get(cellKey(ix, iz));
        if (!cell) continue;
        for (const b of cell) if (satOverlap(x, z, w, d, ry, b)) return true;
      }
    }
    return false;
  };
  const registerPlaced = b => {
    const k = cellKey(Math.floor(b.x / GRID), Math.floor(b.z / GRID));
    let cell = buckets.get(k);
    if (!cell) { cell = []; buckets.set(k, cell); }
    cell.push(b);
  };
  const nearLandmark = (x, z) =>
    (x > -56 && x < 56 && z > -52 && z < 21) ||          // palace + immediately behind
    (x > -152 && x < -22 && z > -165 && z < -106);      // behind stadium
  for (let bx = -EXT + GRID; bx < EXT; bx += GRID) {
    for (let bz = -EXT + GRID; bz < EXT; bz += GRID) {
      const cx = bx + GRID / 2, cz = bz + GRID / 2;
      if (inPlot(cx, cz, 2)) continue;
      // protect the wide avenue along z=12
      if (Math.abs(cz - 12) < 15) continue;
      // planted block instead of buildings
      if (r() < 0.10) continue;
      const pair = r() < 0.45;
      const lots = pair
        ? [[cx - (GRID / 4) * (0.5 + r() * 0.3), cz], [cx + (GRID / 4) * (0.5 + r() * 0.3), cz]]
        : [[cx + (r() - 0.5) * 3, cz + (r() - 0.5) * 3]];
      for (const [lx, lz] of lots) {
        if (inPlot(lx, lz, 1)) continue;
        // keep clear of future phone camera near (96,34,141)
        if (Math.hypot(lx - 96, lz - 141) < 18) continue;
        const setback = 2.5 + r() * 2;
        const w = Math.min(GRID - 2 * setback, pair ? 5 + r() * 6 : 7 + r() * 9);
        const d = Math.min(GRID - 2 * setback, 7 + r() * 9);
        const ry = r() < 0.85 ? 0 : Math.PI / 2;
        if (overlaps(lx, lz, w, d, ry)) continue;
        // reject any building whose full rotated footprint crosses the
        // central boulevard (X -4..4), the wide avenue (Z 1..23) or a PLOT
        const sw = ry ? d / 2 : w / 2, sd = ry ? w / 2 : d / 2;
        if (lx + sw > -4.25 && lx - sw < 4.25) continue;
        if (lz + sd > 0.75 && lz - sd < 23.25) continue;
        if (PLOTS.some(p => lx + sw > p.x0 - 0.25 && lx - sw < p.x1 + 0.25 &&
                            lz + sd > p.z0 - 0.25 && lz - sd < p.z1 + 0.25)) continue;
        let maxH = 14 + r() * 26;
        const distC = Math.hypot(lx, lz);
        if (nearLandmark(lx, lz)) maxH = Math.min(maxH, 4 + r() * 4); // mostly low 4..8
        else if (distC < 160) maxH = Math.min(maxH, 10 + r() * 14);
        if (inLowZone(lx, lz)) maxH = Math.min(maxH, 6);
        if (distC > 500) maxH = Math.min(maxH, 8 + r() * 10);
        let h = 4 + r() * maxH;
        // low zones behind monuments: cap final height after adding base 4
        if (inLowZone(lx, lz) || nearLandmark(lx, lz)) h = Math.min(h, 4 + maxH);
        // low surrounding neighborhoods: cap final height at 6 after base
        if (Math.abs(lx) > 64 && Math.abs(lx) < 136 && lz > 38 && lz < 129) h = Math.min(h, 6);
        // keep the background skyline low in the sightline through the CCTV opening
        if (lx > -12 && lx < 76 && lz > -245 && lz < -66) h = Math.min(h, 9);
        registerPlaced({ x: lx, z: lz, w, d, ry });
        transforms.push({ x: lx, y: 0, z: lz, ry, sx: w, sy: h, sz: d });
        const rh = 0.5 + r() * 0.4;
        roofTransforms.push({ x: lx, y: h, z: lz, ry, sx: w * 0.92, sy: rh, sz: d * 0.92 });
        if (h > 20) roofTall.push({ x: lx, y: h + rh, z: lz, ry, sx: w * 0.5, sy: 0.8, sz: d * 0.5 });
      }
    }
  }
  const bldgs = new THREE.InstancedMesh(boxGeo, facadeDuskMats[0], transforms.length);
  const roofs = new THREE.InstancedMesh(roofGeo, roofMat, roofTransforms.length);
  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), p = new THREE.Vector3(), s = new THREE.Vector3();
  const eul = new THREE.Euler();
  const setM = (mesh, arr) => {
    arr.forEach((t, i) => {
      p.set(t.x, t.y, t.z);
      eul.set(0, t.ry || 0, 0); q.setFromEuler(eul);
      s.set(t.sx, t.sy, t.sz);
      m4.compose(p, q, s);
      mesh.setMatrixAt(i, m4);
    });
    mesh.instanceMatrix.needsUpdate = true;
  };
  setM(bldgs, transforms);
  setM(roofs, roofTransforms);
  bldgs.castShadow = bldgs.receiveShadow = true;
  roofs.castShadow = roofs.receiveShadow = true;
  group.add(bldgs, roofs);

  // per-instance UV scale + offset via onBeforeCompile:
  // one atlas repeat = 10 cols x 12 floors over ~36 x 56 world units.
  // Both vMapUv and vEmissiveMapUv get the SAME transform so the night
  // light mask stays pixel-aligned with the day facade.
  const uvScaleArr = new Float32Array(transforms.length * 4);
  const toneCol = new THREE.Color();
  const tonePalette = [0x9aa4b0, 0xb8bcc0, 0xc2b8a4, 0x8a8f96]; // blue-grey, silver, sandstone, slate
  transforms.forEach((t, i) => {
    // one atlas repeat = 10.8 units wide x 12.6 units high (10 cols x 12 floors)
    // each window column ~1.08u, each floor ~1.05u; round to whole counts
    const cols = Math.max(1, Math.round(t.sx / 1.08));
    const floors = Math.max(1, Math.round(t.sy / 1.05));
    // vMapUv is 0..1 over the face; multiply by (cols/10, floors/12) so the
    // atlas tiles exactly cols x floors times across the building face.
    uvScaleArr[i * 4] = cols / ATLAS_COLS;
    uvScaleArr[i * 4 + 1] = floors / ATLAS_ROWS;
    uvScaleArr[i * 4 + 2] = Math.floor((i * 0.37) % ATLAS_COLS) / ATLAS_COLS;   // whole column offset
    uvScaleArr[i * 4 + 3] = Math.floor((i * 0.61) % ATLAS_ROWS) / ATLAS_ROWS;   // whole floor offset
    toneCol.setHex(tonePalette[i % tonePalette.length]);
    // taper tone darker toward the bottom to anchor walls
    toneCol.multiplyScalar(0.82 + 0.18 * Math.min(1, t.sy / 30));
    bldgs.setColorAt(i, toneCol);
  });
  const uvScaleAttr = new THREE.InstancedBufferAttribute(uvScaleArr, 4);
  boxGeo.setAttribute('aUvScale', uvScaleAttr);
  if (bldgs.instanceColor) bldgs.instanceColor.needsUpdate = true;
  const patchFacadeMat = (mat) => {
    mat.onBeforeCompile = (shader) => {
      shader.vertexShader = shader.vertexShader
        .replace('#include <common>', '#include <common>\nattribute vec4 aUvScale;')
        .replace('#include <uv_vertex>', `#include <uv_vertex>
        #ifdef USE_MAP
          vMapUv = vMapUv * aUvScale.xy + aUvScale.zw;
        #endif
        #ifdef USE_EMISSIVEMAP
          vEmissiveMapUv = vEmissiveMapUv * aUvScale.xy + aUvScale.zw;
        #endif`);
    };
    mat.customProgramCacheKey = () => 'facade-uvscale';
  };
  facadeMats.forEach(patchFacadeMat);
  facadeNightMats.forEach(patchFacadeMat);
  facadeDuskMats.forEach(patchFacadeMat);
  // varied low cooling / lift housings on larger roofs
  if (roofTall.length) {
    const housingSpecs = [];
    roofTall.forEach((t, i) => {
      const n = 1 + (i % 3);
      for (let k = 0; k < n; k++) {
        const hw = 1.2 + r() * 1.6, hd = 1.2 + r() * 1.6, hh = 0.7 + r() * 0.9;
        housingSpecs.push({
          x: t.x + (r() - 0.5) * t.sx * 0.5, y: t.y, z: t.z + (r() - 0.5) * t.sz * 0.5,
          ry: r() < 0.5 ? 0 : Math.PI / 2, sx: hw, sy: hh, sz: hd,
        });
      }
    });
    const housings = new THREE.InstancedMesh(roofGeo, roofMat2, housingSpecs.length);
    setM(housings, housingSpecs);
    group.add(housings);
  }

  // trees: instanced cones + trunks along boulevards, parks, tree alleys
  const treeSpots = [];
  for (let x = -EXT + 10; x < EXT; x += 9) {
    if (inPlot(x, 12, 0)) continue;
    treeSpots.push([x, 12 - 12.6], [x, 12 + 12.6]);
  }
  for (let z = -EXT + 10; z < EXT; z += 11) {
    if (inPlot(0, z, 0)) continue;
    treeSpots.push([-5.5, z], [5.5, z]);
  }
  for (let i = 0; i < 260; i++) {
    const x = (r() - 0.5) * 2 * (EXT - 40), z = (r() - 0.5) * 2 * (EXT - 40);
    if (inPlot(x, z, 6) || inLowZone(x, z)) continue;
    if (Math.abs(z - 12) < 14 || Math.abs(x) < 6) continue;
    treeSpots.push([x, z]);
  }
  // leafy plantings around Olympic Green + natural clusters bordering clear plots
  for (let i = 0; i < 160; i++) {
    const x = -132 + r() * 103, z = -12 + r() * 94;
    if (inPlot(x, z, 2)) continue;
    treeSpots.push([x, z]);
  }
  for (const p of PLOTS) {
    for (let i = 0; i < 26; i++) {
      const edge = Math.floor(r() * 4);
      const t = r();
      const x = edge < 2 ? p.x0 - 4 - r() * 6 : p.x1 + 4 + r() * 6;
      const z = edge < 2 ? p.z0 + t * (p.z1 - p.z0) : p.z0 - 4 - r() * 6;
      const x2 = edge >= 2 ? p.x0 + t * (p.x1 - p.x0) : x;
      const z2 = edge >= 2 ? p.z1 + 4 + r() * 6 : z;
      treeSpots.push([x2, z2]);
    }
  }
  const trunkGeo = new THREE.CylinderGeometry(0.14, 0.22, 2.6, 5);
  trunkGeo.translate(0, 1.3, 0);
  const trunkMat = new THREE.MeshStandardMaterial({ color: 0x5a4632, roughness: 0.95 });
  const trunks = new THREE.InstancedMesh(trunkGeo, trunkMat, treeSpots.length);
  const crownTones = [0x98bd83, 0xa3c08a, 0x8fb57e, 0x9db984, 0xb0c489, 0xa8bd7f];
  const cCol = new THREE.Color();
  const crownCenters = [];
  treeSpots.forEach(([x, z], i) => {
    const sc = 0.7 + r() * 0.7;
    const hf = 0.85 + r() * 0.4;
    p.set(x, 0, z); q.identity(); s.set(sc, sc * hf, sc);
    m4.compose(p, q, s);
    trunks.setMatrixAt(i, m4);
    cCol.setHex(crownTones[Math.floor(r() * crownTones.length)]);
    crownCenters.push({
      x, y: 2.6 * sc * hf * 0.76, z,
      w: 3.4 * sc, h: 3.2 * sc * hf,
      ry: r() * Math.PI, color: cCol.clone(),
    });
  });
  trunks.instanceMatrix.needsUpdate = true;
  trunks.castShadow = true;
  group.add(trunks, leafCanopy(crownCenters));

  // street lights along Chang'an (amber)
  const poleGeo = new THREE.CylinderGeometry(0.09, 0.12, 6, 5);
  poleGeo.translate(0, 3, 0);
  const lampGeo = new THREE.SphereGeometry(0.32, 8, 6);
  lampGeo.translate(0, 6.1, 0);
  const poleMat = new THREE.MeshStandardMaterial({ color: 0x2e2c2a, roughness: 0.6, metalness: 0.5 });
  const lampMat = new THREE.MeshStandardMaterial({ color: 0x332211, emissive: 0xffb050, emissiveIntensity: 0.4, roughness: 0.4 });
  lampMat.toneMapped = false; // keep amber lamps bright and readable at night
  const lampSpots = [];
  for (let x = -EXT + 20; x < EXT; x += 36) {
    if (inPlot(x, 12, 0)) continue;
    lampSpots.push([x, 12 - 10.5], [x, 12 + 10.5]);
  }
  const poles = new THREE.InstancedMesh(poleGeo, poleMat, lampSpots.length);
  const lamps = new THREE.InstancedMesh(lampGeo, lampMat, lampSpots.length);
  lampSpots.forEach(([x, z], i) => {
    p.set(x, 0, z); q.identity(); s.set(1, 1, 1);
    m4.compose(p, q, s);
    poles.setMatrixAt(i, m4); lamps.setMatrixAt(i, m4);
  });
  poles.instanceMatrix.needsUpdate = lamps.instanceMatrix.needsUpdate = true;
  group.add(poles, lamps);
  const lampProxy = { intensity: 0.5 };
  atmosphere.registerArtificial(lampProxy, { dusk: 0.5, day: 0, night: 2.2 });
  const lampUpdate = () => { lampMat.emissiveIntensity = lampProxy.intensity; };
  atmosphere.onArtificialChange(lampUpdate);

  // traffic: small cars on Chang'an, long axis along X travel, one direction per lane
  const carGeo = new THREE.BoxGeometry(1.22, 0.34, 0.49);
  carGeo.translate(0, 0.17, 0);
  const carMat = new THREE.MeshStandardMaterial({ color: 0x888888, roughness: 0.5, metalness: 0.4, emissive: 0xff9944, emissiveIntensity: 0.15 });
  const N = 42;
  const cars = new THREE.InstancedMesh(carGeo, carMat, N);
  const carState = [];
  for (let i = 0; i < N; i++) {
    const dir = i % 2 === 0 ? 1 : -1; // one direction per lane
    carState.push({
      x: (r() - 0.5) * 2 * EXT,
      lane: dir > 0 ? -6.5 : 6.5,
      v: (14 + r() * 10) * dir,
      c: new THREE.Color().setHSL(r(), 0.35, 0.45),
    });
    cars.setColorAt(i, carState[i].c);
  }
  cars.instanceColor.needsUpdate = true;
  cars.castShadow = true;
  group.add(cars);
  const carProxy = { intensity: 0.15 };
  atmosphere.registerArtificial(carProxy, { dusk: 0.15, day: 0, night: 0.6 });
  const carUpdate = () => { carMat.emissiveIntensity = carProxy.intensity; };
  atmosphere.onArtificialChange(carUpdate);

  function update(dt) {
    for (let i = 0; i < N; i++) {
      const c = carState[i];
      c.x += c.v * dt;
      if (c.x > EXT) c.x = -EXT;
      if (c.x < -EXT) c.x = EXT;
      // mask car instances in the future CBD plot (X 38..136)
      if (c.x > 38 && c.x < 136) {
        s.set(0, 0, 0);
      } else {
        s.set(1, 1, 1);
      }
      p.set(c.x, 0, 12 + c.lane);
      q.setFromEuler(eul.set(0, c.v > 0 ? 0 : Math.PI, 0));
      m4.compose(p, q, s);
      cars.setMatrixAt(i, m4);
    }
    cars.instanceMatrix.needsUpdate = true;
  }

  function onModeChange() {
    const mode = atmosphere.mode;
    bldgs.material = mode === 'night' ? facadeNightMats[0] : mode === 'dusk' ? facadeDuskMats[0] : facadeMats[0];
    // warm office lights: luminous at night, subtle at dusk, off in day
    facadeNightMats.forEach(m => { m.emissiveIntensity = mode === 'night' ? 0.38 : 0; });
    facadeDuskMats.forEach(m => { m.emissiveIntensity = mode === 'dusk' ? 0.08 : 0; });
    lampUpdate(); carUpdate();
  }
  atmosphere.onModeChange(onModeChange);
  onModeChange(); // apply initial mode immediately during setup

  scene.add(group);
  return { group, update, onModeChange };
}
