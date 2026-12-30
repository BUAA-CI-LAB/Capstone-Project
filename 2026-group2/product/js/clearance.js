// clearance.js — analytic wall clearance for the desktop flight controller (M5k).
// Lazy-cached static obstacles per district, world coordinates, inflated by a
// near-plane margin. No triangle traversal, no per-frame scene searches.
import * as THREE from 'three';

const MARGIN = 1.6; // extra clearance outside wall faces (covers near plane)
const FLOOR = { forbidden_city: 4, cbd: 5, olympic: 4.5 };

const _bb = new THREE.Box3();
const _bb2 = new THREE.Box3();
const _m = new THREE.Matrix4();

function boxFromAABB(min, max, out, pad = 0) {
  out.push({
    type: 'box',
    minX: min[0] - pad, minY: min[1] - pad, minZ: min[2] - pad,
    maxX: max[0] + pad, maxY: max[1] + pad, maxZ: max[2] + pad,
  });
}

function boxFromObject(obj, out) {
  _bb.setFromObject(obj);
  if (isFinite(_bb.min.x)) {
    out.push({
      type: 'box',
      minX: _bb.min.x, minY: _bb.min.y, minZ: _bb.min.z,
      maxX: _bb.max.x, maxY: _bb.max.y, maxZ: _bb.max.z,
    });
  }
}

// Slanted leg as thin vertical layers so the open slot between legs stays clear.
function slantedLeg(min, max, y0, y1, sx, sz, out, layers = 8) {
  const h = (y1 - y0) / layers;
  for (let i = 0; i < layers; i++) {
    const a = y0 + h * i, b = y0 + h * (i + 1);
    const ta = (a - y0) / (y1 - y0), tb = (b - y0) / (y1 - y0);
    out.push({
      type: 'box',
      minX: Math.min(min[0] + sx * ta, min[0] + sx * tb),
      minY: a, minZ: Math.min(min[2] + sz * ta, min[2] + sz * tb),
      maxX: Math.max(max[0] + sx * ta, max[0] + sx * tb),
      maxY: b, maxZ: Math.max(max[2] + sz * ta, max[2] + sz * tb),
    });
  }
}

function buildForbiddenCity(root) {
  const out = [];
  // measured static boxes for terrace and timber under taihe_hall
  boxFromAABB([-27.8, 0, 42.3], [27.8, 6.3, 82.81], out);
  boxFromAABB([-22.2, 5, 46.8], [22.2, 22.8, 73.2], out);
  // taihe_gate
  boxFromAABB([-17.5, 0, 100.4], [17.5, 13.2, 116.6], out);
  const gal = root.getObjectByName('taihe_gate_galleries');
  if (gal) boxFromObject(gal, out);
  const halls = root.getObjectByName('court_halls');
  if (halls) for (const c of halls.children) boxFromObject(c, out);
  const walls = root.getObjectByName('walls');
  if (walls) for (const c of walls.children) boxFromObject(c, out);
  return out;
}

function buildCBD(root, scene) {
  const out = [];
  // China Zun: tall shaft + wider foot
  boxFromAABB([86 - 7.1, 0, -24 - 7.1], [86 + 7.1, 96.2, -24 + 7.1], out);
  boxFromAABB([86 - 11.1, 0, -24 - 11.1], [86 + 11.1, 3.6, -24 + 11.1], out);
  // CWT towers
  for (const n of ['cwt_a', 'cwt_b']) {
    const t = root.getObjectByName(n);
    if (t) boxFromObject(t, out);
  }
  // filler towers
  const fillers = root.getObjectByName('cbd_fillers');
  if (fillers) for (const c of fillers.children) boxFromObject(c, out);
  // elevated ring road over X 22..75, Z -13..17, below Y 9.1
  boxFromAABB([22, 0, -13], [75, 9.1, 17], out);
  // nearby urban_base instances (scene-level InstancedMesh with aUvScale)
  const base = scene.getObjectByName('urban_base');
  if (base) {
    const meshes = [];
    base.traverse((o) => {
      if (o.isInstancedMesh && o.geometry && o.geometry.attributes.aUvScale) meshes.push(o);
    });
    for (const o of meshes) {
      _bb.setFromBufferAttribute(o.geometry.attributes.position);
      for (let i = 0; i < o.count; i++) {
        o.getMatrixAt(i, _m);
        _m.premultiply(o.matrixWorld);
        _bb2.copy(_bb).applyMatrix4(_m);
        if (!isFinite(_bb2.min.x)) continue;
        // keep instances intersecting the active CBD envelope (1 unit tolerance)
        if (_bb2.max.x < 4 || _bb2.min.x > 146 || _bb2.max.z < -65 || _bb2.min.z > 87) continue;
        out.push({
          type: 'box',
          minX: _bb2.min.x, minY: _bb2.min.y, minZ: _bb2.min.z,
          maxX: _bb2.max.x, maxY: _bb2.max.y + 0.4, maxZ: _bb2.max.z,
        });
      }
    }
  }
  // CCTV: two slanted legs (layered), bridge slab, folded return, podium
  slantedLeg([38.5, 0, -27.3], [49.5, 32, -17.3], 0, 32, 3.2, -3.2, out);
  slantedLeg([61.5, 0, -45.2], [71.5, 32, -35.2], 0, 32, -3.2, 3.2, out);
  boxFromAABB([41.5, 32, -31.5], [68.5, 47, -20.5], out);
  boxFromAABB([57, 32, -42], [68.5, 47, -30], out);
  boxFromAABB([37, 0, -46], [73, 7.1, -15], out);
  return out;
}

function buildOlympic(root) {
  const out = [];
  // stadium lattice: ellipse centered (-64,-48), radii 19.9 (X) / 22.3 (Z), top 13.1
  out.push({ type: 'ellipse', cx: -64, cz: -48, rx: 19.9, rz: 22.3, minY: 0, maxY: 13.1 });
  // water cube (pool/reflection strips are not walls)
  boxFromAABB([-117.7, 0, -63.7], [-92.3, 5.8, -38.3], out);
  // olympic tower: circle radius 8.5 around (-84,-86) up to Y 53.4
  out.push({ type: 'circle', cx: -84, cz: -86, r: 8.5, minY: 0, maxY: 53.4 });
  return out;
}

const BUILDERS = {
  forbidden_city: (root, scene) => buildForbiddenCity(root),
  cbd: (root, scene) => buildCBD(root, scene),
  olympic: (root, scene) => buildOlympic(root),
};

const cache = new Map();

// Returns cached inflated obstacles for a district.
export function getClearanceObstacles(district, scene) {
  if (cache.has(district)) return cache.get(district);
  const builder = BUILDERS[district];
  let obstacles = [];
  if (builder) {
    const root = scene.getObjectByName(district);
    if (root) {
      root.updateWorldMatrix(true, true);
      obstacles = builder(root, scene);
    }
  }
  for (const o of obstacles) {
    if (o.type === 'box') {
      o.minX -= MARGIN; o.minY -= MARGIN; o.minZ -= MARGIN;
      o.maxX += MARGIN; o.maxY += MARGIN; o.maxZ += MARGIN;
    } else {
      if (o.type === 'ellipse') { o.rx += MARGIN; o.rz += MARGIN; }
      else o.r += MARGIN;
      o.minY -= MARGIN; o.maxY += MARGIN;
    }
  }
  cache.set(district, obstacles);
  return obstacles;
}

export function getFloor(district) {
  return FLOOR[district] || 0;
}

// True if the point is strictly inside a single obstacle in all three coords.
function insideAny(x, y, z, obstacles) {
  for (const o of obstacles) {
    if (y < o.minY || y > o.maxY) continue;
    if (o.type === 'box') {
      if (x > o.minX && x < o.maxX && z > o.minZ && z < o.maxZ) return true;
    } else if (o.type === 'ellipse') {
      const dx = (x - o.cx) / o.rx, dz = (z - o.cz) / o.rz;
      if (dx * dx + dz * dz < 1) return true;
    } else {
      const dx = x - o.cx, dz = z - o.cz;
      if (dx * dx + dz * dz < o.r * o.r) return true;
    }
  }
  return false;
}

// Advance (px,py,pz) by (dx,dy,dz) in substeps of at most `maxStep`, applying
// each component individually. A component is rejected only if the FULL
// candidate point would be strictly inside an obstacle. Returns [x,y,z].
export function stepWithClearance(px, py, pz, dx, dy, dz, obstacles, maxStep = 0.35) {
  const len = Math.hypot(dx, dy, dz);
  if (len === 0) return [px, py, pz];
  const n = Math.max(1, Math.ceil(len / maxStep));
  const sx = dx / n, sy = dy / n, sz = dz / n;
  let x = px, y = py, z = pz;
  for (let i = 0; i < n; i++) {
    if (sx !== 0 && !insideAny(x + sx, y, z, obstacles)) x += sx;
    if (sy !== 0 && !insideAny(x, y + sy, z, obstacles)) y += sy;
    if (sz !== 0 && !insideAny(x, y, z + sz, obstacles)) z += sz;
  }
  return [x, y, z];
}
