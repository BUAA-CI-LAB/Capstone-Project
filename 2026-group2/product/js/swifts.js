// swifts.js — a small flock of swifts crossing the sky above the palace roofs.
// Scroll-driven slow motion: pose, track, bank and wing morph depend only on
// the displayed eased global progress. No randomness, no wall clock.
import * as THREE from 'three';

/* ---------- shared bird geometry: slim body, forked tail, two curved wings ---------- */
function buildBirdGeometry() {
  const pos = [];
  const idx = [];
  const push = (x, y, z) => { pos.push(x, y, z); return pos.length / 3 - 1; };
  const quad = (a, b, c, d) => { idx.push(a, b, c, a, c, d); };
  // body: 5 sections, slim tapered, slight dorsal arch
  const body = [
    [0, 0.02, 0.235], [0, 0.045, 0.13], [0, 0.05, 0.0],
    [0, 0.04, -0.13], [0, 0.015, -0.235],
  ];
  const bodyW = [0.012, 0.03, 0.034, 0.026, 0.01];
  const bodyH = [0.014, 0.03, 0.034, 0.026, 0.01];
  // (body kept slim; wings carry the silhouette)
  const B = [];
  for (let i = 0; i < body.length; i++) {
    const [x, y, z] = body[i];
    B.push([push(x - bodyW[i], y - bodyH[i], z), push(x + bodyW[i], y - bodyH[i], z),
            push(x + bodyW[i], y + bodyH[i], z), push(x - bodyW[i], y + bodyH[i], z)]);
  }
  for (let i = 0; i < B.length - 1; i++) {
    const a = B[i], b = B[i + 1];
    quad(a[0], a[1], b[1], b[0]); quad(a[1], a[2], b[2], b[1]);
    quad(a[2], a[3], b[3], b[2]); quad(a[3], a[0], b[0], b[3]);
  }
  // head: short cone to a point
  const h0 = B[0];
  const tip = push(0, 0.03, 0.31);
  quad(h0[0], h0[1], tip, h0[0]); quad(h0[1], h0[2], tip, h0[1]);
  quad(h0[2], h0[3], tip, h0[2]); quad(h0[3], h0[0], tip, h0[3]);
  // tail: small swept fork from the last body section
  const t0 = B[4];
  const f1 = push(-0.05, 0.02, -0.33), f2 = push(-0.012, 0.03, -0.30), f3 = push(0.012, 0.03, -0.30), f4 = push(0.05, 0.02, -0.33);
  quad(t0[0], t0[3], f2, f1); quad(t0[1], t0[2], f3, f2);
  quad(t0[0], t0[1], f2, f1); quad(t0[2], t0[3], f3, f4);
  // wings: 4 sections each, arched, narrowing to needle points
  const wing = (side) => {
    const s = side; // +1 right, -1 left
    const root = [push(0.02 * s, 0.03, 0.06), push(0.02 * s, 0.03, -0.06)];
    const P = [
      [0.16 * s, 0.05, 0.02], [0.34 * s, 0.09, -0.02],
      [0.52 * s, 0.11, -0.08], [0.66 * s, 0.10, -0.16],
    ];
    const W = [0.05, 0.042, 0.03, 0.012];
    const S = [root[0], root[1]];
    for (let i = 0; i < P.length; i++) {
      const [x, y, z] = P[i];
      S.push(push(x - W[i] * s, y, z), push(x + W[i] * s, y, z));
    }
    for (let i = 0; i < S.length - 2; i += 2) {
      quad(S[i], S[i + 1], S[i + 3], S[i + 2]);
    }
  };
  wing(1); wing(-1);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  // scale up: wingspan 1.32, body length ~0.47
  geo.scale(2, 2, 2);
  return geo;
}

/* ---------- morph target: extended raised glide -> swept lower wing beat ---------- */
function addMorph(geo) {
  const base = geo.attributes.position.array;
  const morph = new Float32Array(base.length);
  for (let i = 0; i < base.length; i += 3) {
    const x = base[i], y = base[i + 1], z = base[i + 2];
    const side = x >= 0 ? 1 : -1;
    const t = Math.min(1, Math.abs(x) / 0.66); // 0 at body, 1 at tip
    const w = t * t;
    morph[i] = x - side * 0.16 * w;          // sweep back toward body
    morph[i + 1] = y - 0.17 * w;             // tips dip
    morph[i + 2] = z - 0.10 * w;             // sweep aft
  }
  geo.morphAttributes.position = [new THREE.BufferAttribute(morph, 3)];
}

/* ---------- flight track: camera projection study, unequally spaced samples ---------- */
const TRACK = [
  [0.000, -23.4, 25.2, 89.6], [0.056, -22.7, 31.7, 84.2],
  [0.115, 1.2, 35.8, 63.2], [0.177, 20.9, 26.9, 57.0],
  [0.217, 26.9, 25.9, 49.7], [0.250, 30.4, 24.4, 40.4],
  [0.305, 62.7, 27.0, 37.4],
];
const _p = new THREE.Vector3(), _t = new THREE.Vector3(), _f = new THREE.Vector3();
const _q = new THREE.Quaternion(), _up = new THREE.Vector3(0, 1, 0);
const _right = new THREE.Vector3(), _euler = new THREE.Euler();

function trackAt(p, out) {
  if (p <= TRACK[0][0]) { out.set(TRACK[0][1], TRACK[0][2], TRACK[0][3]); return; }
  const last = TRACK[TRACK.length - 1];
  if (p >= last[0]) { out.set(last[1], last[2], last[3]); return; }
  for (let i = 0; i < TRACK.length - 1; i++) {
    const a = TRACK[i], b = TRACK[i + 1];
    if (p >= a[0] && p <= b[0]) {
      let u = (p - a[0]) / (b[0] - a[0]);
      u = u * u * (3 - 2 * u); // smoothstep between samples
      out.set(a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u, a[3] + (b[3] - a[3]) * u);
      return;
    }
  }
}

/* ---------- flock layout: loose asymmetrical arc, close pairs + wider gaps ---------- */
const BIRDS = [
  { dx: -6.4, dy: 0.0, dz: 0.6,  s: 1.00, ph: 0.00, gl: 1.00 },
  { dx: -4.9, dy: 0.5, dz: -0.4, s: 0.92, ph: 0.35, gl: 1.10 },
  { dx: -2.6, dy: 1.2, dz: 0.3,  s: 1.05, ph: 0.70, gl: 0.95 },
  { dx: 0.4,  dy: 2.1, dz: -0.5, s: 0.96, ph: 1.05, gl: 1.05 },
  { dx: 2.9,  dy: 2.8, dz: 0.4,  s: 1.10, ph: 1.40, gl: 0.90 },
  { dx: 5.2,  dy: 3.4, dz: -0.3, s: 0.90, ph: 1.75, gl: 1.15 },
  { dx: 6.6,  dy: 3.9, dz: 0.5,  s: 1.02, ph: 2.10, gl: 1.00 },
];

export function createSwifts(parent) {
  const group = new THREE.Group();
  group.name = 'palace_swifts';
  const geo = buildBirdGeometry();
  addMorph(geo);
  const mat = new THREE.MeshStandardMaterial({
    color: 0x4a4038, roughness: 1, metalness: 0, side: THREE.DoubleSide,
  });
  const meshes = BIRDS.map(b => {
    const m = new THREE.Mesh(geo, mat);
    m.castShadow = false; m.receiveShadow = false;
    m.morphTargetInfluences = [0];
    group.add(m);
    return m;
  });
  parent.add(group);
  function apply(p, mode) {
    const visible = mode !== 'night' && p < 0.31;
    group.visible = visible;
    if (!visible) return;
    trackAt(p, _p);
    trackAt(Math.min(p + 0.004, 0.305), _t);
    _f.subVectors(_t, _p);
    if (_f.lengthSq() < 1e-8) _f.set(1, 0, 0);
    _f.normalize();
    _q.setFromUnitVectors(_up, _f);
    _right.crossVectors(_f, _up).normalize();
    const bank = Math.sin(p * 26) * 0.16 + Math.sin(p * 9 + 1.3) * 0.10;
    _euler.set(0, 0, bank);
    _q.multiply(new THREE.Quaternion().setFromEuler(_euler));
    for (let i = 0; i < meshes.length; i++) {
      const b = BIRDS[i], m = meshes[i];
      m.position.set(
        _p.x + _right.x * b.dx + _up.x * b.dy,
        _p.y + _right.y * b.dx + _up.y * b.dy,
        _p.z + _right.z * b.dx + _up.z * b.dy,
      );
      m.quaternion.copy(_q);
      m.scale.setScalar(b.s);
      const beat = 0.5 - 0.5 * Math.cos(p * 22 * b.gl + b.ph);
      m.morphTargetInfluences[0] = beat;
    }
  }
  return { group, apply };
}
