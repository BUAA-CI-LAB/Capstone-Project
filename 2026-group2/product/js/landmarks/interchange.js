// interchange.js — two sweeping vehicular ramps at Chang'an Ave (z=12)
// x East Third Ring, with animated pearl headlamps / tail lamps / trails.
import * as THREE from 'three';
import { instanced } from '../geo_kit.js';

const ASPHALT = new THREE.MeshStandardMaterial({ color: 0x2e3033, roughness: 0.95 });
const CONCRETE = new THREE.MeshStandardMaterial({ color: 0x8d8a82, roughness: 0.9 });
const DASH = new THREE.MeshStandardMaterial({ color: 0xd8d4c8, roughness: 0.8 });

// two slightly narrower 2.7-wide ramps. A's north end at (70,-12);
// B's at (73.2,-12). B bends OUTSIDE A through (68.4, 8.4) while A
// passes (66, 6), then parallel approaches at z=15.2 and z=12.
function rampPaths() {
  const A = new THREE.CatmullRomCurve3([
    new THREE.Vector3(24, 0, 12), new THREE.Vector3(40, 0, 12),
    new THREE.Vector3(52, 0, 12), new THREE.Vector3(66, 0, 6),
    new THREE.Vector3(70, 0, -12),
  ]);
  const B = new THREE.CatmullRomCurve3([
    new THREE.Vector3(73.2, 0, -12), new THREE.Vector3(68.4, 0, 8.4),
    new THREE.Vector3(52, 0, 15.2), new THREE.Vector3(40, 0, 15.2),
    new THREE.Vector3(24, 0, 15.2),
  ]);
  return [A, B];
}

function buildDeck(curve, name) {
  const g = new THREE.Group();
  g.name = name;
  const N = 48, W = 2.7;
  const pts = curve.getSpacedPoints(N);
  // deck: ribbon of quads; ends ease to grade (y=0) over first/last 15%
  const deckY = f => {
    const base = 2.2 + Math.sin(f * Math.PI) * 2.6;
    const ease = Math.min(1, Math.min(f, 1 - f) / 0.15);
    return base * ease;
  };
  const pos = [], idx = [];
  for (let i = 0; i <= N; i++) {
    const p = pts[i];
    const t = curve.getTangentAt(i / N);
    const n = new THREE.Vector3(-t.z, 0, t.x).normalize();
    const y = deckY(i / N);
    pos.push(p.x + n.x * W / 2, y, p.z + n.z * W / 2);
    pos.push(p.x - n.x * W / 2, y, p.z - n.z * W / 2);
  }
  for (let i = 0; i < N; i++) {
    const a = i * 2, b = a + 1, c = a + 2, d = a + 3;
    idx.push(a, c, b, b, c, d);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  const deck = new THREE.Mesh(geo, ASPHALT);
  deck.receiveShadow = true;
  g.add(deck);
  // parapets
  for (const s of [-1, 1]) {
    const pp = [];
    for (let i = 0; i <= N; i++) {
      const p = pts[i];
      const t = curve.getTangentAt(i / N);
      const n = new THREE.Vector3(-t.z, 0, t.x).normalize().multiplyScalar(s * W / 2);
      const y = deckY(i / N);
      pp.push(new THREE.Vector3(p.x + n.x, y + 0.5, p.z + n.z));
    }
    const tube = new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pp), N, 0.12, 5), CONCRETE);
    g.add(tube);
  }
  // lane dash lines (instanced)
  const dashGeo = new THREE.BoxGeometry(0.18, 0.04, 1.4);
  const trs = [];
  for (let i = 2; i < N; i += 3) {
    const p = pts[i];
    const t = curve.getTangentAt(i / N);
    const y = deckY(i / N) + 0.03;
    trs.push({ x: p.x, y, z: p.z, ry: Math.atan2(t.x, t.z) });
  }
  g.add(instanced(dashGeo, DASH, trs));
  // regular supports reaching earth
  const supGeo = new THREE.BoxGeometry(0.7, 1, 0.7);
  const st = [];
  for (let i = 4; i < N; i += 6) {
    const p = pts[i];
    const y = deckY(i / N);
    st.push({ x: p.x, y: y / 2, z: p.z, sy: y });
  }
  g.add(instanced(supGeo, CONCRETE, st));
  // ramp ends finished at landing height with a ground connection
  for (const f of [0, 1]) {
    const p = curve.getPointAt(f);
    const abut = new THREE.Mesh(new THREE.BoxGeometry(3.4, 0.5, 1.2), CONCRETE);
    abut.position.set(p.x, 0.25, p.z);
    g.add(abut);
  }
  // streetlights
  const poleGeo = new THREE.CylinderGeometry(0.08, 0.1, 4, 6);
  const headGeo = new THREE.SphereGeometry(0.22, 8, 8);
  const poleMat = new THREE.MeshStandardMaterial({ color: 0x555a60, metalness: 0.7, roughness: 0.5 });
  const headMat = new THREE.MeshStandardMaterial({ color: 0xfff2cc, emissive: 0xffe9b0, emissiveIntensity: 0.4 });
  const pt = [], ht = [];
  for (let i = 3; i < N; i += 8) {
    const p = pts[i];
    const t = curve.getTangentAt(i / N);
    const n = new THREE.Vector3(-t.z, 0, t.x).normalize().multiplyScalar(W / 2 + 0.6);
    const y = deckY(i / N);
    pt.push({ x: p.x + n.x, y: y + 2, z: p.z + n.z });
    ht.push({ x: p.x + n.x, y: y + 4.1, z: p.z + n.z });
  }
  g.add(instanced(poleGeo, poleMat, pt), instanced(headGeo, headMat, ht));
  return g;
}

export function buildInterchange(atmosphere) {
  const g = new THREE.Group();
  g.name = 'cbd_interchange';
  const [A, B] = rampPaths();
  g.add(buildDeck(A, 'ramp_a'), buildDeck(B, 'ramp_b'));

  // ---- animated traffic: miniature dark car bodies with lamp pairs ----
  const paintMats = [0x23262a, 0x2c2f34, 0x1e2126, 0x33363b].map(c =>
    new THREE.MeshStandardMaterial({ color: c, metalness: 0.7, roughness: 0.35 }));
  const cabinMat = new THREE.MeshStandardMaterial({ color: 0x0c0f12, roughness: 0.15, metalness: 0.8 });
  const headMat = new THREE.MeshStandardMaterial({ color: 0x555555, emissive: 0xfff6e0, emissiveIntensity: 2.2 });
  const tailMat = new THREE.MeshStandardMaterial({ color: 0x551111, emissive: 0xff2211, emissiveIntensity: 2.0 });
  // two trail materials: warm white for deck A, red for deck B
  const trailMatA = new THREE.MeshStandardMaterial({
    color: 0xfff2d8, emissive: 0xfff2d8, emissiveIntensity: 0.9,
    transparent: true, opacity: 0.35, blending: THREE.AdditiveBlending, depthWrite: false,
  });
  const trailMatB = new THREE.MeshStandardMaterial({
    color: 0xff5544, emissive: 0xff3322, emissiveIntensity: 0.9,
    transparent: true, opacity: 0.35, blending: THREE.AdditiveBlending, depthWrite: false,
  });
  const bodyGeo = new THREE.BoxGeometry(0.5, 0.3, 1.2);
  const cabinGeo = new THREE.BoxGeometry(0.42, 0.2, 0.6);
  const lampGeo = new THREE.SphereGeometry(0.07, 6, 6);
  const trailGeo = new THREE.BoxGeometry(0.22, 0.05, 3.6);
  const PER = 12;
  const bodies = new THREE.InstancedMesh(bodyGeo, paintMats[0], PER * 2);
  bodies.instanceColor = new THREE.InstancedBufferAttribute(
    new Float32Array(PER * 2 * 3), 3);
  const _c = new THREE.Color();
  for (let i = 0; i < PER * 2; i++) {
    _c.setHex(paintMats[i % paintMats.length].color.getHex());
    bodies.instanceColor.setXYZ(i, _c.r, _c.g, _c.b);
  }
  const cabins = new THREE.InstancedMesh(cabinGeo, cabinMat, PER * 2);
  const heads = new THREE.InstancedMesh(lampGeo, headMat, PER * 2 * 2);
  const tails = new THREE.InstancedMesh(lampGeo, tailMat, PER * 2 * 2);
  const trailsA = new THREE.InstancedMesh(trailGeo, trailMatA, PER);
  const trailsB = new THREE.InstancedMesh(trailGeo, trailMatB, PER);
  bodies.castShadow = true;
  g.add(bodies, cabins, heads, tails, trailsA, trailsB);
  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion();
  const s1 = new THREE.Vector3(1, 1, 1), s2 = new THREE.Vector3(1, 1, 0.5);
  let time = 0;
  // same easing as the deck so vehicle height follows the grade
  const deckY = f => {
    const base = 2.2 + Math.sin(f * Math.PI) * 2.6;
    const ease = Math.min(1, Math.min(f, 1 - f) / 0.15);
    return base * ease;
  };
  function update(dt) {
    time += dt;
    for (let i = 0; i < PER; i++) {
      const fA = (time * 0.028 + i / PER + (i % 3) * 0.017) % 1;
      // B is already parameterized in reverse order, so using the SAME
      // forward progress sends the two decks in opposite directions.
      // Deck B runs slightly faster for variety.
      const fB = (time * 0.034 + i / PER + (i % 3) * 0.017) % 1;
      for (let k = 0; k < 2; k++) {
        const curve = k === 0 ? A : B;
        const f = k === 0 ? fA : fB;
        const p = curve.getPointAt(f);
        const t = curve.getTangentAt(f);
        const y = deckY(f) + 0.16;
        // car forward is LOCAL +Z, up stays upright: yaw about Y only
        q.setFromAxisAngle(new THREE.Vector3(0, 1, 0), Math.atan2(t.x, t.z));
        const idx = i * 2 + k;
        m4.compose(new THREE.Vector3(p.x, y, p.z), q, s1);
        bodies.setMatrixAt(idx, m4);
        m4.compose(new THREE.Vector3(p.x, y + 0.2, p.z), q, s2);
        cabins.setMatrixAt(idx, m4);
        // pairs of tiny lamps just above grade
        const n = new THREE.Vector3(-t.z, 0, t.x);
        for (const s of [-1, 1]) {
          const fx = p.x + t.x * 0.55 + n.x * s * 0.16;
          const fz = p.z + t.z * 0.55 + n.z * s * 0.16;
          m4.compose(new THREE.Vector3(fx, y + 0.08, fz), q, s2);
          heads.setMatrixAt(idx * 2 + (s > 0 ? 0 : 1), m4);
          const bx = p.x - t.x * 0.55 + n.x * s * 0.16;
          const bz = p.z - t.z * 0.55 + n.z * s * 0.16;
          m4.compose(new THREE.Vector3(bx, y + 0.08, bz), q, s2);
          tails.setMatrixAt(idx * 2 + (s > 0 ? 0 : 1), m4);
        }
        // luminous trailing ribbon fitted to the deck curve; length tapers
        // to zero near the ramp ends so it never hangs off the deck
        const taper = Math.min(1, Math.min((f - 0.13) / 0.09, (0.88 - f) / 0.07));
        const ts = Math.max(0.0001, taper);
        const tb = new THREE.Vector3(p.x - t.x * 1.8 * ts, y + 0.03, p.z - t.z * 1.8 * ts);
        m4.compose(tb, q, new THREE.Vector3(1, 1, ts));
        (k === 0 ? trailsA : trailsB).setMatrixAt(i, m4);
      }
    }
    bodies.instanceMatrix.needsUpdate = true;
    cabins.instanceMatrix.needsUpdate = true;
    heads.instanceMatrix.needsUpdate = true;
    tails.instanceMatrix.needsUpdate = true;
    trailsA.instanceMatrix.needsUpdate = true;
    trailsB.instanceMatrix.needsUpdate = true;
  }
  update(0); // initial transforms exist before first draw

  const apply = () => {
    const m = atmosphere ? atmosphere.mode : 'dusk';
    const n = m === 'night' ? 1 : m === 'dusk' ? 0.55 : 0.15;
    headMat.emissiveIntensity = 2.4 * n + 0.6;
    tailMat.emissiveIntensity = 2.2 * n + 0.6;
    trailMatA.opacity = 0.6 * n + 0.12;
    trailMatB.opacity = 0.6 * n + 0.12;
  };
  apply();
  if (atmosphere) atmosphere.onModeChange(apply);
  g.update = update;
  return g;
}
