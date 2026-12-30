import * as THREE from 'three';

// Study 05 · Woven stadium exoskeleton.
// Saddle crown: y = h * (.65 + .35 * cos^2(azimuth)) at full radius.
// Wall-to-roof section (radius fraction, height fraction of local crown):
const SECTION = [
  [0.83, 0.0], [0.90, 0.27], [0.97, 0.58], [1.0, 0.84],
  [0.98, 0.94], [0.91, 0.99], [0.76, 1.0], [0.61, 0.98], [0.53, 0.96],
];
// Accumulated angle offsets (degrees) at the nine section nodes.
const SHIFTS = [0, 13, 27, 38, 42, 48, 57, 67, 74].map((d) => (d * Math.PI) / 180);
const OCOLUS = 0.53;
const OVERLAP = 0.04;

function mulberry(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    t = (t ^ (t >>> 14)) >>> 0;
    return t / 4294967296;
  };
}

// Point on the woven surface: azimuth a, section index i, angle shift s.
// Crown height is re-measured at this point's own azimuth, never carried.
function surfacePoint(rx, rz, h, a, i, s, out) {
  const [rf, hf] = SECTION[i];
  const az = a + s;
  const c = Math.cos(az), sn = Math.sin(az);
  const crown = h * (0.65 + 0.35 * c * c);
  out.set(c * rf * rx, hf * crown, sn * rf * rz);
  return out;
}

function lattice(rx, rz, h, count = 64) {
  const rnd = mulberry(0x5eed);
  const group = new THREE.Group();
  group.name = 'lattice';

  const mat = new THREE.MeshStandardMaterial({
    color: 0xd9dce1, metalness: 0.45, roughness: 0.42,
  });
  const box = new THREE.BoxGeometry(1, 1, 1);

  // ---- ONE shared segment helper: queue a box between two points.
  const segs = [];
  const queue = (p, q, th) => segs.push({ p, q, th });

  const N = SECTION.length;

  // ---- Continuous bands: foot -> shoulder -> roof -> oculus lip.
  // Each band is one path through the nine section nodes, eight segments,
  // with a small overlap at every joint. Angle shift is progressive.
  // Three families, each spread evenly around the entire 360 degrees.
  const T = count; // strong perimeter trusses
  const M = count; // medium paths
  const F = count; // fine paths
  const total = T + M + F;

  const families = [
    { n: T, off: 0.0, th: 0.46, lo: 0.5, hi: 1.35 },
    { n: M, off: 0.10, th: 0.30, lo: 0.28, hi: 1.6 },
    { n: F, off: 0.21, th: 0.18, lo: 0.18, hi: 1.7 },
  ];

  for (const fam of families) {
    for (let t = 0; t < fam.n; t++) {
      // Evenly spaced start angle within the family, plus a small jitter.
      const a0 = (t / fam.n) * Math.PI * 2 + fam.off + (rnd() - 0.5) * 0.05;
      // Mix opposing positive and negative angular directions.
      const dir = (t % 2 === 0 ? 1 : -1) * (rnd() < 0.25 ? -1 : 1);
      // One signed random factor per path; absolute value varies widely.
      const sweep = fam.lo + rnd() * (fam.hi - fam.lo);
      const th = fam.th;

      const pts = [];
      for (let i = 0; i < N; i++) {
        const s = SHIFTS[i] * sweep * dir;
        pts.push(surfacePoint(rx, rz, h, a0, i, s, new THREE.Vector3()));
      }
      for (let i = 0; i < N - 1; i++) {
        // Independent segment endpoints, one thickness along the band.
        queue(pts[i], pts[i + 1], th);
      }
    }
  }

  // ---- One continuous thin oval following the saddle around the opening.
  const RIM = 80;
  const rimPts = [];
  for (let k = 0; k < RIM; k++) {
    const a = (k / RIM) * Math.PI * 2;
    const c = Math.cos(a), sn = Math.sin(a);
    const crown = h * (0.65 + 0.35 * c * c);
    rimPts.push(new THREE.Vector3(
      c * OCOLUS * rx, crown * 0.96, sn * OCOLUS * rz));
  }
  for (let k = 0; k < RIM; k++) {
    queue(rimPts[k], rimPts[(k + 1) % RIM], 0.24);
  }

  // ---- Build the single InstancedMesh from the actual segment count.
  const mesh = new THREE.InstancedMesh(box, mat, segs.length);
  mesh.castShadow = mesh.receiveShadow = true;
  const D = new THREE.Vector3(), Mv = new THREE.Vector3();
  const UP = new THREE.Vector3(0, 1, 0);
  const quat = new THREE.Quaternion(), scale = new THREE.Vector3();
  const mat4 = new THREE.Matrix4();
  for (let i = 0; i < segs.length; i++) {
    const { p, q, th } = segs[i];
    // Measure the world distance between the original endpoints FIRST.
    D.subVectors(q, p);
    const len = D.length() + OVERLAP;
    // Separate copy for rotation; inputs are never mutated.
    D.normalize();
    Mv.addVectors(p, q).multiplyScalar(0.5);
    quat.setFromUnitVectors(UP, D);
    scale.set(th, len, th);
    mat4.compose(Mv, quat, scale);
    mesh.setMatrixAt(i, mat4);
  }
  mesh.instanceMatrix.needsUpdate = true;
  group.add(mesh);
  return group;
}

export { lattice };
