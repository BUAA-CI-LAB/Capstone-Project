import * as THREE from 'three';

// Reference roof: 35 wide (X) x 21 deep (Z) x 6 rise (Y)
const ROWS = [
  [7.875, 0, 6, 6],
  [8.8375, 1.05, 5.12, 5.12],
  [9.8, 2.1, 4.3, 4.31],
  [10.7625, 3.15, 3.54, 3.56],
  [11.725, 4.2, 2.84, 2.88],
  [12.6875, 5.25, 2.21, 2.27],
  [13.65, 6.3, 1.64, 1.74],
  [14.6125, 7.35, 1.13, 1.31],
  [15.575, 8.4, 0.68, 0.99],
  [16.5375, 9.45, 0.3, 0.85],
  [17.5, 10.5, 0, 0.88],
];

function makeTexture() {
  const c = document.createElement('canvas');
  c.width = 1024; c.height = 512;
  const g = c.getContext('2d');
  g.fillStyle = '#c8922a';
  g.fillRect(0, 0, 1024, 512);
  // 110 fine rounded barrel ribs
  for (let i = 0; i < 110; i++) {
    const x = (i + 0.5) * (1024 / 110);
    const gr = g.createLinearGradient(x - 4, 0, x + 4, 0);
    gr.addColorStop(0, 'rgba(90,55,10,0.55)');
    gr.addColorStop(0.5, 'rgba(255,225,150,0.5)');
    gr.addColorStop(1, 'rgba(90,55,10,0.55)');
    g.fillStyle = gr;
    g.fillRect(x - 4, 0, 8, 512);
  }
  // 30 narrow horizontal courses
  for (let j = 0; j < 30; j++) {
    const y = (j + 0.5) * (512 / 30);
    g.fillStyle = 'rgba(80,45,8,0.35)';
    g.fillRect(0, y - 1, 1024, 2);
  }
  // subtle seeded patina
  let s = 12345;
  const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647;
  for (let k = 0; k < 900; k++) {
    const a = 0.03 + rnd() * 0.06;
    g.fillStyle = rnd() > 0.5 ? `rgba(120,140,90,${a})` : `rgba(150,90,30,${a})`;
    g.beginPath();
    g.arc(rnd() * 1024, rnd() * 512, 1 + rnd() * 5, 0, 6.2832);
    g.fill();
  }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.generateMipmaps = true;
  t.minFilter = THREE.LinearMipmapLinearFilter;
  t.anisotropy = 8;
  return t;
}

function buildRoof() {
  const group = new THREE.Group();
  const tex = makeTexture();
  const mat = new THREE.MeshStandardMaterial({
    map: tex, color: 0xffffff, side: THREE.DoubleSide,
    roughness: 0.35, metalness: 0.55,
  });
  const gold = new THREE.MeshStandardMaterial({
    color: 0xd4a017, roughness: 0.3, metalness: 0.8,
  });
  const teal = new THREE.MeshStandardMaterial({
    color: 0x1f8a8a, roughness: 0.4, metalness: 0.4, side: THREE.DoubleSide,
  });

  const WSEG = 32, HSEG = 10, N = WSEG + 1; // 33 per row

  // ---- Front template: PlaneGeometry(2,1,32,10), rows top(ridge) to bottom(eaves)
  const frontGeo = new THREE.PlaneGeometry(2, 1, WSEG, HSEG);
  const fp = frontGeo.attributes.position;
  for (let r = 0; r <= HSEG; r++) {
    const [hw, hd, my, ey] = ROWS[r];
    for (let i = 0; i < N; i++) {
      const idx = r * N + i;
      const u = fp.getX(idx); // -1..1
      const d = Math.abs(u);
      const y = my + (ey - my) * Math.pow(d, 4);
      fp.setXYZ(idx, u * hw, y, hd);
    }
  }
  frontGeo.computeVertexNormals();

  // ---- Right template: constant X = hw, Z from +hd to -hd
  const rightGeo = new THREE.PlaneGeometry(2, 1, WSEG, HSEG);
  const rp = rightGeo.attributes.position;
  for (let r = 0; r <= HSEG; r++) {
    const [hw, hd, my, ey] = ROWS[r];
    for (let i = 0; i < N; i++) {
      const idx = r * N + i;
      const u = rp.getX(idx); // -1..1
      const d = Math.abs(u);
      const y = my + (ey - my) * Math.pow(d, 4);
      rp.setXYZ(idx, hw, y, -u * hd);
    }
  }
  rightGeo.computeVertexNormals();

  // ---- Fascias: curved teal bands, 0.30 deep
  function makeFascia(srcGeo) {
    const src = srcGeo.attributes.position;
    const g = new THREE.PlaneGeometry(2, 1, WSEG, 1);
    const p = g.attributes.position;
    for (let i = 0; i < N; i++) {
      const sx = src.getX(330 + i), sy = src.getY(330 + i), sz = src.getZ(330 + i);
      p.setXYZ(i, sx, sy, sz);
      p.setXYZ(N + i, sx, sy - 0.3, sz);
    }
    g.computeVertexNormals();
    return g;
  }
  const frontFascia = makeFascia(frontGeo);
  const rightFascia = makeFascia(rightGeo);

  const faces = [
    [frontGeo, frontFascia, 0],
    [frontGeo, frontFascia, Math.PI],
    [rightGeo, rightFascia, 0],
    [rightGeo, rightFascia, Math.PI],
  ];
  for (const [geo, fascia, rot] of faces) {
    const m = new THREE.Mesh(geo, mat);
    m.castShadow = m.receiveShadow = true;
    const f = new THREE.Mesh(fascia, teal);
    f.castShadow = f.receiveShadow = true;
    const face = new THREE.Group();
    face.add(m, f);
    face.rotation.y = rot;
    group.add(face);
  }

  // ---- Ridge: 15.75 long, .45 high, .44 deep at (0,6.18,0)
  const ridge = new THREE.Mesh(new THREE.BoxGeometry(15.75, 0.45, 0.44), gold);
  ridge.position.set(0, 6.18, 0);
  ridge.castShadow = ridge.receiveShadow = true;
  group.add(ridge);

  // ---- Finials at X ±7.875
  const finGeo = new THREE.SphereGeometry(0.32, 12, 8);
  finGeo.scale(1, 1.5, 1);
  for (const x of [-7.875, 7.875]) {
    const fin = new THREE.Mesh(finGeo, gold);
    fin.position.set(x, 6.55, 0);
    fin.castShadow = fin.receiveShadow = true;
    group.add(fin);
  }

  // ---- Four curved hip ridges following the table corners (End Y), r=.12
  const hipPts = (sx, sz) => ROWS.map(([hw, hd, my, ey]) =>
    new THREE.Vector3(sx * hw, ey, sz * hd));
  for (const [sx, sz] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) {
    const tube = new THREE.Mesh(
      new THREE.TubeGeometry(new THREE.CatmullRomCurve3(hipPts(sx, sz)), 24, 0.12, 8), gold);
    tube.castShadow = tube.receiveShadow = true;
    group.add(tube);
  }

  return group;
}

const REF = buildRoof();

export function roof(w, d, h) {
  const g = REF.clone();
  g.scale.set(w / 35, h / 6, d / 21);
  return g;
}
