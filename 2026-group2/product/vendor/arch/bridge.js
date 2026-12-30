import * as THREE from 'three';

// Reference bridge: 5 wide (X) x 15 long (Z) x 2.30 center rise (Y)
// Half-profile: [distance from center, deck top, underside]
const ROWS = [
  [0, 2.300, 1.710],
  [0.75, 2.277, 1.686],
  [1.50, 2.208, 1.615],
  [2.25, 2.093, 1.495],
  [3.00, 1.932, 1.328],
  [3.75, 1.725, 1.114],
  [4.50, 1.472, 0.851],
  [5.25, 1.173, 0.541],
  [6.00, 0.828, 0.183],
  [6.75, 0.437, 0],
  [7.50, 0, 0],
];

function rowAt(z) {
  const d = Math.abs(z);
  let i = Math.round(d / 0.75);
  if (i < 0) i = 0;
  if (i > 10) i = 10;
  return ROWS[i];
}

function makeMarbleTexture() {
  const c = document.createElement('canvas');
  c.width = 512; c.height = 512;
  const g = c.getContext('2d');
  g.fillStyle = '#cfc9bd';
  g.fillRect(0, 0, 512, 512);
  let s = 987654321;
  const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647;
  // restrained mottling
  for (let k = 0; k < 260; k++) {
    const a = 0.02 + rnd() * 0.05;
    g.fillStyle = rnd() > 0.5 ? `rgba(120,116,108,${a})` : `rgba(235,231,222,${a})`;
    g.beginPath();
    g.ellipse(rnd() * 512, rnd() * 512, 8 + rnd() * 40, 4 + rnd() * 18, rnd() * 3.14, 0, 6.2832);
    g.fill();
  }
  // fine veining
  for (let v = 0; v < 26; v++) {
    let x = rnd() * 512, y = rnd() * 512;
    g.strokeStyle = `rgba(105,100,92,${0.05 + rnd() * 0.08})`;
    g.lineWidth = 0.6 + rnd() * 1.2;
    g.beginPath();
    g.moveTo(x, y);
    for (let seg = 0; seg < 14; seg++) {
      x += (rnd() - 0.5) * 60;
      y += (rnd() - 0.5) * 60;
      g.lineTo(x, y);
    }
    g.stroke();
  }
  // a few irregular slab joints
  for (let j = 0; j < 7; j++) {
    const x = rnd() * 512;
    g.strokeStyle = 'rgba(90,86,78,0.28)';
    g.lineWidth = 1.4;
    g.beginPath();
    g.moveTo(x, 0);
    let y = 0;
    while (y < 512) {
      y += 30 + rnd() * 50;
      g.lineTo(x + (rnd() - 0.5) * 14, Math.min(y, 512));
    }
    g.stroke();
  }
  for (let j = 0; j < 5; j++) {
    const y = rnd() * 512;
    g.strokeStyle = 'rgba(90,86,78,0.22)';
    g.lineWidth = 1.2;
    g.beginPath();
    g.moveTo(0, y);
    let x = 0;
    while (x < 512) {
      x += 40 + rnd() * 60;
      g.lineTo(Math.min(x, 512), y + (rnd() - 0.5) * 10);
    }
    g.stroke();
  }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.generateMipmaps = true;
  t.minFilter = THREE.LinearMipmapLinearFilter;
  t.anisotropy = 8;
  return t;
}

function buildBridge() {
  const group = new THREE.Group();
  const tex = makeMarbleTexture();
  const mat = (color, rough = 0.47) => new THREE.MeshStandardMaterial({
    map: tex, color, roughness: rough, metalness: 0.02,
  });
  const deckMat = mat(0xd8d2c6);
  const postMat = mat(0xcfc8ba);
  const capMat = mat(0xbdb5a5);
  const railMat = mat(0xc6bfb1);
  const panelMat = mat(0xb4ac9d);

  // ---- Arch: one stock BoxGeometry, 5 x 1 x 15, 1x1x20 segments
  const archGeo = new THREE.BoxGeometry(5, 1, 15, 1, 1, 20);
  const ap = archGeo.attributes.position;
  for (let i = 0; i < ap.count; i++) {
    const y = ap.getY(i);
    const z = ap.getZ(i);
    const row = rowAt(z);
    ap.setY(i, y >= 0 ? row[1] : row[2]);
  }
  archGeo.computeVertexNormals();
  const arch = new THREE.Mesh(archGeo, deckMat);
  arch.castShadow = arch.receiveShadow = true;
  group.add(arch);

  // ---- Posts: 10 per side at x = +/-2.30, z = -6.75..6.75 step 1.5
  const postGeo = new THREE.BoxGeometry(0.23, 1.0, 0.23);
  const capGeo = new THREE.BoxGeometry(0.31, 0.10, 0.31);
  const finGeo = new THREE.CylinderGeometry(0.035, 0.075, 0.16, 8);
  const finGeo2 = new THREE.SphereGeometry(0.055, 8, 6);
  const posts = new THREE.InstancedMesh(postGeo, postMat, 20);
  const caps = new THREE.InstancedMesh(capGeo, capMat, 20);
  const fins = new THREE.InstancedMesh(finGeo, capMat, 20);
  const finTops = new THREE.InstancedMesh(finGeo2, capMat, 20);
  const m = new THREE.Matrix4();
  let n = 0;
  for (const sx of [-1, 1]) {
    for (let k = 0; k < 10; k++) {
      const z = -6.75 + k * 1.5;
      const deckY = rowAt(z)[1];
      m.makeTranslation(sx * 2.30, deckY + 0.5, z);
      posts.setMatrixAt(n, m);
      m.makeTranslation(sx * 2.30, deckY + 1.05, z);
      caps.setMatrixAt(n, m);
      m.makeTranslation(sx * 2.30, deckY + 1.18, z);
      fins.setMatrixAt(n, m);
      m.makeTranslation(sx * 2.30, deckY + 1.28, z);
      finTops.setMatrixAt(n, m);
      n++;
    }
  }
  for (const im of [posts, caps, fins, finTops]) {
    im.castShadow = im.receiveShadow = true;
    group.add(im);
  }

  // ---- Curved bands: handrail (.15 x .12, center .86 above deck) and
  //      lower carved panel band (.13 wide, .09 to .39 above deck)
  function makeBand(width, height, centerOffset, matRef) {
    const geo = new THREE.BoxGeometry(width, height, 13.5, 1, 1, 18);
    const p = geo.attributes.position;
    for (let i = 0; i < p.count; i++) {
      const z = p.getZ(i);
      const deckY = rowAt(z)[1];
      p.setY(i, p.getY(i) + deckY + centerOffset);
    }
    geo.computeVertexNormals();
    const mesh = new THREE.Mesh(geo, matRef);
    mesh.castShadow = mesh.receiveShadow = true;
    return mesh;
  }
  for (const sx of [-1, 1]) {
    const rail = makeBand(0.15, 0.12, 0.86, railMat);
    rail.position.x = sx * 2.30;
    group.add(rail);
    const panel = makeBand(0.13, 0.30, 0.24, panelMat);
    panel.position.x = sx * 2.30;
    group.add(panel);
  }

  return group;
}

const REF = buildBridge();

export function bridge(w, length, rise) {
  const g = REF.clone();
  g.scale.set(w / 5, rise / 2.3, length / 15);
  return g;
}
