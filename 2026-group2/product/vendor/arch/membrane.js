import * as THREE from 'three';

// Study 06 · Water Cube — inflated blue ETFE membrane material.
// Single named export: membrane() -> MeshStandardMaterial
// One 1024x1024 sRGB canvas (map + emissiveMap) of 81 shared-edge Voronoi
// cushions, plus a grayscale height canvas (displacement + bump).

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const S = 1024;
const N = 9;
const J = 39;

function lerp(a, b, t) { return a + (b - a) * t; }
function clamp01(v) { return v < 0 ? 0 : v > 1 ? 1 : v; }

// Sutherland–Hodgman clip of poly against half-plane closer to A than B.
// f(P) = |P-A|^2 - |P-B|^2 is linear; keep f <= 0.
function clipPoly(poly, ax, ay, bx, by) {
  const out = [];
  const n = poly.length;
  for (let i = 0; i < n; i++) {
    const p = poly[i], q = poly[(i + 1) % n];
    const fp = (p[0] - ax) * (p[0] - ax) + (p[1] - ay) * (p[1] - ay)
             - (p[0] - bx) * (p[0] - bx) - (p[1] - by) * (p[1] - by);
    const fq = (q[0] - ax) * (q[0] - ax) + (q[1] - ay) * (q[1] - ay)
             - (q[0] - bx) * (q[0] - bx) - (q[1] - by) * (q[1] - by);
    if (fp <= 0) out.push(p);
    if ((fp <= 0) !== (fq <= 0)) {
      const t = fp / (fp - fq);
      out.push([p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t]);
    }
  }
  return out;
}

function voronoi(sites) {
  const polys = [];
  for (let i = 0; i < sites.length; i++) {
    let poly = [[0, 0], [S, 0], [S, S], [0, S]];
    const A = sites[i];
    for (let j = 0; j < sites.length; j++) {
      if (j === i) continue;
      poly = clipPoly(poly, A[0], A[1], sites[j][0], sites[j][1]);
      if (poly.length < 3) break;
    }
    polys.push(poly);
  }
  return polys;
}

function polyPath(g, poly) {
  g.beginPath();
  g.moveTo(poly[0][0], poly[0][1]);
  for (let i = 1; i < poly.length; i++) g.lineTo(poly[i][0], poly[i][1]);
  g.closePath();
}

function finishTex(c, srgb) {
  const t = new THREE.CanvasTexture(c);
  if (srgb) t.colorSpace = THREE.SRGBColorSpace;
  t.generateMipmaps = true;
  t.minFilter = THREE.LinearMipmapLinearFilter;
  t.magFilter = THREE.LinearFilter;
  t.anisotropy = 8;
  t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping;
  return t;
}

export function membrane() {
  const rnd = mulberry32(0x5eed);

  // 81 sites: one per grid square, seeded jitter up to ±39 px
  const sites = [];
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      sites.push([
        (c + 0.5) * (S / N) + (rnd() * 2 - 1) * J,
        (r + 0.5) * (S / N) + (rnd() * 2 - 1) * J,
      ]);
    }
  }
  const polys = voronoi(sites);

  // seams: one [x1,y1,x2,y2] per polygon edge, normalized by 1024
  const seams = [];
  for (const poly of polys) {
    for (let i = 0; i < poly.length; i++) {
      const a = poly[i], b = poly[(i + 1) % poly.length];
      seams.push([a[0] / S, a[1] / S, b[0] / S, b[1] / S]);
    }
  }

  // ---------- COLOR CANVAS (map + emissiveMap) ----------
  const cMap = document.createElement('canvas');
  cMap.width = cMap.height = S;
  const g = cMap.getContext('2d');
  g.fillStyle = '#1769b6';
  g.fillRect(0, 0, S, S);

  for (let i = 0; i < polys.length; i++) {
    const poly = polys[i];
    let cx = 0, cy = 0;
    for (const p of poly) { cx += p[0]; cy += p[1]; }
    cx /= poly.length; cy /= poly.length;
    const rad = 118 + rnd() * 46;

    // off-center radial: glacier highlight -> azure -> cobalt edge
    const hx = cx - rad * 0.42, hy = cy - rad * 0.46;
    const v = rnd();
    const cr = lerp(141, 120, v), cg = lerp(217, 205, v), cb = lerp(249, 255, v);
    const grad = g.createRadialGradient(hx, hy, rad * 0.06, cx, cy, rad * 1.55);
    grad.addColorStop(0, `rgb(${cr | 0},${cg | 0},${cb | 0})`);
    grad.addColorStop(0.42, 'rgb(45,165,219)');
    grad.addColorStop(1, 'rgb(23,105,182)');
    polyPath(g, poly);
    g.fillStyle = grad;
    g.fill();

    // soft shadow along the inner perimeter
    polyPath(g, poly);
    g.lineWidth = 13;
    g.strokeStyle = 'rgba(10,42,84,0.30)';
    g.stroke();

    // delicate curved reflected sky arc near the upper edge
    g.save();
    polyPath(g, poly);
    g.clip();
    const ay = cy - rad * 0.55;
    const ag = g.createLinearGradient(0, ay - 26, 0, ay + 26);
    ag.addColorStop(0, 'rgba(214,240,255,0)');
    ag.addColorStop(0.5, 'rgba(214,240,255,0.30)');
    ag.addColorStop(1, 'rgba(214,240,255,0)');
    g.fillStyle = ag;
    g.fillRect(cx - rad, ay - 26, rad * 2, 52);
    g.restore();
  }

  // fine pearl shared seams
  g.lineCap = 'round';
  g.lineJoin = 'round';
  g.strokeStyle = 'rgba(226,240,250,0.55)';
  g.lineWidth = 2.4;
  g.beginPath();
  for (const [x1, y1, x2, y2] of seams) {
    g.moveTo(x1 * S, y1 * S);
    g.lineTo(x2 * S, y2 * S);
  }
  g.stroke();

  // ---------- HEIGHT CANVAS (grayscale, no color space) ----------
  const cH = document.createElement('canvas');
  cH.width = cH.height = S;
  const h = cH.getContext('2d');
  h.fillStyle = '#000000';
  h.fillRect(0, 0, S, S);
  for (let i = 0; i < polys.length; i++) {
    const poly = polys[i];
    let cx = 0, cy = 0;
    for (const p of poly) { cx += p[0]; cy += p[1]; }
    cx /= poly.length; cy /= poly.length;
    const rad = 118 + rnd() * 46;
    const hx = cx - rad * 0.30, hy = cy - rad * 0.34;
    const hg = h.createRadialGradient(hx, hy, rad * 0.05, cx, cy, rad * 1.35);
    hg.addColorStop(0, 'rgb(235,235,235)');
    hg.addColorStop(0.55, 'rgb(150,150,150)');
    hg.addColorStop(1, 'rgb(0,0,0)');
    polyPath(h, poly);
    h.fillStyle = hg;
    h.fill();
  }

  const map = finishTex(cMap, true);
  const height = finishTex(cH, false);

  const mat = new THREE.MeshStandardMaterial({
    map,
    emissive: new THREE.Color(0xbfe4ff),
    emissiveMap: map,
    emissiveIntensity: 0.48,
    roughness: 0.22,
    metalness: 0.12,
    displacementMap: height,
    displacementScale: 0.17,
    bumpMap: height,
    bumpScale: 0.35,
  });
  mat.userData.seams = seams;
  return mat;
}
