import * as THREE from 'three';

// Study 03 · Curtain wall — premium steel-blue high-rise glass material.
// Single named export: glass(cols, rows, seed) -> MeshStandardMaterial
// Two 1024x2048 sRGB canvas textures (map + emissiveMap), mipmapped, anisotropic.

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const W = 1024, H = 2048;

function lerp(a, b, t) { return a + (b - a) * t; }
function clamp01(v) { return v < 0 ? 0 : v > 1 ? 1 : v; }

// Smooth 1D value noise from a seeded permutation
function makeNoise1D(rnd, n) {
  const p = new Float32Array(n);
  for (let i = 0; i < n; i++) p[i] = rnd();
  return (x) => {
    const i = Math.floor(x) % n, f = x - Math.floor(x);
    const u = f * f * (3 - 2 * f);
    return lerp(p[i], p[(i + 1) % n], u);
  };
}

function makeCanvas() {
  const c = document.createElement('canvas');
  c.width = W; c.height = H;
  return c;
}

function finishTexture(c) {
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.generateMipmaps = true;
  t.minFilter = THREE.LinearMipmapLinearFilter;
  t.magFilter = THREE.LinearFilter;
  t.anisotropy = 8;
  t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping;
  return t;
}

// Vertical glass gradient: deep graphite base -> silvery cerulean upper
function glassColor(t) {
  // t: 0 = bottom, 1 = top
  const r = lerp(24, 96, Math.pow(t, 0.85));
  const g = lerp(30, 118, Math.pow(t, 0.85));
  const b = lerp(40, 148, Math.pow(t, 0.85));
  return [r, g, b];
}

export function glass(cols = 32, rows = 72, seed = 1) {
  const rnd = mulberry32(seed * 2654435761);
  const n1 = makeNoise1D(rnd, 64);
  const n2 = makeNoise1D(rnd, 32);
  const n3 = makeNoise1D(rnd, 16);

  const cw = W / cols;
  const ch = H / rows;

  // ---------- MAP (daytime glass) ----------
  const cMap = makeCanvas();
  const g = cMap.getContext('2d');

  // Base vertical gradient
  const grad = g.createLinearGradient(0, H, 0, 0);
  for (let s = 0; s <= 10; s++) {
    const t = s / 10;
    const [r, gg, b] = glassColor(t);
    grad.addColorStop(t, `rgb(${r | 0},${gg | 0},${b | 0})`);
  }
  g.fillStyle = grad;
  g.fillRect(0, 0, W, H);

  // Broad soft irregular horizon band (planar sky reflection)
  const horizonY = H * (0.55 + n1(3.7) * 0.12);
  const bandH = H * (0.10 + n2(8.1) * 0.06);
  const hg = g.createLinearGradient(0, horizonY - bandH, 0, horizonY + bandH);
  hg.addColorStop(0, 'rgba(150,170,190,0)');
  hg.addColorStop(0.45, 'rgba(168,186,205,0.34)');
  hg.addColorStop(0.55, 'rgba(178,196,214,0.40)');
  hg.addColorStop(1, 'rgba(150,170,190,0)');
  g.fillStyle = hg;
  g.fillRect(0, horizonY - bandH, W, bandH * 2);

  // Distant tower silhouette reflections (layered, subtle)
  const towers = 5 + (n1(11.3) * 4 | 0);
  for (let i = 0; i < towers; i++) {
    const tx = n1(20 + i * 3.1) * W;
    const tw = 30 + n2(30 + i * 2.3) * 90;
    const th = H * (0.18 + n3(40 + i) * 0.3);
    const ty = horizonY - th * (0.3 + n1(50 + i) * 0.5);
    const a = 0.05 + n2(60 + i) * 0.07;
    const tg = g.createLinearGradient(tx - tw / 2, 0, tx + tw / 2, 0);
    tg.addColorStop(0, 'rgba(40,52,66,0)');
    tg.addColorStop(0.5, `rgba(40,52,66,${a})`);
    tg.addColorStop(1, 'rgba(40,52,66,0)');
    g.fillStyle = tg;
    g.fillRect(tx - tw / 2, ty, tw, th);
  }

  // Wispy cloud light streaks
  for (let i = 0; i < 7; i++) {
    const cy = H * (0.15 + n1(70 + i * 4.7) * 0.6);
    const cx = n2(80 + i * 3.3) * W;
    const cw2 = 120 + n3(90 + i) * 300;
    const chh = 14 + n1(100 + i) * 30;
    const a = 0.04 + n2(110 + i) * 0.06;
    const cg = g.createRadialGradient(cx, cy, 0, cx, cy, cw2);
    cg.addColorStop(0, `rgba(210,222,235,${a})`);
    cg.addColorStop(1, 'rgba(210,222,235,0)');
    g.save();
    g.translate(cx, cy);
    g.scale(1, chh / cw2);
    g.translate(-cx, -cy);
    g.fillStyle = cg;
    g.fillRect(cx - cw2, cy - cw2, cw2 * 2, cw2 * 2);
    g.restore();
  }

  // Varying vertical streaks at building scale
  for (let i = 0; i < 14; i++) {
    const sx = n1(120 + i * 5.9) * W;
    const sw = 8 + n2(130 + i) * 40;
    const a = 0.03 + n3(140 + i) * 0.05;
    const light = n1(150 + i) > 0.5;
    const col = light ? '200,214,228' : '30,40,52';
    const sg = g.createLinearGradient(sx - sw / 2, 0, sx + sw / 2, 0);
    sg.addColorStop(0, `rgba(${col},0)`);
    sg.addColorStop(0.5, `rgba(${col},${a})`);
    sg.addColorStop(1, `rgba(${col},0)`);
    g.fillStyle = sg;
    g.fillRect(sx - sw / 2, 0, sw, H);
  }

  // Per-window tint variation + blinds (subtle, controlled)
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const x = c * cw, y = H - (r + 1) * ch;
      const v = n1(200 + r * 37 + c * 1.3);
      const a = 0.02 + v * 0.05;
      const warm = n2(300 + r * 13 + c * 0.7) > 0.72;
      g.fillStyle = warm
        ? `rgba(120,128,140,${a})`
        : `rgba(70,86,104,${a})`;
      g.fillRect(x + 1, y + 1, cw - 2, ch - 2);
      // blinds: faint horizontal lines in some windows
      if (n3(400 + r * 7 + c * 0.31) > 0.6) {
        g.fillStyle = 'rgba(255,255,255,0.03)';
        for (let b = 1; b < 4; b++) {
          g.fillRect(x + 2, y + (ch * b) / 4, cw - 4, 1);
        }
      }
    }
  }

  // Spandrels: dark narrow horizontal graphite bands
  const spandrelFrac = 0.16;
  for (let r = 0; r <= rows; r++) {
    const y = H - r * ch;
    const sh = ch * spandrelFrac;
    const sg = g.createLinearGradient(0, y - sh / 2, 0, y + sh / 2);
    sg.addColorStop(0, 'rgba(18,22,28,0)');
    sg.addColorStop(0.35, 'rgba(18,22,28,0.85)');
    sg.addColorStop(0.65, 'rgba(16,20,26,0.9)');
    sg.addColorStop(1, 'rgba(18,22,28,0)');
    g.fillStyle = sg;
    g.fillRect(0, y - sh / 2, W, sh);
  }

  // Mullions: thin champagne-silver verticals
  for (let c = 0; c <= cols; c++) {
    const x = c * cw;
    const mg = g.createLinearGradient(x - 2, 0, x + 2, 0);
    mg.addColorStop(0, 'rgba(196,186,164,0)');
    mg.addColorStop(0.5, 'rgba(206,196,172,0.55)');
    mg.addColorStop(1, 'rgba(196,186,164,0)');
    g.fillStyle = mg;
    g.fillRect(x - 2, 0, 4, H);
  }

  // Interior ceiling lines (faint, just above spandrels)
  g.fillStyle = 'rgba(220,228,238,0.05)';
  for (let r = 0; r < rows; r++) {
    const y = H - (r + 1) * ch + ch * (1 - spandrelFrac) * 0.9;
    g.fillRect(0, y, W, 1);
  }

  // Soft shadow under each spandrel
  for (let r = 0; r < rows; r++) {
    const y = H - r * ch + ch * spandrelFrac * 0.5;
    const shg = g.createLinearGradient(0, y, 0, y + ch * 0.12);
    shg.addColorStop(0, 'rgba(0,0,0,0.18)');
    shg.addColorStop(1, 'rgba(0,0,0,0)');
    g.fillStyle = shg;
    g.fillRect(0, y, W, ch * 0.12);
  }

  // ---------- EMISSIVE MAP (dusk interior lights) ----------
  const cEm = makeCanvas();
  const e = cEm.getContext('2d');
  e.fillStyle = '#000000';
  e.fillRect(0, 0, W, H);

  // Lit windows: 8–14% of windows, grouped into suites of 2–6 neighbors
  const litFrac = 0.08 + rnd() * 0.06;
  const litCount = Math.round(cols * rows * litFrac);
  const lit = new Set();
  let placed = 0;
  let guard = 0;
  while (placed < litCount && guard < 20000) {
    guard++;
    const c0 = (rnd() * cols) | 0;
    const r0 = (rnd() * rows) | 0;
    const suite = 2 + ((rnd() * 5) | 0); // 2..6
    for (let k = 0; k < suite; k++) {
      const c = c0 + k;
      if (c >= cols) break;
      const key = r0 * cols + c;
      if (!lit.has(key)) {
        lit.add(key);
        placed++;
      }
    }
  }

  for (const key of lit) {
    const r = (key / cols) | 0;
    const c = key % cols;
    const x = c * cw, y = H - (r + 1) * ch;
    const glassX = x + cw * 0.12, glassW = cw * 0.76;
    const glassY = y + ch * 0.18, glassH = ch * 0.62;
    // warm soft ivory / pale neutral
    const warm = rnd() > 0.35;
    const base = warm ? [255, 236, 200] : [235, 238, 240];
    const a = 0.5 + rnd() * 0.35;
    // fine strips: vertical room divisions, translucent shades
    const rooms = 2 + ((rnd() * 3) | 0);
    const rw = glassW / rooms;
    for (let rm = 0; rm < rooms; rm++) {
      const on = rnd() > 0.25;
      if (!on) continue;
      const rx = glassX + rm * rw;
      const shade = 0.55 + rnd() * 0.45;
      const rg = e.createLinearGradient(0, glassY, 0, glassY + glassH);
      rg.addColorStop(0, `rgba(${base[0]},${base[1]},${base[2]},${a * shade * 0.5})`);
      rg.addColorStop(0.5, `rgba(${base[0]},${base[1]},${base[2]},${a * shade})`);
      rg.addColorStop(1, `rgba(${base[0]},${base[1]},${base[2]},${a * shade * 0.7})`);
      e.fillStyle = rg;
      e.fillRect(rx + 1, glassY, rw - 2, glassH);
      // highlight strip near top
      e.fillStyle = `rgba(255,255,255,${a * 0.18})`;
      e.fillRect(rx + 1, glassY, rw - 2, glassH * 0.12);
    }
    // vertical room division lines (dark)
    e.fillStyle = 'rgba(0,0,0,0.5)';
    for (let rm = 1; rm < rooms; rm++) {
      e.fillRect(glassX + rm * rw - 1, glassY, 2, glassH);
    }
  }

  const map = finishTexture(cMap);
  const emissiveMap = finishTexture(cEm);

  return new THREE.MeshStandardMaterial({
    map,
    emissive: new THREE.Color(0xffffff),
    emissiveMap,
    emissiveIntensity: 0.85,
    roughness: 0.27,
    metalness: 0.35,
    envMapIntensity: 1.0,
  });
}
