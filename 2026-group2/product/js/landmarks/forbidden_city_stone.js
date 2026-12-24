// forbidden_city_stone.js — triple Sumeru marble terrace, balustrades, stairs, ramp, vessels.
import * as THREE from 'three';
import { rng, makeCanvasTexture, marblePavingTexture, instanced } from '../geo_kit.js';


const C = {
  marble: 0xd8d3c6, marbleDark: 0xb7b1a2, ivory: 0xe9e4d4,
  shadow: 0x8f8a7c, bronze: 0x6e5a33,
};

function stoneMat(color, rough = 0.85) {
  return new THREE.MeshStandardMaterial({ color, roughness: rough, metalness: 0.02 });
}

/* subtle stone grain bump to break flat white */
function stoneBumpTexture(seed) {
  const r = rng(seed);
  return makeCanvasTexture(256, (ctx, s) => {
    ctx.fillStyle = '#808080'; ctx.fillRect(0, 0, s, s);
    for (let i = 0; i < 900; i++) {
      const v = 100 + Math.floor(r() * 60);
      ctx.fillStyle = `rgb(${v},${v},${v})`;
      ctx.fillRect(r() * s, r() * s, 1 + r() * 3, 1 + r() * 3);
    }
    ctx.strokeStyle = 'rgba(60,60,60,0.35)'; ctx.lineWidth = 1;
    for (let i = 0; i < 6; i++) {
      ctx.beginPath();
      ctx.moveTo(0, r() * s); ctx.lineTo(s, r() * s); ctx.stroke();
    }
  }, { repeat: [4, 2] });
}

/* carved relief panel texture (cloud / lotus scroll) */
function reliefTexture(seed) {
  const r = rng(seed);
  return makeCanvasTexture(256, (ctx, s) => {
    ctx.fillStyle = '#cfc9ba'; ctx.fillRect(0, 0, s, s);
    ctx.strokeStyle = 'rgba(120,114,100,0.55)'; ctx.lineWidth = 3;
    ctx.strokeRect(10, 10, s - 20, s - 20);
    ctx.lineWidth = 2;
    for (let i = 0; i < 7; i++) {
      const x = 30 + r() * (s - 60), y = 30 + r() * (s - 60);
      ctx.beginPath();
      ctx.arc(x, y, 12 + r() * 16, r() * Math.PI, r() * Math.PI + 4 + r() * 2);
      ctx.stroke();
    }
    ctx.fillStyle = 'rgba(255,255,255,0.10)';
    ctx.fillRect(0, 0, s, 14);
  }, { srgb: true });
}

/* one balustrade run: posts + finials + panels + rails.
   axis 'x': runs along X at fixed z; axis 'z': runs along Z at fixed x.
   endPost: 0 = no posts at either end, 1 = one end, 2 = both ends. */
function balustradeRun(a0, a1, y, fixed, axis, endPost, out) {
  const len = a1 - a0;
  const n = Math.max(1, Math.round(len / 1.55));
  const step = len / n;
  const put = (a, extra) => {
    const t = { y: extra.y, [axis === 'x' ? 'x' : 'z']: a, [axis === 'x' ? 'z' : 'x']: fixed };
    out[extra.key].push(t);
  };
  for (let i = 0; i <= n; i++) {
    const a = a0 + i * step;
    const isEnd = i === 0 || i === n;
    if (isEnd ? endPost >= (i === 0 ? 1 : 2) : true) {
      put(a, { y: y + 0.42, key: 'posts' });
      put(a, { y: y + 0.98, key: 'finials' });
    }
    if (i < n) {
      const am = a + step / 2;
      if (axis === 'x') {
        out.panels.push({ x: am, y: y + 0.42, z: fixed + 0.012 });
        out.rails.push({ x: am, y: y + 0.72, z: fixed });
      } else {
        out.panels.push({ x: fixed + 0.012, y: y + 0.42, z: am, ry: Math.PI / 2 });
        out.rails.push({ x: fixed, y: y + 0.72, z: am, ry: Math.PI / 2 });
      }
    }
  }
}

export function buildTerrace() {
  const g = new THREE.Group();
  g.name = 'terrace';
  const r = rng(11);
  const paving = marblePavingTexture(7, 512);
  const relief = reliefTexture(21);
  const bump = stoneBumpTexture(3);
  const mMarble = stoneMat(C.marble); mMarble.bumpMap = bump; mMarble.bumpScale = 0.12;
  const mDark = stoneMat(C.marbleDark, 0.9); mDark.bumpMap = bump; mDark.bumpScale = 0.1;
  const mIvory = stoneMat(C.ivory, 0.7); mIvory.bumpMap = bump; mIvory.bumpScale = 0.08;
  mMarble.shadowSide = THREE.DoubleSide;
  const mShadow = stoneMat(C.shadow, 0.95);
  const mBronze = new THREE.MeshStandardMaterial({ color: C.bronze, roughness: 0.45, metalness: 0.75 });
  const mPanel = new THREE.MeshStandardMaterial({ map: relief, color: 0xd6d0c0, roughness: 0.85 });

  const tiers = [
    { w: 55, d: 35, h: 1.74, y: 0 },
    { w: 50, d: 31.5, h: 1.64, y: 1.8 },
    { w: 45, d: 28, h: 1.60, y: 3.5 },
  ];
  const stairX = [0, -15.5, 15.5]; // central + two side flights (south)
  const stairHalf = 2.6;

  tiers.forEach((t, ti) => {
    const top = t.y + t.h;
    // body with inset warm-grey course + shadow band + ivory lip
    const body = new THREE.Mesh(new THREE.BoxGeometry(t.w, t.h, t.d), mMarble);
    body.position.y = t.y + t.h / 2;
    body.receiveShadow = true;
    g.add(body);
    // tonal gradient in the vertical tier course (darker at the base)
    const course = new THREE.Mesh(new THREE.BoxGeometry(t.w + 0.06, t.h * 0.42, t.d + 0.06), mDark);
    course.position.y = t.y + t.h * 0.28;
    g.add(course);
    const courseHi = new THREE.Mesh(new THREE.BoxGeometry(t.w + 0.05, t.h * 0.3, t.d + 0.05),
      new THREE.MeshStandardMaterial({ color: 0xc9c3b4, roughness: 0.9 }));
    courseHi.position.y = t.y + t.h * 0.62;
    g.add(courseHi);
    // ivory lip: top sits 0.02 above the body top; paving (0.06 thick) rests
    // directly on the body so finished paving tops are 1.80 / 3.50 / 5.16
    const lipTop = top + 0.02;
    const lip = new THREE.Mesh(new THREE.BoxGeometry(t.w + 0.22, 0.16, t.d + 0.22), mIvory);
    lip.position.y = lipTop - 0.08;
    g.add(lip);
    // inset shadow line beneath the lip (kept below the paving top so it never
    // reads as a higher surface at the stair/landing junction)
    const underLip = new THREE.Mesh(new THREE.BoxGeometry(t.w + 0.18, 0.03, t.d + 0.18), mShadow);
    underLip.position.y = top - 0.19;
    g.add(underLip);
    const shadowBand = new THREE.Mesh(new THREE.BoxGeometry(t.w + 0.1, 0.1, t.d + 0.1), mShadow);
    shadowBand.position.y = t.y + 0.05;
    g.add(shadowBand);
    // aged paving top (0.06 thick, laid directly on the body top)
    const pavTop = top + 0.06;
    const pav = new THREE.Mesh(new THREE.BoxGeometry(t.w - 0.3, 0.06, t.d - 0.3),
      new THREE.MeshStandardMaterial({ map: paving, color: 0xcfc9bb, roughness: 0.9 }));
    pav.position.y = top + 0.03;
    pav.receiveShadow = true;
    g.add(pav);
    // real slab joins: thin dark grout lines across the paving
    const grout = [];
    for (let gx = -t.w / 2 + 4; gx < t.w / 2 - 2; gx += 4) {
      grout.push({ x: gx, y: pavTop + 0.002, z: 0, sx: 0.03, sy: 0.012, sz: t.d - 0.5 });
    }
    for (let gz = -t.d / 2 + 4; gz < t.d / 2 - 2; gz += 4) {
      grout.push({ x: 0, y: pavTop + 0.002, z: gz, sx: t.w - 0.5, sy: 0.012, sz: 0.03 });
    }
    g.add(instanced(new THREE.BoxGeometry(1, 1, 1), mShadow, grout));

    // balustrades on this tier (interrupted for stairs on south face)
    const B = { posts: [], finials: [], panels: [], rails: [] };
    const y = top;
    const zF = t.d / 2, zB = -t.d / 2, xL = -t.w / 2, xR = t.w / 2;
    // south face: split around stair gaps (corner posts shared with side runs)
    const gaps = stairX.map(sx => [sx - stairHalf, sx + stairHalf]).sort((a, b) => a[0] - b[0]);
    let cursor = xL;
    for (const [a, b] of gaps) {
      if (a - cursor > 1.2) balustradeRun(cursor, a, y, zF, 'x', 2, B);
      cursor = b;
    }
    if (xR - cursor > 1.2) balustradeRun(cursor, xR, y, zF, 'x', 2, B);
    balustradeRun(xL, xR, y, zB, 'x', 2, B); // single north run with both endpoint posts
    // east / west faces (panels/rails rotated 90 deg about Y, no doubled corners)
    balustradeRun(zB, zF, y, xL, 'z', 0, B);
    balustradeRun(zB, zF, y, xR, 'z', 0, B);
    g.add(instanced(new THREE.BoxGeometry(0.26, 0.84, 0.26), mIvory, B.posts));
    g.add(instanced(new THREE.SphereGeometry(0.17, 10, 8), mIvory, B.finials));
    g.add(instanced(new THREE.BoxGeometry(1.3, 0.6, 0.09), mPanel, B.panels));
    g.add(instanced(new THREE.BoxGeometry(1.5, 0.1, 0.2), mIvory, B.rails));
  });

  /* ---------- stairs (south, +Z): 3 flights x 24 solid treads, instanced ---------- */
  const topY = 5.16;
  const stairGeo = new THREE.BoxGeometry(1, 1, 1);
  const nSteps = 24, rise = 0.215, treadD = 0.36;
  const zTop = 14.18, zBot = 22.46; // tread centers, north to south
  const stairW = 4.8;
  const treadT = [];
  stairX.forEach((sx, si) => {
    for (let i = 0; i < nSteps; i++) {
      const topH = topY - i * rise; // 5.160 ... 0.215
      const z = zTop + i * treadD;
      // solid closed step from ground to its own top; uniform 0.36 tread depth
      treadT.push({ x: sx, y: topH / 2, z, sx: stairW, sy: topH, sz: treadD });
    }
  });
  const treads = instanced(stairGeo, mMarble, treadT);
  g.add(treads);

  /* inclined paired marble curbs + newel posts, one pair per flight */
  const slope = Math.atan2(topY, zBot - zTop + treadD); // ~0.538 rad
  const curbLen = 10.064;
  const curbT = [], newelT = [], headT = [];
  stairX.forEach((sx, si) => {
    const off = si === 0 ? 2.62 : 2.52;
    [-off, off].forEach(dx => {
      curbT.push({ x: sx + dx, y: 2.72, z: 18.32, rx: slope, sx: 0.21, sy: 0.42, sz: curbLen });
      // low square newel posts + round carved heads at both ends
      const zN = 18.32 - curbLen / 2 * Math.cos(slope), yN = 2.72 + curbLen / 2 * Math.sin(slope);
      const zS = 18.32 + curbLen / 2 * Math.cos(slope), yS = 2.72 - curbLen / 2 * Math.sin(slope);
      newelT.push({ x: sx + dx, y: yN + 0.18, z: zN, sx: 0.3, sy: 0.36, sz: 0.3 });
      newelT.push({ x: sx + dx, y: yS + 0.18, z: zS, sx: 0.3, sy: 0.36, sz: 0.3 });
      headT.push({ x: sx + dx, y: yN + 0.42, z: zN, sx: 0.34, sy: 0.16, sz: 0.34 });
      headT.push({ x: sx + dx, y: yS + 0.42, z: zS, sx: 0.34, sy: 0.16, sz: 0.34 });
    });
  });
  g.add(instanced(stairGeo, mIvory, curbT));
  g.add(instanced(stairGeo, mIvory, newelT));
  g.add(instanced(stairGeo, mIvory, headT));

  /* imperial ramp: inclined carved slab above the middle flight,
     top surface ~0.12 above the tread noses so it reads clearly */
  const ramp = new THREE.Mesh(new THREE.BoxGeometry(1.35, 0.14, curbLen), mIvory);
  ramp.position.set(0, 2.80, 18.32);
  ramp.rotation.x = slope;
  ramp.castShadow = true; ramp.receiveShadow = true;
  g.add(ramp);
  const rampRelief = new THREE.Mesh(new THREE.BoxGeometry(1.15, 0.06, curbLen - 0.5), mPanel);
  rampRelief.position.set(0, 2.90, 18.32);
  rampRelief.rotation.x = slope;
  g.add(rampRelief);
  // fine raised borders along the ramp edges
  const borderT = [];
  [-0.62, 0.62].forEach(dx => {
    borderT.push({ x: dx, y: 2.90, z: 18.32, rx: slope, sx: 0.07, sy: 0.14, sz: curbLen });
  });
  g.add(instanced(stairGeo, mIvory, borderT));

  /* water spouts under outer cornice (tier 1) */
  const spouts = [];
  for (let i = 0; i < 12; i++) {
    const x = -25 + i * (50 / 11);
    spouts.push({ x, y: 1.55, z: 17.62, rx: 0.5 });
  }
  for (let i = 0; i < 8; i++) {
    const z = -15 + i * (30 / 7);
    spouts.push({ x: -27.62, y: 1.55, z, ry: Math.PI / 2, rx: 0.5 });
    spouts.push({ x: 27.62, y: 1.55, z, ry: -Math.PI / 2, rx: 0.5 });
  }
  g.add(instanced(new THREE.ConeGeometry(0.16, 0.5, 8), mMarble, spouts));

  /* bronze ritual vessels on top terrace */
  const vessel = new THREE.CylinderGeometry(0.32, 0.22, 0.7, 10);
  const vT = [];
  [[-10, 12], [10, 12], [-10, -12], [10, -12], [-18, 0], [18, 0]].forEach(([x, z]) => {
    vT.push({ x, y: topY + 0.35, z });
  });
  g.add(instanced(vessel, mBronze, vT));

  return g;
}
