// olympic_birds_nest.js — Bird's Nest stadium at (-64,0,-48).
import * as THREE from 'three';
import { lattice, membrane } from 'arch_sdk';
import { rng, instanced, makeCanvasTexture } from '../geo_kit.js';

const X = -64, Z = -48;

export function buildBirdsNest(atmosphere) {
  const g = new THREE.Group();
  g.name = 'birds_nest';
  g.position.set(X, 0, Z);
  const r = rng(20240808);

  /* ---------- podium: gently sloping stone with portals ---------- */
  const stone = new THREE.MeshStandardMaterial({ color: 0xb8b2a4, roughness: 0.85, metalness: 0.05 });
  const podium = new THREE.Mesh(new THREE.CylinderGeometry(24.5, 26.5, 2.2, 48, 1, false), stone);
  podium.scale.set(1.0, 1, 1.12);
  podium.position.y = 1.1;
  podium.castShadow = podium.receiveShadow = true;
  g.add(podium);
  // smaller radial paving rings on the plain podium face
  const ringMat = new THREE.MeshStandardMaterial({ color: 0xa8a294, roughness: 0.9 });
  for (const rr of [25.4, 26.0]) {
    const pr = new THREE.Mesh(new THREE.TorusGeometry(rr, 0.05, 6, 72), ringMat);
    pr.rotation.x = Math.PI / 2;
    pr.scale.set(1, 1.12, 1);
    pr.position.y = 0.06;
    g.add(pr);
  }
  // wide elliptical step bands hugging the podium base
  for (const [rr, yy] of [[27.4, 0.09], [28.6, 0.05]]) {
    const band = new THREE.Mesh(new THREE.CylinderGeometry(rr, rr + 0.5, yy * 2, 64, 1, true), stone);
    band.scale.set(1, 1, 1.12);
    band.position.y = yy;
    band.receiveShadow = true;
    g.add(band);
  }
  // recessed entry glazing + warm windows just inside the steel at its foot
  const glazeMat = new THREE.MeshStandardMaterial({
    color: 0x1a2430, roughness: 0.2, metalness: 0.4,
    emissive: 0xffb35c, emissiveIntensity: 0.0,
  });
  const mullionMat = new THREE.MeshStandardMaterial({ color: 0x2a2a30, roughness: 0.6, metalness: 0.5 });
  // continuous thin dark glass band hugging the elliptical bowl, warm glazing
  // recessed under the lattice with tangent orientation (like the portals)
  const band = new THREE.Mesh(new THREE.CylinderGeometry(16.5, 16.5, 0.7, 72, 1, true),
    new THREE.MeshStandardMaterial({ color: 0x0d141c, roughness: 0.3, metalness: 0.5,
      emissive: 0xffb35c, emissiveIntensity: 0.0, side: THREE.DoubleSide }));
  band.scale.set(1, 1, 1.12);
  band.position.y = 2.55;
  g.add(band);
  const glazeT = [], mullT = [];
  for (let i = 0; i < 28; i++) {
    const a = (i / 28) * Math.PI * 2;
    glazeT.push({ x: Math.cos(a) * 16.5, y: 2.55, z: Math.sin(a) * 18.48, ry: -a + Math.PI / 2, sx: 0.9, sy: 0.5, sz: 0.2 });
    mullT.push({ x: Math.cos(a) * 16.6, y: 2.55, z: Math.sin(a) * 18.59, ry: -a + Math.PI / 2, sx: 0.08, sy: 0.6, sz: 0.08 });
  }
  g.add(instanced(new THREE.BoxGeometry(1, 1, 1), glazeMat, glazeT));
  g.add(instanced(new THREE.BoxGeometry(1, 1, 1), mullionMat, mullT));
  // circular contact shadow hugging the lattice at ground level
  const contactMat = new THREE.MeshBasicMaterial({
    map: makeCanvasTexture(128, (c, s) => {
      const gr = c.createRadialGradient(s / 2, s / 2, s * 0.32, s / 2, s / 2, s / 2);
      gr.addColorStop(0, 'rgba(0,0,0,0)');
      gr.addColorStop(0.75, 'rgba(0,0,0,0.4)');
      gr.addColorStop(1, 'rgba(0,0,0,0)');
      c.fillStyle = gr;
      c.fillRect(0, 0, s, s);
    }, { srgb: false }),
    transparent: true, depthWrite: false,
  });
  const contact = new THREE.Mesh(new THREE.CircleGeometry(0.5, 80), contactMat);
  contact.rotation.x = -Math.PI / 2;
  contact.scale.set(56, 62.72, 1);
  contact.position.y = 0.06;
  g.add(contact);

  // raised paths + stair landings around the podium
  const pathMat = new THREE.MeshStandardMaterial({ color: 0xcfc9bb, roughness: 0.9 });
  const pathT = [];
  for (let i = 0; i < 12; i++) {
    const a = (i / 12) * Math.PI * 2;
    pathT.push({ x: Math.cos(a) * 27.5, y: 0.06, z: Math.sin(a) * 30.5, sx: 3.2, sy: 0.12, sz: 1.4, ry: -a });
  }
  g.add(instanced(new THREE.BoxGeometry(1, 1, 1), pathMat, pathT));
  // stair landings (four cardinal)
  const landT = [];
  for (let i = 0; i < 4; i++) {
    const a = (i / 4) * Math.PI * 2 + Math.PI / 4;
    landT.push({ x: Math.cos(a) * 29, y: 0.18, z: Math.sin(a) * 31.5, sx: 4.5, sy: 0.36, sz: 2.2, ry: -a });
  }
  g.add(instanced(new THREE.BoxGeometry(1, 1, 1), pathMat, landT));

  // illuminated portals (four glowing arches)
  const portalMat = new THREE.MeshStandardMaterial({
    color: 0x2a2a30, roughness: 0.6, emissive: 0xffb35c, emissiveIntensity: 0.0,
  });
  const portalT = [];
  for (let i = 0; i < 4; i++) {
    const a = (i / 4) * Math.PI * 2;
    portalT.push({ x: Math.cos(a) * 16.5, y: 2.55, z: Math.sin(a) * 18.48, ry: -a + Math.PI / 2, sx: 0.8, sy: 0.5, sz: 0.35 });
  }
  g.add(instanced(new THREE.BoxGeometry(1, 1, 1), portalMat, portalT));

  /* ---------- interior bowl: stepped elliptical seating rings ---------- */
  // deep lit vermilion glow beneath the silver ribbons: real material
  // emission, warm inside / silver skin, no point sources in the middle
  const bowlMat = new THREE.MeshStandardMaterial({
    color: 0x7a3a2e, roughness: 0.65, metalness: 0.15, side: THREE.DoubleSide,
    emissive: 0x8a2418, emissiveIntensity: 0.0,
  });
  const bronzeMat = new THREE.MeshStandardMaterial({
    color: 0xb07a3a, roughness: 0.4, metalness: 0.6, side: THREE.DoubleSide,
    emissive: 0x6a1c12, emissiveIntensity: 0.0,
  });
  const rows = 9;
  for (let i = 0; i < rows; i++) {
    const t = i / (rows - 1);
    const rIn = 11.7 + t * 5.3, rOut = rIn + 0.75;
    const y = 2.35 + t * 5.15;
    // stepped elliptical seating ring (flat annulus, double sided)
    const ring = new THREE.Mesh(new THREE.RingGeometry(rIn, rOut, 72), i % 2 ? bronzeMat : bowlMat);
    ring.rotation.x = -Math.PI / 2;
    ring.scale.set(1, 1.12, 1);
    ring.position.y = y;
    ring.castShadow = ring.receiveShadow = true;
    g.add(ring);
    // short outer vertical riser, double sided so the inner face is visible
    const riser = new THREE.Mesh(new THREE.CylinderGeometry(rOut, rOut, 0.62, 72, 1, true), bowlMat);
    riser.scale.set(1, 1, 1.12);
    riser.position.y = y + 0.31;
    riser.castShadow = true;
    g.add(riser);
    // inner riser closes the thin gap through the seating steps
    const inner = new THREE.Mesh(new THREE.CylinderGeometry(rIn, rIn, 0.62, 72, 1, true), bowlMat);
    inner.scale.set(1, 1, 1.12);
    inner.position.y = y + 0.31;
    g.add(inner);
  }
  // pale narrow radial stairs through the banking + dark aisles
  const stairMat = new THREE.MeshStandardMaterial({ color: 0xd8d2c4, roughness: 0.85 });
  const aisleMat = new THREE.MeshStandardMaterial({ color: 0x2e0f0c, roughness: 0.8 });
  const stairT = [], aisleT = [];
  for (let i = 0; i < 24; i++) {
    const a = (i / 24) * Math.PI * 2;
    stairT.push({ x: Math.cos(a) * 14.3, y: 4.9, z: Math.sin(a) * 16.0, ry: -a, sx: 0.3, sy: 5.2, sz: 0.5 });
    if (i % 4 === 2) aisleT.push({ x: Math.cos(a) * 16.9, y: 7.35, z: Math.sin(a) * 18.9, ry: -a, sx: 0.22, sy: 0.5, sz: 0.8 });
  }
  g.add(instanced(new THREE.BoxGeometry(1, 1, 1), stairMat, stairT));
  g.add(instanced(new THREE.BoxGeometry(1, 1, 1), aisleMat, aisleT));
  // terracotta and muted crimson seat patterns on the outer terrace
  const seatMatA = new THREE.MeshStandardMaterial({ color: 0xb06a4a, roughness: 0.9 });
  const seatMatB = new THREE.MeshStandardMaterial({ color: 0x8a3a3a, roughness: 0.9 });
  const seatT = [];
  for (let i = 0; i < 48; i++) {
    const a = (i / 48) * Math.PI * 2;
    seatT.push({ x: Math.cos(a) * 17.6, y: 7.42, z: Math.sin(a) * 19.7, ry: -a, sx: 0.5, sy: 0.12, sz: 0.9 });
  }
  g.add(instanced(new THREE.BoxGeometry(1, 1, 1), seatMatA, seatT.filter((_, i) => i % 2 === 0)));
  g.add(instanced(new THREE.BoxGeometry(1, 1, 1), seatMatB, seatT.filter((_, i) => i % 2 === 1)));

  /* ---------- pitch, mowing stripes, track ---------- */
  const pitchTex = makeCanvasTexture(512, (ctx, s) => {
    ctx.fillStyle = '#2f7a33'; ctx.fillRect(0, 0, s, s);
    for (let i = 0; i < 16; i++) {
      if (i % 2) { ctx.fillStyle = 'rgba(255,255,255,0.06)'; ctx.fillRect(0, i * s / 16, s, s / 16); }
    }
    ctx.strokeStyle = 'rgba(255,255,255,0.85)'; ctx.lineWidth = 3;
    // long axis runs north-south (canvas Y)
    ctx.strokeRect(s * 0.24, s * 0.145, s * 0.52, s * 0.71);
    ctx.beginPath(); ctx.arc(s / 2, s / 2, s * 0.09, 0, Math.PI * 2); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(s * 0.24, s / 2); ctx.lineTo(s * 0.76, s / 2); ctx.stroke();
    // two penalty areas, centered on the top and bottom goal lines
    ctx.strokeRect(s * 0.347, s * 0.145, s * 0.306, s * 0.11);
    ctx.strokeRect(s * 0.347, s * 0.745, s * 0.306, s * 0.11);
    // small goals
    ctx.fillStyle = 'rgba(255,255,255,0.9)';
    ctx.fillRect(s * 0.42, s * 0.145 - 4, s * 0.16, 4);
    ctx.fillRect(s * 0.42, s * 0.855, s * 0.16, 4);
  });
  const pitch = new THREE.Mesh(new THREE.CircleGeometry(9.18, 64),
    new THREE.MeshStandardMaterial({ map: pitchTex, roughness: 0.95, emissive: 0x1a4a1a, emissiveIntensity: 0.0 }));
  pitch.rotation.x = -Math.PI / 2;
  pitch.scale.set(1, 1.12, 1);
  pitch.position.y = 2.23;
  pitch.receiveShadow = true;
  g.add(pitch);
  // oval red track with lane lines
  const trackTex = makeCanvasTexture(512, (ctx, s) => {
    ctx.fillStyle = '#a8352c'; ctx.fillRect(0, 0, s, s);
    ctx.strokeStyle = 'rgba(255,255,255,0.7)'; ctx.lineWidth = 2;
    // concentric lanes, constant 1.12 axis ratio matching the pitch
    for (let i = 0; i < 5; i++) {
      ctx.beginPath();
      ctx.arc(s / 2, s / 2, s * (0.405 + i * 0.02), 0, Math.PI * 2);
      ctx.stroke();
    }
  });
  const track = new THREE.Mesh(new THREE.RingGeometry(9.15, 11.65, 64),
    new THREE.MeshStandardMaterial({ map: trackTex, roughness: 0.9 }));
  track.rotation.x = -Math.PI / 2;
  track.scale.set(1, 1.12, 1);
  track.position.y = 2.27;
  track.receiveShadow = true;
  g.add(track);

  /* ---------- floodlights along upper bowl ---------- */
  const floodMat = new THREE.MeshStandardMaterial({
    color: 0xdfe8ee, emissive: 0xcfe8ff, emissiveIntensity: 0.0, roughness: 0.4, metalness: 0.5,
  });
  const floodT = [];
  for (let i = 0; i < 16; i++) {
    const a = (i / 16) * Math.PI * 2;
    floodT.push({ x: Math.cos(a) * 16.4, y: 7.7, z: Math.sin(a) * 18.4, ry: -a, sx: 0.5, sy: 0.9, sz: 0.3 });
  }
  g.add(instanced(new THREE.BoxGeometry(1, 1, 1), floodMat, floodT));

  /* ---------- verified lattice shell ---------- */
  const shell = lattice(19.5, 22, 10.5, 60);
  shell.position.y = 2.2;
  shell.traverse(o => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
  g.add(shell);

  /* ---------- warm interior glow light (mode-driven) ---------- */
  const glow = new THREE.PointLight(0xff8a3d, 0, 40, 2);
  glow.position.set(0, 6, 0);
  g.add(glow);
  g.setGlow = (v) => {
    glow.intensity = v * 30;
    floodMat.emissiveIntensity = v * 2.4;
    portalMat.emissiveIntensity = v * 0.32;
    pitch.material.emissiveIntensity = v * 0.35;
    // deep lit vermilion bowl beneath the silver ribbons, even at night
    bowlMat.emissiveIntensity = v * 0.9;
    bronzeMat.emissiveIntensity = v * 0.7;
    glazeMat.emissiveIntensity = v * 0.28;
    band.material.emissiveIntensity = v * 0.22;
  };
  return g;
}
