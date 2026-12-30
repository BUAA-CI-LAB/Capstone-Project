// tour.js — four independent cinematic reels (desktop), cross-dissolve cuts.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';

// Embedded director keys: [progress, eye, target, vFov]. Cuts at .40/.69/.925.
const REELS = [
  { district: 'forbidden_city', keys: [
    [0, [35, 20.5, 122], [-10, 10.6, 63], 41.5],
    [0.056, [25, 26, 142], [-7, 8, 67], 48],
    [0.115, [0, 29, 160], [0, 3.2, 87], 44.5],
    [0.177, [-5, 27, 128], [0, 7, 70], 51],
    [0.217, [6, 22, 115], [0, 8, 65], 55],
    [0.25, [13, 17.8, 106], [0, 7.2, 65], 60],
    [0.305, [0, 12.8, 89], [0, 11.6, 60], 55],
    [0.35, [-11, 13.6, 88], [0, 13.5, 65], 47],
    [0.4, [-23, 16, 84], [-2, 14.7, 63], 40],
  ]},
  { district: 'cbd', keys: [
    [0.4, [52, 10.5, 19], [54, 30, -30], 54],
    [0.437, [77, 13, 25], [54, 26.8, -30], 53],
    [0.48, [100, 18.4, 30], [55, 23, -31], 49],
    [0.513, [113, 12.4, 48], [64, 34, -23], 60],
    [0.55, [123.6, 12.7, 63], [74, 44, -22], 67],
    [0.585, [105, 42, 80], [85, 56, -23], 53],
    [0.615, [76, 69, 58], [87, 80, -24], 34],
    [0.655, [62, 84, 41], [86, 86, -23], 28],
    [0.69, [55, 93, 28], [86, 89, -24], 24],
  ]},
  { district: 'olympic', keys: [
    [0.69, [-40, 48, -27], [-64, 5, -48], 50],
    [0.73, [-43, 35, -13], [-65, 5, -48], 47],
    [0.775, [-77, 17, -2], [-64, 6, -48], 39],
    [0.82, [-82, 22, 25], [-85, 15, -51], 56],
    [0.855, [-97, 17.5, 12], [-98, 14, -51], 51],
    [0.89, [-118, 13, -10], [-104, 5, -51], 36],
    [0.925, [-131, 9, -17], [-104, 4, -51], 34.5],
  ]},
  { district: 'cbd', keys: [
    [0.925, [47, 11, 38], [56, 28, -25], 54],
    [0.955, [30, 19, 53], [67, 41, -21], 66],
    [1, [14, 22, 62], [65, 45, -23], 60],
  ]},
];
const CUTS = [0, 0.4, 0.69, 0.925];
const CHAPTERS = [
  { id: 'overview', p: 0 },
  { id: 'forbidden_city', p: 0.25 },
  { id: 'cbd', p: 0.55 },
  { id: 'olympic', p: 0.82 },
  { id: 'night', p: 1 },
];
const CHAPTER_BOUNDS = [0.095, 0.4, 0.69, 0.925];

// One centripetal Catmull-Rom per reel for eyes and targets; FOV sampled
// linearly within the same segment at the same progress (no extra filtering).
const CURVES = REELS.map(r => ({
  pos: new THREE.CatmullRomCurve3(r.keys.map(k => new THREE.Vector3(...k[1])), false, 'centripetal'),
  tgt: new THREE.CatmullRomCurve3(r.keys.map(k => new THREE.Vector3(...k[2])), false, 'centripetal'),
  keys: r.keys,
}));
function reelIndex(p) {
  for (let i = CUTS.length - 1; i >= 0; i--) if (p >= CUTS[i] - 1e-9) return i;
  return 0;
}
function sampleReel(p, outPos, outTgt, outFov) {
  const i = reelIndex(p);
  const c = CURVES[i], K = c.keys;
  let a = 0;
  for (let j = 0; j < K.length - 1; j++) if (p >= K[j][0] && p <= K[j + 1][0]) { a = j; break; }
  if (p > K[K.length - 1][0]) a = K.length - 2;
  const t = (p - K[a][0]) / (K[a + 1][0] - K[a][0]);
  const u = a / (K.length - 1) + t / (K.length - 1);
  c.pos.getPoint(u, outPos);
  c.tgt.getPoint(u, outTgt);
  outFov.value = K[a][3] + (K[a + 1][3] - K[a][3]) * t;
}

export function createTour({ camera, renderer, scene, onProgress }) {
  const canvas = renderer.domElement;
  const state = {
    progress: 0, target: 0, fov: 50,
    view: 'overview', chapter: 'overview',
    orbitEnabled: false,
    lookAt: new THREE.Vector3(...REELS[0].keys[0][2]),
    parallax: new THREE.Vector2(), parallaxT: new THREE.Vector2(),
  };
  const _pos = new THREE.Vector3(), _tgt = new THREE.Vector3(), _fov = { value: 50 };

  /* ---- cross-dissolve overlay (2D canvas, behind future UI) ---- */
  const overlay = document.createElement('canvas');
  overlay.style.cssText = 'position:fixed;inset:0;width:100vw;height:100vh;pointer-events:none;z-index:1;opacity:0;';
  document.body.appendChild(overlay);
  const octx = overlay.getContext('2d');
  let dissolve = 0, dissolveActive = false;
  // Capture ONCE: render the outgoing district with its previous camera,
  // copy that frame, then let main.js toggle visibility. Fade via CSS opacity.
  function startDissolve(prevPos, prevTgt) {
    overlay.width = canvas.width;
    overlay.height = canvas.height;
    const savedPos = camera.position.clone();
    const savedFov = camera.fov;
    camera.position.copy(prevPos);
    camera.fov = savedFov;
    camera.lookAt(prevTgt);
    camera.updateProjectionMatrix();
    renderer.render(scene, camera);
    octx.drawImage(canvas, 0, 0);
    camera.position.copy(savedPos);
    camera.updateProjectionMatrix();
    dissolve = 1; dissolveActive = true;
    overlay.style.opacity = '1';
  }
  function tickDissolve(dt) {
    if (!dissolveActive) return;
    dissolve -= dt / 0.44;
    if (dissolve <= 0) {
      dissolveActive = false;
      overlay.style.opacity = '0';
      return;
    }
    overlay.style.opacity = dissolve.toFixed(3);
  }

  const controls = new OrbitControls(camera, canvas);
  controls.enabled = false;
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.minDistance = 5;
  controls.maxDistance = 600;
  controls.minPolarAngle = 0.02;
  controls.maxPolarAngle = Math.PI * 0.495;
  const restoreTouch = () => { canvas.style.touchAction = state.orbitEnabled ? 'none' : 'pan-y'; };
  restoreTouch();

  function setOrbitEnabled(on) {
    state.orbitEnabled = !!on;
    controls.enabled = state.orbitEnabled;
    if (state.orbitEnabled) {
      // initialize from the actual shot: no jump, even when looking sharply up
      controls.target.copy(state.lookAt);
      const off = camera.position.clone().sub(controls.target);
      const r = off.length();
      const polar = Math.acos(THREE.MathUtils.clamp(off.y / r, -1, 1));
      controls.minPolarAngle = 0.02;
      controls.maxPolarAngle = polar > Math.PI / 2 ? Math.PI - 0.02 : Math.PI * 0.495;
      controls.update();
    } else {
      controls.maxPolarAngle = Math.PI * 0.495;
    }
    restoreTouch();
  }

  // chapter AND view always reflect the DISPLAYED progress
  function updateChapter(p) {
    let cur = CHAPTERS[0];
    for (let i = 0; i < CHAPTER_BOUNDS.length; i++) if (p >= CHAPTER_BOUNDS[i] - 1e-9) cur = CHAPTERS[i + 1];
    state.chapter = cur.id;
    state.view = cur.id;
  }
  function setProgress(p, snap = false) {
    p = Math.max(0, Math.min(1, Number(p) || 0));
    state.target = p;
    if (snap) {
      state.progress = p;
      // numbers and chapter update immediately; the camera pose is applied by
      // the next tour.update() so a cross-district snap never captures the
      // outgoing district with the new camera.
    }
    updateChapter(p);
  }
  function setView(id) {
    const c = CHAPTERS.find(c => c.id === id);
    if (!c) return false;
    setProgress(c.p, true);
    return true;
  }

  // subtle pointer parallax, much smaller on close-ups
  let px = 0, py = 0;
  function onPointer(e) {
    if (state.orbitEnabled) return;
    px = (e.clientX / window.innerWidth - 0.5) * 2;
    py = (e.clientY / window.innerHeight - 0.5) * 2;
  }
  window.addEventListener('pointermove', onPointer, { passive: true });

  let lastReel = reelIndex(0);
  let firstUpdate = true;
  function update(dt) {
    // elapsed-time damping: immediate on small scrolls, settles ~1.5 s on jumps
    const k = 1 - Math.exp(-dt * 4.5);
    state.progress += (state.target - state.progress) * k;
    if (Math.abs(state.target - state.progress) < 0.0004) state.progress = state.target;
    const kp = 1 - Math.exp(-dt * 2.5);
    state.parallaxT.set(px, py);
    state.parallax.lerp(state.parallaxT, kp);
    updateChapter(state.progress);

    const reel = reelIndex(state.progress);
    if (reel !== lastReel && !firstUpdate) {
      // cut: capture the outgoing frame BEFORE visibility toggles
      startDissolve(camera.position, state.lookAt);
    }
    lastReel = reel;
    firstUpdate = false;
    tickDissolve(dt);

    sampleReel(state.progress, _pos, _tgt, _fov);
    state.fov = _fov.value; // direct, no extra filtering

    if (state.orbitEnabled) {
      controls.update();
      // never go underground or inside the subject
      camera.position.y = Math.max(camera.position.y, 1.5);
      const d = camera.position.distanceTo(controls.target);
      if (d < 4) {
        const dir = camera.position.clone().sub(controls.target).normalize();
        camera.position.copy(controls.target).addScaledVector(dir, 4);
      }
    } else {
      const dir = _pos.clone().sub(_tgt);
      const dist = dir.length();
      dir.normalize();
      const base = _tgt.clone().add(dir.multiplyScalar(dist));
      base.y = Math.max(base.y, 2.5); // keep above the roofs it crosses
      const right = new THREE.Vector3().crossVectors(dir, camera.up).normalize();
      const up = new THREE.Vector3().crossVectors(right, dir).normalize();
      const close = dist < 30 ? 0.35 : 1;
      base.addScaledVector(right, state.parallax.x * Math.min(3.5, dist * 0.02) * close);
      base.addScaledVector(up, -state.parallax.y * Math.min(2.5, dist * 0.015) * close);
      camera.position.copy(base);
      state.lookAt.copy(_tgt);
      camera.lookAt(_tgt);
    }
    // director FOV is vertical at 16:9; only widen for aspects below 1.70
    const aspect = camera.aspect;
    let vFov = state.fov;
    if (aspect < 1.7) {
      const halfTan = Math.tan(THREE.MathUtils.degToRad(state.fov) / 2) * (1.7 / aspect);
      vFov = 2 * Math.atan(halfTan) * (180 / Math.PI);
    }
    if (Math.abs(camera.fov - vFov) > 0.01) {
      camera.fov = vFov;
      camera.updateProjectionMatrix();
    }
    scene.userData.cameraPos = camera.position;
    if (onProgress) onProgress(state.progress);
  }

  function getState() {
    return {
      progress: state.progress,
      view: state.view,
      chapter: state.chapter,
      orbitEnabled: state.orbitEnabled,
      target: [state.lookAt.x, state.lookAt.y, state.lookAt.z],
    };
  }

  return {
    state, controls,
    update, setProgress, setView, setOrbitEnabled, getState,
    // fade a pending chapter dissolve without advancing the tour or camera
    tickDissolve,
    dispose() { window.removeEventListener('pointermove', onPointer); controls.dispose(); overlay.remove(); },
  };
}
