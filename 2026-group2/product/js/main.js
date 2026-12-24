// main.js — renderer, scene assembly, RAF loop, public API, query params.
import * as THREE from 'three';
import { createAtmosphere } from './atmosphere.js';
import { buildUrbanBase } from './urban_base.js';
import { createTour } from './tour.js';
import { buildForbiddenCity } from './landmarks/forbidden_city.js';
import { buildCBD } from './landmarks/cbd.js';
import { buildOlympic } from './landmarks/olympic.js';
import { createDistricts } from './districts.js';
import { createUI } from './ui.js';
import { createExplorer } from './explorer.js';
import { warmupShaders } from './shader_warmup.js';

const canvas = document.getElementById('stage');
const progressFill = document.getElementById('progress-fill');

// mutable scroll-sync + mode-lock state (declared before onResize runs)
let lastRequestedP = null; // internally synchronized request (URL/setter)
let modeLock = null;       // explicit lighting choice

const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.5, 3000);

const atmosphere = createAtmosphere(scene, renderer);
const urban = buildUrbanBase(scene, atmosphere, renderer);
const tour = createTour({
  camera, renderer, scene,
  onProgress: p => { progressFill.style.width = (p * 100).toFixed(2) + '%'; },
});
const explorer = createExplorer({
  camera,
  canvas,
  scene,
  tour,
  onEnter() {
    if (window.__ui) { window.__ui.stopTour(); window.__ui.setOrbit(false); }
    tour.setOrbitEnabled(false);
  },
  onExit(progress) {
    const max = document.documentElement.scrollHeight - window.innerHeight;
    lastRequestedP = progress;
    window.scrollTo(0, progress * max);
    tour.setProgress(progress, true);
  },
});

/* ---------- query params ---------- */
const q = new URLSearchParams(location.search);
const modeParam = q.get('mode');
if (['day', 'dusk', 'night'].includes(modeParam)) {
  modeLock = modeParam;
  atmosphere.setMode(modeParam, true);
  urban.onModeChange();
}
const viewParam = q.get('view');
const pParam = q.get('p');
let initialP = 0;
if (viewParam && tour.setView(viewParam)) {
  // snapped to chapter
} else if (pParam !== null && !Number.isNaN(Number(pParam))) {
  tour.setProgress(Number(pParam), true);
} else {
  tour.setProgress(0, true);
}
initialP = tour.state.target;
// a direct URL beyond .86 opens at night immediately unless an explicit
// mode param overrides it.
if (!modeLock && initialP > 0.86) {
  atmosphere.setMode('night', true);
  urban.onModeChange();
}
atmosphere.bakeShadows();

/* ---------- landmarks registry (later stages) ---------- */
const landmarks = {};
const updateCallbacks = [];
function registerLandmark(id, group, update) {
  landmarks[id] = group;
  if (!scene.children.includes(group)) scene.add(group);
  if (typeof update === 'function') updateCallbacks.push(update);
  atmosphere.bakeShadows();
}

/* ---------- resize ---------- */
function onResize() {
  const w = window.innerWidth, h = window.innerHeight;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(w, h);
  // keep the scroll fraction steady when the viewport height changes
  const max = document.documentElement.scrollHeight - window.innerHeight;
  if (max > 0) {
    lastRequestedP = tour.state.target;
    window.scrollTo(0, tour.state.target * max);
  }
}
window.addEventListener('resize', onResize);
onResize();

/* ---------- scroll ---------- */
function readScroll() {
  const max = document.documentElement.scrollHeight - window.innerHeight;
  const p = max > 0 ? window.scrollY / max : 0;
  // the browser rounds scroll to a pixel; keep the requested float while the
  // event is the echo of our own scrollTo (within one pixel). Do NOT clear the
  // request on a match — a second echo must still resolve to the same float.
  if (lastRequestedP !== null && max > 0) {
    const want = lastRequestedP * max;
    if (Math.abs(window.scrollY - want) <= 1) {
      tour.setProgress(lastRequestedP, false);
      return;
    }
  }
  // genuine user scroll (differs by more than a pixel)
  lastRequestedP = null;
  tour.setProgress(p, false);
}
function requestProgress(p) {
  p = Math.max(0, Math.min(1, Number(p) || 0));
  lastRequestedP = p;
  const max = document.documentElement.scrollHeight - window.innerHeight;
  if (max > 0) window.scrollTo(0, p * max);
  tour.setProgress(p, false);
}
window.addEventListener('scroll', readScroll, { passive: true });
// sync the actual scroll position with the snapped progress BEFORE the first
// scroll read, otherwise readScroll() overwrites the URL-requested frame with 0.
{
  const max = document.documentElement.scrollHeight - window.innerHeight;
  if (max > 0) window.scrollTo(0, tour.state.target * max);
}
readScroll();

/* ---------- mode transition: dusk -> night near the end ---------- */
let lastMode = atmosphere.mode;
let lastChapter = null;
function checkAutoMode() {
  if (modeLock) return; // explicit lock
  const p = tour.state.progress;
  const want = p > 0.86 ? 'night' : 'dusk';
  if (want !== lastMode) {
    lastMode = want;
    atmosphere.setMode(want, false);
  }
}

/* ---------- RAF loop ---------- */
const clock = new THREE.Clock();
let fps = 60, fpsAcc = 0, fpsN = 0, fpsTimer = 0;
function loop() {
  requestAnimationFrame(loop);
  const rawDt = clock.getDelta();
  // measure fps on real wall-clock frame time, before the simulation cap
  fpsAcc += rawDt; fpsN++; fpsTimer += rawDt;
  if (fpsTimer > 0.5) { fps = fpsN / fpsAcc; fpsAcc = 0; fpsN = 0; fpsTimer = 0; }
  const dt = Math.min(rawDt, 0.1);
  // tour damping uses real elapsed time (capped only for long tab resumes)
  const tourDt = Math.min(rawDt, 1.0);

  if (explorer.active) {
    explorer.update(tourDt);
    // let a pending chapter dissolve fade out while flying (no tour advance)
    tour.tickDissolve(tourDt);
  } else {
    tour.update(tourDt);
  }
  districts.apply(tour.state.progress);
  atmosphere.update(rawDt);
  urban.update(dt);
  for (const fn of updateCallbacks) fn(dt);
  checkAutoMode();
  if (tour.state.chapter !== lastChapter) {
    lastChapter = tour.state.chapter;
    progressFill.style.width = (tour.state.progress * 100).toFixed(2) + '%';
  }
  renderer.render(scene, camera);
  if (window.__ui) window.__ui.update(dt);
}

/* ---------- landmark districts (registered before the first loop call) ---------- */
buildForbiddenCity(scene, registerLandmark, atmosphere);
buildCBD(scene, registerLandmark, atmosphere);
buildOlympic(scene, registerLandmark, atmosphere);
const districts = createDistricts(scene, landmarks, atmosphere);

loop();

/* ---------- background shader warmup (after the visible first frame) ---------- */
// The first frame is already rendered by the loop above; now compile the
// two other locations in likely order of travel without blocking.
requestAnimationFrame(() => {
  warmupShaders({ renderer, scene, camera });
});

/* ---------- public API ---------- */
const app = {
  camera, renderer, scene, landmarks,
  getState() {
    const s = tour.getState();
    return { ...s, mode: atmosphere.mode, modeLocked: modeLock !== null, fps: Math.round(fps), exploreEnabled: explorer.active };
  },
  setProgress(p) { requestProgress(p); },
  setView(id) {
    const ok = tour.setView(id);
    if (ok) {
      requestProgress(tour.state.target);
      // synchronize the real camera, districts, nav, captions and fill within
      // the click, before the next (possibly slow) GPU frame:
      tour.update(0);
      districts.apply(tour.state.progress);
      if (window.__ui) window.__ui.update(0);
    }
    return ok;
  },
  setMode(m) {
    if (!['day', 'dusk', 'night'].includes(m)) return false;
    modeLock = m; // explicit lock: cancels the automatic dusk/night blend
    lastMode = m;
    atmosphere.setMode(m, true);
    urban.onModeChange();
    return true;
  },
  // 随行: unlock the explicit mode and immediately follow the current location
  setModeAuto() {
    modeLock = null;
    const want = tour.state.progress > 0.86 ? 'night' : 'dusk';
    lastMode = want;
    atmosphere.setMode(want, false);
    urban.onModeChange();
    return true;
  },
  setOrbitEnabled(on) { tour.setOrbitEnabled(on); },
  registerLandmark,
};
window.__THREE = THREE;
window.__scene = scene;
window.__camera = camera;
window.__renderer = renderer;
window.__landmarks = landmarks;
window.__app = app;
window.__explorer = explorer;
window.__sceneReady = true;

/* ---------- UI chrome (nav, captions, pins, tour, emblem) ---------- */
window.__ui = createUI({ app, tour, atmosphere, onFirstFrame: true });
