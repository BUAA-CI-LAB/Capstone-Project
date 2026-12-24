// explorer.js — first-person flight inside the active district.
// Independent controller: takes over the real camera, freezes scroll,
// restores the captured pose on exit. No second render loop.
import * as THREE from 'three';
import { getClearanceObstacles, getFloor, stepWithClearance } from './clearance.js';

const BOUNDS = {
  forbidden_city: { x: [-58, 58], y: [4, 58], z: [12, 166] },
  cbd:            { x: [5, 145],  y: [4, 119], z: [-64, 86] },
  olympic:        { x: [-142, -28], y: [3, 74], z: [-97, 33] },
};
const SPEED = 10;        // world units / s
const BOOST = 2.5;       // Shift multiplier
const LOOK = 1.6;        // rad / s for arrow keys
const PITCH_LIMIT = THREE.MathUtils.degToRad(82);

// District from the displayed progress (same cutovers as the tour).
export function districtForProgress(p) {
  if (p >= 0.40 && p < 0.69) return 'cbd';
  if (p >= 0.69 && p < 0.925) return 'olympic';
  if (p >= 0.925) return 'cbd'; // night skyline is the CBD district
  return 'forbidden_city';
}

// Simple clearance hook: (oldPos, desiredPos, district) -> clamped Vector3.
export function confineCamera(oldPos, desired, district) {
  const b = BOUNDS[district] || BOUNDS.forbidden_city;
  return new THREE.Vector3(
    THREE.MathUtils.clamp(desired.x, b.x[0], b.x[1]),
    THREE.MathUtils.clamp(desired.y, b.y[0], b.y[1]),
    THREE.MathUtils.clamp(desired.z, b.z[0], b.z[1]),
  );
}

export function createExplorer({ camera, canvas, scene, tour, onEnter, onExit }) {
  let active = false;
  let district = 'forbidden_city';
  let yaw = 0, pitch = 0;
  const held = new Set();
  const entry = { pos: new THREE.Vector3(), quat: new THREE.Quaternion(), fov: 50, progress: 0 };
  let lookPointer = null, lookLast = { x: 0, y: 0 };

  function deriveAngles() {
    const d = new THREE.Vector3();
    camera.getWorldDirection(d);
    yaw = Math.atan2(-d.x, -d.z);
    pitch = Math.asin(THREE.MathUtils.clamp(d.y, -1, 1));
  }

  function applyAngles() {
    camera.quaternion.setFromEuler(new THREE.Euler(pitch, yaw, 0, 'YXZ'));
  }

  function enter() {
    if (active) return;
    active = true;
    district = districtForProgress(tour.state.progress);
    entry.pos.copy(camera.position);
    entry.quat.copy(camera.quaternion);
    entry.fov = camera.fov;
    entry.progress = tour.state.progress; // displayed progress, not a pending target
    deriveAngles();
    document.body.classList.add('exploring');
    if (onEnter) onEnter();
  }

  function exit() {
    if (!active) return;
    active = false;
    clearAll();
    document.body.classList.remove('exploring');
    camera.position.copy(entry.pos);
    camera.quaternion.copy(entry.quat);
    camera.fov = entry.fov;
    camera.updateProjectionMatrix();
    if (onExit) onExit(entry.progress);
  }

  function reset() {
    if (!active) return;
    camera.position.copy(entry.pos);
    camera.quaternion.copy(entry.quat);
    deriveAngles();
  }

  function update(dt) {
    if (!active) return;
    const dtc = Math.min(dt, 0.10);
    const boost = held.has('ShiftLeft') || held.has('ShiftRight') ? BOOST : 1;
    const v = SPEED * boost * dtc;

    const fwd = new THREE.Vector3(-Math.sin(yaw), 0, -Math.cos(yaw));
    const right = new THREE.Vector3(-fwd.z, 0, fwd.x);
    const move = new THREE.Vector3();
    if (held.has('KeyW')) move.add(fwd);
    if (held.has('KeyS')) move.sub(fwd);
    if (held.has('KeyD')) move.add(right);
    if (held.has('KeyA')) move.sub(right);
    if (held.has('KeyE')) move.y += 1;
    if (held.has('KeyQ')) move.y -= 1;
    if (move.lengthSq() > 0) move.normalize().multiplyScalar(v);

    const lk = LOOK * dtc;
    if (held.has('ArrowRight')) yaw -= lk;
    if (held.has('ArrowLeft')) yaw += lk;
    if (held.has('ArrowUp')) pitch = THREE.MathUtils.clamp(pitch + lk, -PITCH_LIMIT, PITCH_LIMIT);
    if (held.has('ArrowDown')) pitch = THREE.MathUtils.clamp(pitch - lk, -PITCH_LIMIT, PITCH_LIMIT);

    if (move.lengthSq() > 0) {
      // analytic wall clearance: substepped, per-component, current district only
      const obstacles = getClearanceObstacles(district, scene);
      const [cx, cy, cz] = stepWithClearance(
        camera.position.x, camera.position.y, camera.position.z,
        move.x, move.y, move.z, obstacles
      );
      // clamp the already-resolved position to district bounds and floor
      const clamped = confineCamera(camera.position, new THREE.Vector3(cx, cy, cz), district);
      const floor = getFloor(district);
      camera.position.set(clamped.x, Math.max(clamped.y, floor), clamped.z);
    }
    applyAngles();
  }

  /* ---------- input ---------- */
  const FLIGHT_KEYS = new Set([
    'KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ', 'KeyE',
    'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight',
    'ShiftLeft', 'ShiftRight',
  ]);
  function isTyping(e) {
    const t = e.target;
    if (!t) return false;
    const tag = t.tagName;
    return tag === 'INPUT' || tag === 'TEXTAREA' || t.isContentEditable;
  }
  function onKey(e, down) {
    if (e.isComposing || isTyping(e)) return;
    if (down) {
      if (e.ctrlKey || e.altKey || e.metaKey) return;
      if (!active) {
        if (e.repeat) return;
        if (['KeyW', 'KeyA', 'KeyS', 'KeyD'].includes(e.code)) {
          enter();
          // honor a Shift that was already held when entering
          if (e.shiftKey) held.add(e.shiftKey && e.location === 2 ? 'ShiftRight' : 'ShiftLeft');
          held.add(e.code);
          e.preventDefault();
        }
        return;
      }
      if (e.code === 'Escape') { exit(); e.preventDefault(); return; }
      if (e.code === 'KeyR') { reset(); e.preventDefault(); return; }
      if (FLIGHT_KEYS.has(e.code)) { held.add(e.code); e.preventDefault(); }
    } else {
      // keyup always clears, even if a modifier shortcut was pressed after
      if (active && FLIGHT_KEYS.has(e.code)) held.delete(e.code);
      // releasing EITHER Shift clears both: keydown of W does not encode
      // which Shift was held, so a pre-held Right Shift must not stick
      if (e.code === 'ShiftLeft' || e.code === 'ShiftRight') {
        held.delete('ShiftLeft');
        held.delete('ShiftRight');
      }
    }
  }
  const kd = e => onKey(e, true);
  const ku = e => onKey(e, false);
  window.addEventListener('keydown', kd);
  window.addEventListener('keyup', ku);

  function releaseLook() {
    if (lookPointer !== null) {
      try { canvas.releasePointerCapture(lookPointer); } catch (_) {}
      lookPointer = null;
    }
  }
  function clearAll() {
    held.clear();
    held.delete('ShiftLeft');
    held.delete('ShiftRight');
    releaseLook();
  }
  window.addEventListener('blur', clearAll);
  document.addEventListener('visibilitychange', () => { if (document.hidden) clearAll(); });

  // right-mouse look on the canvas
  function onCtx(e) { if (active) e.preventDefault(); }
  canvas.addEventListener('contextmenu', onCtx);
  function onDown(e) {
    if (!active || e.button !== 2) return;
    lookPointer = e.pointerId;
    lookLast = { x: e.clientX, y: e.clientY };
    try { canvas.setPointerCapture(e.pointerId); } catch (_) {}
    e.preventDefault();
  }
  function onMove(e) {
    if (!active || lookPointer !== e.pointerId) return;
    const dx = e.clientX - lookLast.x;
    const dy = e.clientY - lookLast.y;
    lookLast = { x: e.clientX, y: e.clientY };
    const s = 0.0032;
    yaw -= dx * s;
    pitch = THREE.MathUtils.clamp(pitch - dy * s, -PITCH_LIMIT, PITCH_LIMIT);
  }
  function onUp(e) {
    if (lookPointer !== e.pointerId) return;
    releaseLook();
  }
  canvas.addEventListener('pointerdown', onDown);
  window.addEventListener('pointermove', onMove);
  window.addEventListener('pointerup', onUp);
  window.addEventListener('pointercancel', onUp);

  // freeze document scroll while active
  function onWheel(e) { if (active) e.preventDefault(); }
  window.addEventListener('wheel', onWheel, { passive: false });
  function onKeyScroll(e) {
    if (!active) return;
    if (['PageUp', 'PageDown', 'Home', 'End', ' '].includes(e.key)) e.preventDefault();
  }
  window.addEventListener('keydown', onKeyScroll, { passive: false });

  return {
    get active() { return active; },
    enter, exit, reset, update,
    isHeld: code => held.has(code),
    // pointer-driven keycaps: real press/release into the same held set
    press(code) { if (active && FLIGHT_KEYS.has(code)) held.add(code); },
    release(code) { held.delete(code); },
    dispose() {
      window.removeEventListener('keydown', kd);
      window.removeEventListener('keyup', ku);
      window.removeEventListener('blur', clearAll);
      canvas.removeEventListener('contextmenu', onCtx);
      canvas.removeEventListener('pointerdown', onDown);
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      window.removeEventListener('pointercancel', onUp);
      window.removeEventListener('wheel', onWheel);
      window.removeEventListener('keydown', onKeyScroll);
    },
  };
}
