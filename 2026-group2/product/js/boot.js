// boot.js — let the browser paint the static veil before loading the heavy scene.
function frame() {
  return new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
}
frame().then(() => import('./main.js'));
