// shader_warmup.js — background compileAsync warmup for the two locations
// not shown on the first frame, so the first tour cut is smooth.
//
// r170's compile pass gathers lights with traverseVisible and prepares
// materials with traverse, so shaders depend on the point-light count of
// each location. For EACH location we build a temporary DETACHED scene
// whose children array is assigned directly (no add/remove, no re-parenting)
// to the three top-level global lights plus that location's two existing
// roots, by reference. Three traverses the roots itself. No second context,
// no draw to the screen, no live visibility changes.
import * as THREE from 'three';

export function warmupShaders({ renderer, scene, camera }) {
  if (!renderer.compileAsync) return; // no extension: normal rendering path
  const ext = renderer.extensions.get('KHR_parallel_shader_compile');
  if (!ext) return;

  const globalLights = scene.children.filter(o => o.isLight);
  const pairs = [
    { setting: 'urban_base', landmark: 'cbd' },
    { setting: 'park_setting', landmark: 'olympic' },
    { setting: 'palace_setting', landmark: 'forbidden_city' },
  ];

  for (const { setting, landmark } of pairs) {
    const sRoot = scene.getObjectByName(setting);
    const lRoot = scene.getObjectByName(landmark);
    if (!sRoot || !lRoot) continue;
    // the visible landmark has already been rendered: skip it
    if (lRoot.visible) continue;
    const tmp = new THREE.Scene();
    tmp.fog = scene.fog;
    tmp.environment = scene.environment;
    // assign children directly: references only, original parents untouched
    tmp.children = [...globalLights, sRoot, lRoot];
    const sv = sRoot.visible, lv = lRoot.visible;
    sRoot.visible = true;
    lRoot.visible = true;
    try {
      renderer.compileAsync(tmp, camera).catch(() => {});
    } finally {
      // restore flags synchronously before any promise is awaited
      sRoot.visible = sv;
      lRoot.visible = lv;
    }
  }
}
