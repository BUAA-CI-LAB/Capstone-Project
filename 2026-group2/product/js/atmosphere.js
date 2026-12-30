// atmosphere.js — sky dome, sun, clouds, mountain ridges, PMREM, light presets.
import * as THREE from 'three';

const PRESETS = {
  dusk: {
    top: 0x365783, mid: 0x958fae, low: 0xeab1a0, horizon: 0xffe1be,
    sun: 0xffe9c4, sunPos: [-174, 34, -255], sunI: 2.4,
    hemiSky: 0xc3d5f4, hemiGround: 0x967f70, hemiI: 1.25,
    fog: 0xd8c4c0, fogD: 0.0037,
    cloud: 0xf0d8c8, cloudI: 0.45,
    envTop: 0x365783, envHorizon: 0xe8c8b0, envGround: 0x4a4440,
    night: 0,
  },
  day: {
    top: 0x4a7fc0, mid: 0x8fb4dd, low: 0xd8e6f2, horizon: 0xf6f2e4,
    sun: 0xfff2d8, sunPos: [-180, 220, -120], sunI: 3.2,
    hemiSky: 0xbcd4ee, hemiGround: 0x8a8578, hemiI: 0.85,
    fog: 0xdfe8f0, fogD: 0.0032,
    cloud: 0xffffff, cloudI: 0.85,
    envTop: 0x5a8ac8, envHorizon: 0xf2efe2, envGround: 0x7a766a,
    night: 0,
  },
  night: {
    top: 0x0a1226, mid: 0x14203c, low: 0x2a3350, horizon: 0x3a4260,
    sun: 0xbfd0ff, sunPos: [160, 120, -200], sunI: 0.5,
    hemiSky: 0x3a4c78, hemiGround: 0x24201c, hemiI: 0.7,
    fog: 0x1a2136, fogD: 0.00345,
    cloud: 0x3a4666, cloudI: 0.25,
    envTop: 0x101a30, envHorizon: 0x3c4258, envGround: 0x100e0c,
    night: 1, edgeI: 0.5,
  },
};

export function createAtmosphere(scene, renderer) {
  const state = { mode: 'dusk', blend: 0, targetBlend: 0, preset: PRESETS.dusk };
  const R = 1500;

  /* ---- sky dome (shader gradient + wispy clouds + stars) ---- */
  const skyMat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    uniforms: {
      uTop: { value: new THREE.Color(PRESETS.dusk.top) },
      uMid: { value: new THREE.Color(PRESETS.dusk.mid) },
      uLow: { value: new THREE.Color(PRESETS.dusk.low) },
      uHorizon: { value: new THREE.Color(PRESETS.dusk.horizon) },
      uSunDir: { value: new THREE.Vector3(PRESETS.dusk.sunPos[0], PRESETS.dusk.sunPos[1], PRESETS.dusk.sunPos[2]).normalize() },
      uSunColor: { value: new THREE.Color(PRESETS.dusk.sun) },
      uCloud: { value: new THREE.Color(PRESETS.dusk.cloud) },
      uCloudI: { value: PRESETS.dusk.cloudI },
      uNight: { value: 0 },
      uTime: { value: 0 },
    },
    vertexShader: `
      varying vec3 vDir;
      void main() {
        vDir = normalize(position);
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        gl_Position = projectionMatrix * mv;
      }`,
    fragmentShader: `
      varying vec3 vDir;
      uniform vec3 uTop, uMid, uLow, uHorizon, uSunDir, uSunColor, uCloud;
      uniform float uCloudI, uNight, uTime;
      float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1,311.7))) * 43758.5453); }
      float noise(vec2 p){
        vec2 i = floor(p), f = fract(p);
        f = f*f*(3.0-2.0*f);
        return mix(mix(hash(i), hash(i+vec2(1,0)), f.x),
                   mix(hash(i+vec2(0,1)), hash(i+vec2(1,1)), f.x), f.y);
      }
      float fbm(vec2 p){
        float v = 0.0, a = 0.5;
        for(int i=0;i<5;i++){ v += a*noise(p); p *= 2.03; a *= 0.5; }
        return v;
      }
      void main() {
        vec3 d = normalize(vDir);
        float h = clamp(d.y, -0.05, 1.0);
        vec3 col;
        // filmic blue-hour gradient: apricot haze -> rose -> periwinkle -> cool blue
        col = mix(uHorizon, uLow, smoothstep(0.0, 0.045, h));
        col = mix(col, uMid, smoothstep(0.045, 0.13, h));
        col = mix(col, uTop, smoothstep(0.13, 0.25, h));
        // small luminous sun disc (~1 degree) with tight core and soft halo
        float sd = max(dot(d, normalize(uSunDir)), 0.0);
        float sunVis = 1.0 - uNight; // no sun at night
        float core = smoothstep(0.99978, 0.99988, sd); // crisp ~28px disc at 1280w
        col += uSunColor * sunVis * (core * 3.0 + pow(sd, 900.0) * 0.23 + pow(sd, 60.0) * 0.12);
        // long thin high clouds near the sun band
        if (d.y > 0.015) {
          vec2 uv = d.xz / (d.y + 0.12) * 1.6;
          float c = fbm(uv * vec2(0.9, 0.35) + vec2(uTime * 0.004, 0.0));
          c = smoothstep(0.55, 0.85, c) * smoothstep(0.015, 0.08, d.y) * (1.0 - smoothstep(0.35, 0.6, d.y));
          col = mix(col, uCloud, c * uCloudI);
        }
        // stars at night
        if (uNight > 0.01 && d.y > 0.05) {
          vec2 sp = d.xz / (d.y + 0.2) * 220.0;
          float st = step(0.9985, hash(floor(sp)));
          col += vec3(0.7, 0.78, 0.9) * st * uNight * 0.45 * smoothstep(0.05, 0.3, d.y);
        }
        gl_FragColor = vec4(col, 1.0);
        #include <colorspace_fragment>
      }`,
  });
  const sky = new THREE.Mesh(new THREE.SphereGeometry(R, 48, 32), skyMat);
  sky.frustumCulled = false;
  scene.add(sky);

  /* ---- mountain ridges: three receding flowing silhouette layers ---- */
  function ridgeLayer(radius, height, color, seed, alpha) {
    const c = document.createElement('canvas');
    c.width = 4096; c.height = 256;
    const ctx = c.getContext('2d');
    let s = seed * 16807 + 1;
    const rnd = () => { s = (s * 16807) % 2147483647; return s / 2147483647; };
    // craggy blue ridges: integer cycle counts 7..450, decreasing amplitude
    const H = [];
    const freqs = [7, 13, 23, 41, 71, 127, 211, 349, 450];
    for (let k = 0; k < freqs.length; k++) {
      H.push({ f: freqs[k], a: 1 / (1 + k * 0.7), ph: rnd() * 6.283 });
    }
    const N = 2048;
    const prof = new Float32Array(N + 1);
    for (let i = 0; i <= N; i++) {
      const t = i / N;
      let v = 0;
      for (const h of H) v += h.a * Math.sin(t * h.f * 6.283 + h.ph);
      prof[i] = 0.64 + 0.116 * v;
    }
    // minimal smoothing to keep craggy detail
    const sm = new Float32Array(N + 1);
    for (let i = 0; i <= N; i++) {
      let acc = 0, n = 0;
      for (let k = -1; k <= 1; k++) { const j = i + k; if (j >= 0 && j <= N) { acc += prof[j]; n++; } }
      sm[i] = acc / n;
    }
    ctx.clearRect(0, 0, 4096, 256);
    // vertical gradient: full ridge color down to row ~135, then feather
    // the feet into the ground haze (world y=0 is canvas row 175 of 256)
    // draw the ridge silhouette in full color, then feather the feet into
    // the ground haze with a destination-out gradient (world y=0 is row 175)
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(0, 256);
    for (let i = 0; i <= N; i++) {
      const x = (i / N) * 4096;
      const y = 256 - (256 - 60) * (0.35 + 0.6 * sm[i]);
      ctx.lineTo(x, y);
    }
    ctx.lineTo(4096, 256);
    ctx.closePath();
    ctx.fill();
    const fade = ctx.createLinearGradient(0, 0, 0, 256);
    fade.addColorStop(0, 'rgba(0,0,0,0)');
    fade.addColorStop(135 / 256, 'rgba(0,0,0,0)');
    fade.addColorStop(175 / 256, 'rgba(0,0,0,1)');
    fade.addColorStop(1, 'rgba(0,0,0,1)');
    ctx.globalCompositeOperation = 'destination-out';
    ctx.fillStyle = fade;
    ctx.fillRect(0, 0, 4096, 256);
    ctx.globalCompositeOperation = 'source-over';
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    const mat = new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity: alpha, side: THREE.DoubleSide, depthWrite: false, fog: false });
    const geo = new THREE.CylinderGeometry(radius, radius, height * 2.2, 96, 1, true);
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.y = height * 0.4;
    return mesh;
  }
  const ridges = [
    ridgeLayer(1150, 55, '#7a86a0', 11, 0.42),
    ridgeLayer(1280, 75, '#66738f', 29, 0.32),
    ridgeLayer(1420, 95, '#525f7c', 47, 0.24),
  ];
  ridges.forEach(r => scene.add(r));

  /* ---- lights ---- */
  const hemi = new THREE.HemisphereLight(PRESETS.dusk.hemiSky, PRESETS.dusk.hemiGround, PRESETS.dusk.hemiI);
  scene.add(hemi);
  // gentle cool blue edge light for night readability
  const edge = new THREE.DirectionalLight(0x5a7ac0, 0);
  edge.position.set(120, 80, 160);
  scene.add(edge);
  const sun = new THREE.DirectionalLight(PRESETS.dusk.sun, PRESETS.dusk.sunI);
  sun.position.set(...PRESETS.dusk.sunPos);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.camera.near = 20;
  sun.shadow.camera.far = 900;
  const S = 220;
  sun.shadow.camera.left = -S; sun.shadow.camera.right = S;
  sun.shadow.camera.top = S; sun.shadow.camera.bottom = -S;
  sun.shadow.bias = -0.0004;
  sun.shadow.normalBias = 0.02;
  scene.add(sun);
  scene.add(sun.target);

  scene.fog = new THREE.FogExp2(PRESETS.dusk.fog, PRESETS.dusk.fogD);

  /* ---- PMREM environment (baked per mode, never per frame) ---- */
  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();
  const envScenes = {};
  function bakeEnv(mode) {
    if (envScenes[mode]) return envScenes[mode];
    const p = PRESETS[mode];
    const es = new THREE.Scene();
    const g = new THREE.SphereGeometry(50, 32, 16);
    const m = new THREE.ShaderMaterial({
      side: THREE.BackSide,
      uniforms: {
        uTop: { value: new THREE.Color(p.envTop) },
        uHor: { value: new THREE.Color(p.envHorizon) },
        uGnd: { value: new THREE.Color(p.envGround) },
      },
      vertexShader: `varying vec3 vP; void main(){ vP = normalize(position); gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.0); }`,
      fragmentShader: `varying vec3 vP; uniform vec3 uTop,uHor,uGnd;
        void main(){ float h = vP.y;
          vec3 c = h > 0.0 ? mix(uHor, uTop, smoothstep(0.0, 0.5, h)) : mix(uHor, uGnd, smoothstep(0.0, 0.6, -h));
          gl_FragColor = vec4(c, 1.0); }`,
    });
    es.add(new THREE.Mesh(g, m));
    const rt = pmrem.fromScene(es, 0.04);
    envScenes[mode] = rt.texture;
    return rt.texture;
  }
  bakeEnv('dusk'); bakeEnv('day'); bakeEnv('night');
  scene.environment = envScenes.dusk;

  /* ---- preset application ---- */
  const cA = new THREE.Color(), cB = new THREE.Color();
  function lerpColor(target, hexA, hexB, t) {
    cA.setHex(hexA); cB.setHex(hexB);
    target.copy(cA).lerp(cB, t);
  }
  function applyPreset(mode, t = 0) {
    const from = state._from || state.preset, to = PRESETS[mode];
    const mix = (a, b) => a + (b - a) * t;
    lerpColor(skyMat.uniforms.uTop.value, from.top, to.top, t);
    lerpColor(skyMat.uniforms.uMid.value, from.mid, to.mid, t);
    lerpColor(skyMat.uniforms.uLow.value, from.low, to.low, t);
    lerpColor(skyMat.uniforms.uHorizon.value, from.horizon, to.horizon, t);
    lerpColor(skyMat.uniforms.uSunColor.value, from.sun, to.sun, t);
    lerpColor(skyMat.uniforms.uCloud.value, from.cloud, to.cloud, t);
    skyMat.uniforms.uCloudI.value = mix(from.cloudI, to.cloudI, t);
    skyMat.uniforms.uNight.value = mix(from.night, to.night, t);
    sun.color.copy(cA.setHex(from.sun).lerp(cB.setHex(to.sun), t));
    sun.intensity = mix(from.sunI, to.sunI, t);
    sun.position.set(
      mix(from.sunPos[0], to.sunPos[0], t),
      mix(from.sunPos[1], to.sunPos[1], t),
      mix(from.sunPos[2], to.sunPos[2], t)
    );
    skyMat.uniforms.uSunDir.value.copy(sun.position).normalize();
    hemi.color.copy(cA.setHex(from.hemiSky).lerp(cB.setHex(to.hemiSky), t));
    hemi.groundColor.copy(cA.setHex(from.hemiGround).lerp(cB.setHex(to.hemiGround), t));
    hemi.intensity = mix(from.hemiI, to.hemiI, t);
    edge.intensity = mix(from.edgeI ?? 0, to.edgeI ?? 0, t);
    scene.fog.color.copy(cA.setHex(from.fog).lerp(cB.setHex(to.fog), t));
    scene.fog.density = mix(from.fogD, to.fogD, t);
    state.mode = mode;
    if (t >= 1) {
      state.preset = { ...to };
      scene.environment = envScenes[mode];
      for (const f of modeListeners) f();
      bakeShadows(); // rebake the static shadow map for the new sun
    }
  }

  const artificial = []; // { light, dusk, day, night }
  const modeListeners = [], artificialListeners = [];
  function registerArtificial(light, { dusk = 0, day = 0, night = 1 } = {}) {
    artificial.push({ light, dusk, day, night });
    applyArtificial();
  }
  function applyArtificial() {
    // during a transition, blend the artificial intensities with the same
    // easing so lamps/cars ramp smoothly with the sky
    const t = state._targetMode ? state._t * state._t * (3 - 2 * state._t) : 1;
    const fromM = state._fromMode || state.mode, toM = state.mode;
    for (const a of artificial) {
      const v = a[fromM] + (a[toM] - a[fromM]) * t;
      a.light.intensity = v;
    }
    for (const f of artificialListeners) f();
  }
  function onModeChange(fn) { modeListeners.push(fn); }
  function onArtificialChange(fn) { artificialListeners.push(fn); }

  function setMode(mode, instant = false) {
    if (!PRESETS[mode]) mode = 'dusk';
    if (instant) {
      // cancel any in-flight automatic/explicit blend completely first
      state._targetMode = null;
      state._fromMode = null;
      state._t = 1;
      state._from = { ...state.preset };
      applyPreset(mode, 1);
      applyArtificial();
      return;
    }
    // capture the current interpolated state as the transition source
    state._from = { ...state.preset };
    if (state._targetMode) {
      // mid-transition: snapshot the actual interpolated values
      const e = state._t * state._t * (3 - 2 * state._t);
      const f = state._from, o = PRESETS[state._targetMode];
      const m = (a, b) => a + (b - a) * e;
      const snap = {};
      for (const k of ['top', 'mid', 'low', 'horizon', 'sun', 'cloud', 'hemiSky', 'hemiGround', 'fog']) {
        snap[k] = new THREE.Color(f[k]).lerp(new THREE.Color(o[k]), e).getHex();
      }
      for (const k of ['sunI', 'hemiI', 'fogD', 'cloudI', 'night']) snap[k] = m(f[k], o[k]);
      snap.sunPos = [m(f.sunPos[0], o.sunPos[0]), m(f.sunPos[1], o.sunPos[1]), m(f.sunPos[2], o.sunPos[2])];
      state._from = snap;
    }
    state._to = PRESETS[mode];
    state._t = 0;
    state._targetMode = mode;
    state._fromMode = state.mode;
    applyArtificial(); // start the artificial-light ramp immediately
  }

  function update(dt) {
    skyMat.uniforms.uTime.value += dt;
    sky.position.copy(scene.userData.cameraPos || new THREE.Vector3());
    if (state._targetMode) {
      state._t = Math.min(1, state._t + dt / 2.2);
      const e = state._t * state._t * (3 - 2 * state._t);
      applyPreset(state._targetMode, e);
      applyArtificial(); // lamps follow the same curve every frame
      if (state._t >= 1) { state._targetMode = null; state._fromMode = null; applyArtificial(); }
    }
  }

  function bakeShadows() {
    sun.shadow.camera.updateProjectionMatrix();
    // bake once per call; the map is not re-rendered every frame
    sun.shadow.autoUpdate = false;
    sun.shadow.needsUpdate = true;
  }

  return {
    update, setMode, registerArtificial, applyArtificial, bakeShadows,
    onModeChange, onArtificialChange,
    get mode() { return state.mode; },
    sun, hemi, sky,
  };
}
