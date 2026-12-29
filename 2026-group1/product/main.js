import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

function init() {
let renderQueued = false;
const stage = document.getElementById("stage");
const status = document.getElementById("status");
const loaderEl = document.getElementById("loader");
const progressFill = document.getElementById("progress-fill");
const progressLabel = document.getElementById("progress-label");

let renderer = null;
try {
  renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(stage.clientWidth, stage.clientHeight);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  stage.appendChild(renderer.domElement);
} catch (e) {
  const fb = document.createElement("div");
  fb.id = "webgl-fallback";
  fb.className = "webgl-fallback";
  fb.innerHTML = `<h2>3D 视图不可用</h2><p>您的浏览器或设备不支持 WebGL，无法显示 Ploopy 耳机的 3D 装配模型。请尝试更新浏览器或启用硬件加速。</p>`;
  stage.appendChild(fb);
  status.textContent = "WebGL 不可用";
  loaderEl.style.display = "none";
  window.__site = { ready: false, errors: ["WebGL not supported"], parts: [], progress: 0, selectedPart: null, section: 0 };
  return;
}

const scene = new THREE.Scene();
scene.background = null;

const camera = new THREE.PerspectiveCamera(45, stage.clientWidth / stage.clientHeight, 0.1, 100);
camera.position.set(0, 0.5, 3);

const controls = new OrbitControls(camera, renderer.domElement);
const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
controls.enableDamping = !prefersReducedMotion;
controls.dampingFactor = 0.08;
controls.enableZoom = false;
controls.target.set(0, 0, 0);
let modelRadius = 1;
let modelCenter = new THREE.Vector3();
const EXPLODE_MAX = 50;

const hemi = new THREE.HemisphereLight(0xffffff, 0x223344, 0.9);
scene.add(hemi);
const key = new THREE.DirectionalLight(0xffffff, 1.4);
key.position.set(2, 3, 2);
scene.add(key);
const fill = new THREE.DirectionalLight(0x88aaff, 0.5);
fill.position.set(-2, 1, -2);
scene.add(fill);

const parts = [];
const errors = [];
const meshData = [];
let model = null;
let modelSize = new THREE.Vector3();
let scrollProgress = 0;
let initializedFromUrl = false;
let selectedPart = null;
let currentSection = 0;

const partInfo = {
  "HEB_-_Headband-23": { group: "头梁", title: "头梁", body: "头梁支撑左右耳侧组件。官方装配说明指出，两个滑块插入头梁时会产生棘轮式咔哒声。" },
  "HEB_-_Headband-35": { group: "头梁", title: "头梁", body: "头梁支撑左右耳侧组件。官方装配说明指出，两个滑块插入头梁时会产生棘轮式咔哒声。" },
  "HPH-013-06": { group: "耳罩", title: "模型左侧耳罩区域", body: "该网格在模型负 X 侧。官方装配说明指出，需对准耳罩并旋转以安装到驱动器上。" },
  "HPH-018-12": { group: "耳罩", title: "模型右侧耳罩区域", body: "该网格在模型正 X 侧。官方装配说明指出，需对准耳罩并旋转以安装到驱动器上。" },
  "HPH-032-18": { group: "驱动组件", title: "耳侧内部结构", body: "该组位于耳罩内部。官方装配说明指出，每侧由镜像柔性电路板、打印内/外环和磁铁组装而成。" },
  "HPH-032-37": { group: "驱动组件", title: "耳侧内部结构", body: "该组位于耳罩内部。官方装配说明指出，每侧由镜像柔性电路板、打印内/外环和磁铁组装而成。" }
};

const sectionNames = ["总览", "头梁", "支撑区", "耳罩", "驱动组件", "展开总览"];
const stageProgresses = [0, 0.16, 0.36, 0.56, 0.76, 1];
const subtitleCues = [
  "一副开源平面磁性耳机。向下滚动，从整体装配看起。",
  "两道波形头梁向上分离，露出两端的滑块。",
  "支臂连接头梁与耳罩，转轴让耳罩贴合头部。",
  "左右耳罩沿轴向层层展开，铜色标出内部的环。",
  "靠近右侧，观察铜色驱动单元和外环的相对位置。",
  "41 个模型节点已展开。向上滚动，重新组装耳机。"
];
const subtitleEl = document.querySelector(".hero .subtitle");
if (subtitleEl) subtitleEl.setAttribute("aria-live", "polite");

const loader = new GLTFLoader();
loader.load(
  "assets/ploopy-reva.glb",
  (gltf) => {
    model = gltf.scene;
    const box = new THREE.Box3().setFromObject(model);
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());
    const maxDim = Math.max(size.x, size.y, size.z) || 1;
    
    model.traverse((o) => {
      if (o.isMesh) {
        o.castShadow = true;
        o.receiveShadow = true;
        const localPos = o.position.clone();
        const worldPos = new THREE.Vector3();
        o.getWorldPosition(worldPos);
        
        const dir = worldPos.clone().sub(center);
        if (dir.lengthSq() < 1e-6) {
          dir.set(0, 1, 0);
        } else {
          dir.normalize();
        }
        
        const partEntry = { name: o.name || o.uuid, position: [worldPos.x, worldPos.y, worldPos.z] };
        parts.push(partEntry);
        
        let interval = [0.76, 1];
        const name = o.name || "";
        if (name.startsWith("HEB_-_Headband")) {
          const suffixMatch = name.match(/(\d+)$/);
          const suffix = suffixMatch ? parseInt(suffixMatch[1], 10) : -1;
          if ([23, 29, 35, 36].includes(suffix)) {
            interval = [0, 0.16];
          } else {
            interval = [0.16, 0.36];
          }
        } else if (name.startsWith("HPH-013") || name.startsWith("HPH-018")) {
          interval = [0.36, 0.56];
        } else if (name.startsWith("HPH-032")) {
          interval = [0.56, 0.76];
        }
        
        meshData.push({ mesh: o, startPos: localPos, dir: dir, partEntry: partEntry, interval: interval });
      }
    });

    modelCenter.copy(center);
    const sphere = box.getBoundingSphere(new THREE.Sphere());
    modelRadius = sphere.radius + EXPLODE_MAX;
    
    scene.add(model);
    
    const params = new URLSearchParams(window.location.search);
    const pParam = params.get('p');
    if (pParam !== null) {
      let pVal = parseFloat(pParam);
      if (isFinite(pVal)) {
        scrollProgress = Math.min(1, Math.max(0, pVal));
        const maxScroll = document.documentElement.scrollHeight - window.innerHeight;
        if (maxScroll > 0) {
          window.scrollTo(0, scrollProgress * maxScroll);
        }
      }
    }
    
    resize();
    updateScroll();
    
    status.textContent = "模型已加载 · " + parts.length + " 个网格";
    loaderEl.style.display = "none";
    window.__site.ready = true;
  },
  undefined,
  (err) => {
    errors.push(String(err));
    status.textContent = "加载失败";
    loaderEl.style.display = "none";
    window.__site.errors = errors;
  }
);

window.__site = { ready: false, errors, parts, progress: 0, selectedPart: null, section: 0, cameraPosition: null };

function updateScroll() {
  const maxScroll = document.documentElement.scrollHeight - window.innerHeight;
  scrollProgress = maxScroll > 0 ? Math.min(1, Math.max(0, window.scrollY / maxScroll)) : 0;
  window.__site.progress = scrollProgress;
  if (progressFill) progressFill.style.width = (scrollProgress * 100) + "%";
  if (progressLabel) progressLabel.textContent = Math.round(scrollProgress * 100) + "%";
  
  meshData.forEach((d) => {
    const [start, end] = d.interval;
    let localFrac = 0;
    if (scrollProgress <= start) {
      localFrac = 0;
    } else if (scrollProgress >= end) {
      localFrac = 1;
    } else {
      localFrac = (scrollProgress - start) / (end - start);
      localFrac = localFrac * localFrac * (3 - 2 * localFrac);
    }
    const i = parseInt(d.mesh.name.slice(-2), 10); const t = new THREE.Vector3(); if (i >= 1 && i <= 17) { const x = [0,-32,-12,-50,-115,-83,-132,-67,-150,-99,51,117,134,32,84,101,12,151][i]; t.set(x, -0.2 * Math.abs(x), 0); } else if (i >= 18 && i <= 21) t.set(-57, -12, 0); else if (i >= 37 && i <= 40) t.set(57, -12, 0); else if (i >= 22 && i <= 36) t.copy(d.dir).multiplyScalar(EXPLODE_MAX); else if (i === 41) t.set(0, 0, -80); d.mesh.position.copy(d.startPos).addScaledVector(t, localFrac); if (!d.mesh.userData.__mat) { d.mesh.userData.__mat = true; const m = d.mesh.material.clone(); if (i === 41) { m.transparent = true; m.opacity = 0.025; m.depthWrite = false; } else if ([18, 37, 4, 11].includes(i)) m.color.set(0xb87333); else if ([1, 10, 7, 14].includes(i)) m.color.set(0x333333); else m.color.set(0xc0c0c0); m.metalness = 0.35; m.roughness = 0.42; d.mesh.material = m; }
  });
  
  if (model) {
    model.updateMatrixWorld(true);
    const tmpVec = new THREE.Vector3();
    meshData.forEach((d) => {
      d.mesh.getWorldPosition(tmpVec);
      d.partEntry.position = [tmpVec.x, tmpVec.y, tmpVec.z];
    });
  }
  
  applyScrollCamera();
  requestRender();
}

function applyScrollCamera() {
  if (!model) return;
  
  const fovRad = THREE.MathUtils.degToRad(camera.fov);
  const hFovRad = 2 * Math.atan(Math.tan(fovRad * 0.5) * camera.aspect);
  const halfFov = Math.min(fovRad, hFovRad) * 0.5;
  const keys = [
  { p: 0, yaw: -34, elev: 9, size: 148, tx: 0, ty: -6 },
  { p: 0.16, yaw: 4, elev: 34, size: 103, tx: 0, ty: 101 },
  { p: 0.36, yaw: 61, elev: 9, size: 128, tx: 28, ty: 30 },
  { p: 0.56, yaw: 8, elev: 14, size: 247, tx: 0, ty: -2 },
  { p: 0.76, yaw: 41, elev: -22, size: 119, tx: 130, ty: -77 },
  { p: 1, yaw: -13, elev: 8, size: 250, tx: 0, ty: 0 }
];

let yaw, elev, size, tx, ty;
if (prefersReducedMotion) {
  const k = keys[keys.length - 1];
  yaw = k.yaw; elev = k.elev; size = k.size; tx = k.tx; ty = k.ty;
} else {
  let i = 0;
  while (i < keys.length - 1 && scrollProgress > keys[i + 1].p) i++;
  const k0 = keys[i], k1 = keys[i + 1];
  let t = (scrollProgress - k0.p) / (k1.p - k0.p);
  t = t * t * (3 - 2 * t);
  yaw = k0.yaw + (k1.yaw - k0.yaw) * t;
  elev = k0.elev + (k1.elev - k0.elev) * t;
  size = k0.size + (k1.size - k0.size) * t;
  tx = k0.tx + (k1.tx - k0.tx) * t;
  ty = k0.ty + (k1.ty - k0.ty) * t;
}

const dist = size / Math.sin(halfFov);
const yawRad = THREE.MathUtils.degToRad(yaw);
const elevRad = THREE.MathUtils.degToRad(elev);

camera.position.set(
  tx + dist * Math.cos(elevRad) * Math.sin(yawRad),
  ty + dist * Math.sin(elevRad),
  dist * Math.cos(elevRad) * Math.cos(yawRad)
);
controls.target.set(tx, ty, 0);
  controls.update();
}

function resize() {
  const w = stage.clientWidth, h = stage.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  
  if (model) {
    const maxDim = modelRadius * 2;
    camera.near = maxDim / 100;
    camera.far = maxDim * 10;
  }
  
  camera.updateProjectionMatrix();
  applyScrollCamera();
  requestRender();
}
window.addEventListener("resize", resize);
window.addEventListener("scroll", updateScroll);
window.addEventListener("load", updateScroll);
resize();
updateScroll();

// Part selection logic
const partStrip = document.getElementById("part-strip");
const partDetail = document.getElementById("part-detail");
const partDetailTitle = document.getElementById("part-detail-title");
const partDetailBody = document.getElementById("part-detail-body");
const partDetailClose = document.getElementById("part-detail-close");
const partDetailId = document.getElementById("part-detail-id");
const partDetailSource = document.getElementById("part-detail-source");
let originalMaterial = null;
let highlightedMesh = null;
let isIsolated = false;

const partWikiUrls = {
  "头梁": "https://github.com/ploopyco/headphones/wiki/Part-4:-Headband",
  "耳罩": "https://github.com/ploopyco/headphones/wiki/Part-3:-Ear-Cups",
  "驱动组件": "https://github.com/ploopyco/headphones/wiki/Part-2:-Drivers"
};

function selectPart(partId) {
  if (highlightedMesh && originalMaterial) {
    highlightedMesh.material = originalMaterial;
    highlightedMesh = null;
    originalMaterial = null;
  }
  
  const info = partInfo[partId];
  if (!info) return;
  
  const meshEntry = meshData.find(d => d.partEntry.name === partId);
  if (meshEntry) {
    originalMaterial = meshEntry.mesh.material;
    const highlightMat = new THREE.MeshStandardMaterial({ color: 0x4f8cff, emissive: 0x224488, transparent: true, opacity: 0.8 });
    meshEntry.mesh.material = highlightMat;
    highlightedMesh = meshEntry.mesh;
  }
  
  partDetailTitle.textContent = info.title;
  partDetailBody.textContent = info.body;
  if (partDetailId) partDetailId.textContent = partId;
  if (partDetailSource) partDetailSource.href = partWikiUrls[info.group] || "#";
  partDetail.hidden = false;
  window.__site.selectedPart = partId;
  
  if (isIsolated) {
    meshData.forEach(d => { d.mesh.visible = (d.mesh === highlightedMesh); });
  }
  
  requestRender();
}

function closePartDetail() {
  if (highlightedMesh && originalMaterial) {
    highlightedMesh.material = originalMaterial;
    highlightedMesh = null;
    originalMaterial = null;
  }
  if (isIsolated) {
    meshData.forEach(d => { d.mesh.visible = true; });
    isIsolated = false;
    const isolateBtn = document.getElementById("part-isolate");
    if (isolateBtn) isolateBtn.setAttribute("aria-pressed", "false");
  }
  partDetail.hidden = true;
  window.__site.selectedPart = null;
  requestRender();
}

if (partStrip) {
  partStrip.querySelectorAll("button[data-part-id]").forEach(btn => {
    const handler = () => selectPart(btn.dataset.partId);
    btn.addEventListener("click", handler);
    btn.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); handler(); } });
  });
}

if (partDetailClose) partDetailClose.addEventListener("click", closePartDetail);
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !partDetail.hidden) closePartDetail(); });

const partIsolateBtn = document.getElementById("part-isolate");
if (partIsolateBtn) {
  partIsolateBtn.addEventListener("click", () => {
    if (!highlightedMesh) return;
    isIsolated = !isIsolated;
    partIsolateBtn.setAttribute("aria-pressed", String(isIsolated));
    meshData.forEach(d => { d.mesh.visible = isIsolated ? (d.mesh === highlightedMesh) : true; });
    requestRender();
  });
}

// Section navigation logic
const navLinks = document.querySelectorAll(".part-nav-link");

function updateSection() {
  const maxScroll = document.documentElement.scrollHeight - window.innerHeight;
  const progress = maxScroll > 0 ? window.scrollY / maxScroll : 0;
  
  let section = 0;
  for (let i = stageProgresses.length - 1; i >= 0; i--) {
    if (progress >= stageProgresses[i] - 0.001) {
      section = i;
      break;
    }
  }
  
  if (section !== window.__site.section) {
    window.__site.section = section;
    navLinks.forEach((link, i) => {
      if (i === section) link.setAttribute("aria-current", "step");
      else link.removeAttribute("aria-current");
    });
    if (subtitleEl) subtitleEl.textContent = subtitleCues[section];
  }
}

navLinks.forEach((link, i) => {
  link.addEventListener("click", (e) => {
    e.preventDefault();
    const maxScroll = document.documentElement.scrollHeight - window.innerHeight;
    const targetY = stageProgresses[i] * maxScroll;
    const behavior = prefersReducedMotion ? "auto" : "smooth";
    window.scrollTo({ top: targetY, behavior: behavior });
    if (i === 5) {
      status.textContent = "向上滚动以重新装配";
    }
  });
});

window.addEventListener("scroll", updateSection);
updateSection();
if (subtitleEl) subtitleEl.textContent = subtitleCues[window.__site.section];

renderer.domElement.style.touchAction = 'pan-y';

// M11: 3D Mesh Click Selection
const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
let pointerDownPos = null;
let pointerDownTime = 0;
let pointerMoved = false;
let activePointerId = null;

renderer.domElement.addEventListener('pointerdown', (e) => {
  pointerDownPos = { x: e.clientX, y: e.clientY };
  pointerDownTime = performance.now();
  pointerMoved = false;
  activePointerId = e.pointerId;
});

renderer.domElement.addEventListener('pointermove', (e) => {
  if (e.pointerId !== activePointerId || !pointerDownPos) return;
  const dx = e.clientX - pointerDownPos.x;
  const dy = e.clientY - pointerDownPos.y;
  if (Math.sqrt(dx * dx + dy * dy) > 5) {
    pointerMoved = true;
  }
});

renderer.domElement.addEventListener('pointercancel', (e) => {
  if (e.pointerId === activePointerId) {
    pointerDownPos = null;
    activePointerId = null;
    pointerMoved = false;
  }
});

renderer.domElement.addEventListener('pointerup', (e) => {
  if (e.pointerId !== activePointerId || !pointerDownPos) return;
  const dx = e.clientX - pointerDownPos.x;
  const dy = e.clientY - pointerDownPos.y;
  const dist = Math.sqrt(dx * dx + dy * dy);
  const duration = performance.now() - pointerDownTime;
  pointerDownPos = null;
  activePointerId = null;

  if (pointerMoved || dist > 5 || duration > 300) return;

  const rect = renderer.domElement.getBoundingClientRect();
  pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

  raycaster.setFromCamera(pointer, camera);
  const visibleMeshes = meshData.filter(d => d.mesh.visible).map(d => d.mesh);
  const intersects = raycaster.intersectObjects(visibleMeshes, false);

  if (intersects.length > 0) {
    const hitMesh = intersects[0].object;
    const meshEntry = meshData.find(d => d.mesh === hitMesh);
    if (meshEntry) {
      const partId = meshEntry.partEntry.name;
      if (partInfo[partId]) {
        selectPart(partId);
        window.__site.lastPointerPart = partId;
        window.__site.pointerPickCount = (window.__site.pointerPickCount || 0) + 1;
      }
    }
  }
});

function requestRender() {
  if (renderQueued) return;
  renderQueued = true;
  requestAnimationFrame(() => {
    renderQueued = false;
    controls.update();
    renderer.render(scene, camera);
    window.__site.cameraPosition = [camera.position.x, camera.position.y, camera.position.z];
    window.__site.cameraTarget = [controls.target.x, controls.target.y, controls.target.z];
    window.__site.visibleParts = meshData.filter(d => d.mesh.visible).map(d => d.partEntry.name);
  });
}
controls.addEventListener('change', requestRender);

const resetBtn = document.getElementById("camera-reset");
if (resetBtn) {
  resetBtn.addEventListener("click", () => {
    applyScrollCamera();
    requestRender();
  });
}

}

init();


(() => {
  const links = Array.from(document.querySelectorAll('.part-nav-link'));
  const eyebrow = document.querySelector('.eyebrow');
  const total = links.length;
  const isWide = () => window.matchMedia('(min-width: 768px)').matches;

  const sync = () => {
    const idx = links.findIndex(l => l.getAttribute('aria-current') === 'step');
    if (idx < 0) return;
    const label = links[idx].textContent.trim();
const headings = ["Ploopy", "悬浮头梁", "转轴支臂", "耳罩分层", "平面磁驱动", "拆解全景"];
document.querySelector('.title').textContent = headings[idx];
    const num = String(idx + 1).padStart(2, '0');
    const hint = isWide() ? ' ← →' : '';
    if (eyebrow) eyebrow.textContent = `${num} / ${String(total).padStart(2, '0')} · ${label}${hint}`;
  };

  const go = (dir) => {
    const idx = links.findIndex(l => l.getAttribute('aria-current') === 'step');
    if (idx < 0) return;
    const next = idx + dir;
    if (next < 0 || next >= total) return;
    links[next].click();
  };

  document.addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || e.shiftKey) return;
    const t = e.target;
    if (t && (t.isContentEditable || t.tagName === 'INPUT' || t.tagName === 'TEXTAREA')) return;
    if (e.key === 'ArrowRight') { e.preventDefault(); go(1); }
    else if (e.key === 'ArrowLeft') { e.preventDefault(); go(-1); }
    else if (e.key === 'Home') { e.preventDefault(); links[0].click(); }
    else if (e.key === 'End') { e.preventDefault(); links[total - 1].click(); }
  });

  const mo = new MutationObserver(sync);
  links.forEach(l => mo.observe(l, { attributes: true, attributeFilter: ['aria-current'] }));
  window.addEventListener('resize', sync);
  sync();
})();


(() => {
  const bar = document.querySelector('.progress-bar');
  const fill = document.getElementById('progress-fill');
  const label = document.getElementById('progress-label');
  if (!bar || !fill || !label) return;

  const handle = document.createElement('div');
  handle.className = 'progress-handle';
  bar.appendChild(handle);

  const getRange = () => {
    const max = document.documentElement.scrollHeight - window.innerHeight;
    return max > 0 ? max : 1;
  };

  const update = (frac) => {
    const clamped = Math.max(0, Math.min(1, frac));
    const pct = Math.round(clamped * 100);
    fill.style.width = pct + '%';
    handle.style.left = pct + '%';
    label.textContent = pct + '%';
    bar.setAttribute('aria-valuenow', pct);
  };

  const setFromX = (clientX) => {
    const rect = bar.getBoundingClientRect();
    const frac = (clientX - rect.left) / rect.width;
    const target = frac * getRange();
    window.scrollTo({ top: target, behavior: 'auto' });
    update(frac);
  };

  let dragging = false;

  bar.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    dragging = true;
    bar.setPointerCapture(e.pointerId);
    setFromX(e.clientX);
    e.preventDefault();
  });

  bar.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    setFromX(e.clientX);
  });

  const endDrag = (e) => {
    if (!dragging) return;
    dragging = false;
    bar.releasePointerCapture(e.pointerId);
  };

  bar.addEventListener('pointerup', endDrag);
  bar.addEventListener('pointercancel', endDrag);

  bar.addEventListener('keydown', (e) => {
    const current = parseInt(bar.getAttribute('aria-valuenow') || '0', 10) / 100;
    let next = current;
    if (e.key === 'ArrowLeft') next = Math.max(0, current - 0.01);
    else if (e.key === 'ArrowRight') next = Math.min(1, current + 0.01);
    else if (e.key === 'Home') next = 0;
    else if (e.key === 'End') next = 1;
    else return;
    e.preventDefault();
    e.stopPropagation();
    const target = next * getRange();
    window.scrollTo({ top: target, behavior: 'auto' });
    update(next);
  });

  const syncOnScroll = () => {
    const max = getRange();
    const frac = window.scrollY / max;
    update(frac);
  };

  window.addEventListener('scroll', syncOnScroll, { passive: true });
  syncOnScroll();
})();
(() => { const el = document.querySelector('.progress-bar'); if (!el) return; el.setAttribute('role', 'slider'); el.setAttribute('tabindex', '0'); el.setAttribute('aria-label', '拆解进度'); })();
