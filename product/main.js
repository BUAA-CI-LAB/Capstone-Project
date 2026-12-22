import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const stage = document.getElementById("stage");
const status = document.getElementById("status");
const loaderEl = document.getElementById("loader");
const progressFill = document.getElementById("progress-fill");
const progressLabel = document.getElementById("progress-label");

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(stage.clientWidth, stage.clientHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
stage.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0e0f12);

const camera = new THREE.PerspectiveCamera(45, stage.clientWidth / stage.clientHeight, 0.1, 100);
camera.position.set(0, 0.5, 3);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.enableZoom = false;
controls.target.set(0, 0, 0);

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
let modelCenter = new THREE.Vector3();
let modelSize = new THREE.Vector3();
let scrollProgress = 0;
let initializedFromUrl = false;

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
        meshData.push({ mesh: o, startPos: localPos, dir: dir, partEntry: partEntry });
      }
    });

    const dist = maxDim * 1.6;
    camera.position.copy(center).add(new THREE.Vector3(0, size.y * 0.2, dist));
    controls.target.copy(center);
    camera.near = maxDim / 100;
    camera.far = maxDim * 10;
    camera.updateProjectionMatrix();
    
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
    
    status.textContent = "模型已装配 · " + parts.length + " 个零件";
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

window.__site = { ready: false, errors, parts, progress: 0 };

function updateScroll() {
  const maxScroll = document.documentElement.scrollHeight - window.innerHeight;
  scrollProgress = maxScroll > 0 ? Math.min(1, Math.max(0, window.scrollY / maxScroll)) : 0;
  window.__site.progress = scrollProgress;
  if (progressFill) progressFill.style.width = (scrollProgress * 100) + "%";
  if (progressLabel) progressLabel.textContent = Math.round(scrollProgress * 100) + "%";
  
  const maxOffset = 50;
  meshData.forEach((d) => {
    d.mesh.position.copy(d.startPos).addScaledVector(d.dir, scrollProgress * maxOffset);
  });
  
  if (model) {
    model.updateMatrixWorld(true);
    const tmpVec = new THREE.Vector3();
    meshData.forEach((d) => {
      d.mesh.getWorldPosition(tmpVec);
      d.partEntry.position = [tmpVec.x, tmpVec.y, tmpVec.z];
    });
  }
}

function resize() {
  const w = stage.clientWidth, h = stage.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  
  if (model) {
    const box = new THREE.Box3().setFromObject(model);
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());
    const maxDim = Math.max(size.x, size.y, size.z) || 1;
    
    const fovRad = THREE.MathUtils.degToRad(camera.fov);
    const distV = (maxDim * 0.5) / Math.tan(fovRad * 0.5);
    const hFovRad = 2 * Math.atan(Math.tan(fovRad * 0.5) * camera.aspect);
    const distH = (maxDim * 0.5) / Math.tan(hFovRad * 0.5);
    
    const dist = Math.max(distV, distH) * 1.6;
    camera.position.copy(center).add(new THREE.Vector3(0, size.y * 0.2, dist));
    controls.target.copy(center);
    camera.near = maxDim / 100;
    camera.far = maxDim * 10;
  }
  
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);
window.addEventListener("scroll", updateScroll);
window.addEventListener("load", updateScroll);
resize();
updateScroll();

renderer.domElement.style.touchAction = 'pan-y';

function tick() {
  controls.update();
  renderer.render(scene, camera);
  requestAnimationFrame(tick);
}
requestAnimationFrame(tick);
