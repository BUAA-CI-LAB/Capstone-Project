// china_zun.js — CITIC Tower (China Zun): 96-unit lofted concave profile.
// SDK tower supplies the curved silver edge trims and 3-material body
// (glazing + two caps). We keep those materials untouched and add only:
// a translucent blade crown fitted to the exterior profile, a slim
// chamfered parapet, beacons, and a flared foot with recessed entrance.
import * as THREE from 'three';
import { tower } from 'arch_sdk';

const H = 96, BASE = 14.2, WAIST = 0.692, CROWN = 0.885, WAIST_Y = 53;

// Crown detailing built directly from the SDK tower's glass mesh geometry.
// The upper side grid: 3 rings x 81 positions (0..80 incl. seam), running
// 4.36 units down from the highest point. Indices 0..79 are the exact top
// outline in order around the whole facade at y=96; 80 is the closing
// duplicate. 81..160 form the second band; 162..241 the fin bases.
function buildCrown(ring) {
  const g = new THREE.Group();
  g.name = 'china_zun_crown';
  const topY = H;
  const lift = 0.025; // subtle radial raise to prevent z-flicker
  // fine continuous rounded pale metal edge at the very top
  const edgeMat = new THREE.MeshStandardMaterial({
    color: 0xe8edf2, metalness: 0.95, roughness: 0.2,
    emissive: 0xdfe9f2, emissiveIntensity: 0.25,
  });
  const edgePts = [];
  for (let i = 0; i < 80; i++) {
    const p = ring[i];
    edgePts.push(new THREE.Vector3(p.x, topY - 0.05, p.z).addScaledVector(
      new THREE.Vector3(p.x, 0, p.z).normalize(), lift));
  }
  const edge = new THREE.Mesh(
    new THREE.TubeGeometry(new THREE.CatmullRomCurve3(edgePts, true), 80, 0.09, 6, true),
    edgeMat
  );
  g.add(edge);
  // luminous slender band just below the roof (indices 81..160)
  const bandMat = new THREE.MeshStandardMaterial({
    color: 0xcfd8e0, metalness: 0.8, roughness: 0.3,
    emissive: 0xbfd4e8, emissiveIntensity: 0.5,
  });
  const bandPts = [];
  for (let i = 81; i <= 160; i++) {
    const p = ring[i];
    bandPts.push(new THREE.Vector3(p.x, p.y, p.z).addScaledVector(
      new THREE.Vector3(p.x, 0, p.z).normalize(), lift));
  }
  const band = new THREE.Mesh(
    new THREE.TubeGeometry(new THREE.CatmullRomCurve3(bandPts, true), 80, 0.05, 5, true),
    bandMat
  );
  g.add(band);
  // delicate satin vertical fins: top index i -> base index i+162
  const finMat = new THREE.MeshStandardMaterial({
    color: 0xdde3e9, metalness: 0.9, roughness: 0.35,
    emissive: 0xcfe0f0, emissiveIntensity: 0.15,
  });
  const FIN = 80;
  const fins = new THREE.InstancedMesh(new THREE.BoxGeometry(0.07, 1, 0.07), finMat, FIN);
  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0);
  const v1 = new THREE.Vector3(), v2 = new THREE.Vector3(), mid = new THREE.Vector3();
  for (let i = 0; i < FIN; i++) {
    const pt = ring[i], pb = ring[i + 162];
    v1.set(pb.x, pb.y, pb.z);
    v2.set(pt.x, pt.y, pt.z);
    mid.copy(v1).add(v2).multiplyScalar(0.5);
    const dir = new THREE.Vector3().subVectors(v2, v1).normalize();
    q.setFromUnitVectors(up, dir);
    const len = v1.distanceTo(v2);
    m4.compose(mid, q, new THREE.Vector3(1, len, 1));
    fins.setMatrixAt(i, m4);
  }
  fins.castShadow = true;
  g.add(fins);
  // a few very small aviation lights at real top positions
  const beaconMat = new THREE.MeshStandardMaterial({ color: 0x330000, emissive: 0xff2222, emissiveIntensity: 1.2 });
  for (const i of [10, 36, 62]) {
    const p = ring[i];
    const b = new THREE.Mesh(new THREE.SphereGeometry(0.08, 6, 6), beaconMat);
    b.position.set(p.x, topY + 0.05, p.z);
    g.add(b);
  }
  return g;
}

function buildFoot() {
  const g = new THREE.Group();
  g.name = 'china_zun_foot';
  const steel = new THREE.MeshStandardMaterial({ color: 0x9aa2ac, metalness: 0.85, roughness: 0.35 });
  const dark = new THREE.MeshStandardMaterial({ color: 0x2a2d31, roughness: 0.9 });
  // flared foot ring
  const flare = new THREE.Mesh(new THREE.CylinderGeometry(BASE * 0.62, BASE * 0.72, 3.2, 24, 1, true), steel);
  flare.position.y = 1.6;
  flare.castShadow = true;
  g.add(flare);
  // recessed dark entrance
  const recess = new THREE.Mesh(new THREE.BoxGeometry(BASE * 0.9, 3.0, BASE * 0.9), dark);
  recess.position.y = 1.5;
  g.add(recess);
  // ring of glass below the flared steel canopy
  const glassRing = new THREE.Mesh(
    new THREE.CylinderGeometry(BASE * 0.66, BASE * 0.66, 2.6, 24, 1, true),
    new THREE.MeshStandardMaterial({
      color: 0x1a222a, roughness: 0.2, metalness: 0.8,
      emissive: 0xffb066, emissiveIntensity: 0.5, side: THREE.DoubleSide,
    })
  );
  glassRing.position.y = 1.5;
  g.add(glassRing);
  // low stone planters and bollards at the foot
  const stone = new THREE.MeshStandardMaterial({ color: 0x8a857c, roughness: 0.9 });
  for (const a of [0.8, 2.3, 3.9, 5.4]) {
    const pl = new THREE.Mesh(new THREE.BoxGeometry(2.4, 0.5, 0.9), stone);
    pl.position.set(Math.cos(a) * 6.4, 0.25, Math.sin(a) * 6.4);
    pl.rotation.y = -a;
    g.add(pl);
  }
  // canopy
  const canopy = new THREE.Mesh(new THREE.CylinderGeometry(BASE * 0.78, BASE * 0.78, 0.25, 24), steel);
  canopy.position.y = 3.4;
  canopy.castShadow = true;
  g.add(canopy);
  // fine vertical steel supports
  const postGeo = new THREE.CylinderGeometry(0.09, 0.09, 3.3, 6);
  const N = 16, R = BASE * 0.72;
  const posts = new THREE.InstancedMesh(postGeo, steel, N);
  const m4 = new THREE.Matrix4();
  for (let i = 0; i < N; i++) {
    const a = (i / N) * Math.PI * 2;
    m4.makeTranslation(Math.cos(a) * R, 1.65, Math.sin(a) * R);
    posts.setMatrixAt(i, m4);
  }
  posts.castShadow = true;
  g.add(posts);
  return g;
}

export function buildChinaZun(atmosphere) {
  const g = new THREE.Group();
  g.name = 'china_zun';
  g.position.set(86, 0, -24);

  // SDK tower: base 14.2, waist .692, crown .885 — keeps its own
  // glazing material (map + emissiveMap) and cap/corner trim materials.
  const t = tower(BASE, BASE, H, WAIST, CROWN, 0, 0, 3);
  g.add(t);

  // collect the SDK glazing material (first of the 3-material array)
  let glazing = null;
  let glassMesh = null;
  t.traverse(o => {
    if (o.isMesh && Array.isArray(o.material) && o.material[0] && o.material[0].emissiveMap) {
      glazing = o.material[0];
      glassMesh = o;
    }
  });
  if (!glassMesh) {
    t.traverse(o => {
      if (o.isMesh && o.geometry && o.geometry.attributes.position &&
          o.geometry.attributes.position.count >= 242) glassMesh = o;
    });
  }

  // exact top outline from the SDK glass geometry: 80 unique Vector3s
  const ring = [];
  if (glassMesh) {
    const pos = glassMesh.geometry.attributes.position;
    for (let i = 0; i < 242; i++) {
      const v = new THREE.Vector3();
      v.fromBufferAttribute(pos, i);
      ring.push(v);
    }
  }
  if (ring.length === 242) g.add(buildCrown(ring));
  g.add(buildFoot());

  const apply = () => {
    const m = atmosphere ? atmosphere.mode : 'dusk';
    if (glazing) {
      glazing.emissiveIntensity = m === 'night' ? 8.5 : m === 'dusk' ? 0.55 : 0.12;
      glazing.emissive.setHex(m === 'night' ? 0xffe9c4 : m === 'dusk' ? 0xffb877 : 0x8899aa);
      // bright blue sky reflection catches the curve of the shaft
      glazing.envMapIntensity = m === 'night' ? 3.2 : m === 'dusk' ? 1.6 : 1.0;
    }
  };
  apply();
  if (atmosphere) atmosphere.onModeChange(apply);
  return g;
}
