// forbidden_city.js — Forbidden City precinct (M2 complete).
import * as THREE from 'three';
import { buildTerrace } from './forbidden_city_stone.js';
import { buildTimber } from './forbidden_city_timber.js';
import { buildCourtPavement } from './forbidden_city_court.js';
import { buildCourtHalls } from './forbidden_city_halls.js';
import { buildWalls } from './forbidden_city_walls.js';
import { buildGoldenWater } from './forbidden_city_canal.js';
import { buildTaiheGate } from './forbidden_city_gate.js';

export function buildForbiddenCity(scene, registerLandmark, atmosphere) {
  const g = new THREE.Group();
  g.name = 'forbidden_city';

  const taiheHall = new THREE.Group();
  taiheHall.name = 'taihe_hall';
  taiheHall.position.set(0, 0, 60);
  taiheHall.add(buildTerrace());
  taiheHall.add(buildTimber(atmosphere));
  g.add(taiheHall);
  g.add(buildCourtPavement());
  g.add(buildCourtHalls(atmosphere));
  g.add(buildWalls(atmosphere));
  g.add(buildGoldenWater(atmosphere));
  g.add(buildTaiheGate(atmosphere));
  const gal = g.getObjectByName('taihe_gate_galleries');
  if (gal) g.add(gal);

  // warm restrained architectural accent lights at night
  const warm = new THREE.PointLight(0xffb066, 0, 60, 1.8);
  warm.position.set(0, 14, 60);
  const warm2 = new THREE.PointLight(0xffb066, 0, 40, 1.8);
  warm2.position.set(0, 10, 108);
  g.add(warm, warm2);
  const f = () => {
    const m = atmosphere ? atmosphere.mode : 'dusk';
    warm.intensity = m === 'night' ? 2.2 : m === 'dusk' ? 1.2 : 0;
    warm2.intensity = m === 'night' ? 1.6 : m === 'dusk' ? 0.9 : 0;
  };
  f();
  if (atmosphere) atmosphere.onModeChange(f);

  registerLandmark('forbidden_city', g);
  return g;
}
