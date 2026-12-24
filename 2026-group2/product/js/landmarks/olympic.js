// olympic.js — Olympic Green district: Bird's Nest, Water Cube, Olympic Tower, park & lake.
import * as THREE from 'three';
import { buildBirdsNest } from './olympic_birds_nest.js';
import { buildWaterCube } from './olympic_water_cube.js';
import { buildOlympicTower } from './olympic_tower.js';
import { buildOlympicPark } from './olympic_park.js';

export function buildOlympic(scene, registerLandmark, atmosphere) {
  const g = new THREE.Group();
  g.name = 'olympic';

  const nest = buildBirdsNest(atmosphere);
  const cube = buildWaterCube(atmosphere);
  const tower = buildOlympicTower(atmosphere);
  const park = buildOlympicPark(atmosphere);
  g.add(nest, cube, tower, park);

  // mode-specific lighting applied once at build, then re-applied on mode change
  const modeLights = {
    day:   { nest: 0.0,  cube: 0.48, tower: 0.15, park: 0.0 },
    dusk:  { nest: 0.55, cube: 0.85, tower: 0.55, park: 0.35 },
    night: { nest: 1.0,  cube: 1.35, tower: 1.0,  park: 0.8 },
  };
  // four simple intensity holders, one per setGlow control, with the
  // existing day/dusk/night numbers; atmosphere updates each holder's
  // `intensity` every frame during the blend, so the glow rises smoothly
  // with the sky instead of stepping at the mode switch
  const glowHolders = {
    nest: { intensity: 0, day: modeLights.day.nest, dusk: modeLights.dusk.nest, night: modeLights.night.nest },
    cube: { intensity: 0, day: modeLights.day.cube, dusk: modeLights.dusk.cube, night: modeLights.night.cube },
    tower: { intensity: 0, day: modeLights.day.tower, dusk: modeLights.dusk.tower, night: modeLights.night.tower },
    park: { intensity: 0, day: modeLights.day.park, dusk: modeLights.dusk.park, night: modeLights.night.park },
  };
  function applyGlow() {
    nest.setGlow(glowHolders.nest.intensity);
    cube.setGlow(glowHolders.cube.intensity);
    tower.setGlow(glowHolders.tower.intensity);
    park.setGlow(glowHolders.park.intensity);
  }
  for (const k of ['nest', 'cube', 'tower', 'park']) {
    const h = glowHolders[k];
    atmosphere.registerArtificial(h, { day: h.day, dusk: h.dusk, night: h.night });
  }
  atmosphere.onArtificialChange(applyGlow);
  applyGlow();
  // explicit mode choices and direct night URLs must respond instantly
  atmosphere.onModeChange(() => applyGlow());

  registerLandmark('olympic', g, park.update);
  return g;
}
