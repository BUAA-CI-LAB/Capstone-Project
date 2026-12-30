# M2d · The palace in its own landscape

New direction from our desktop audience. These are three distinct places in Beijing, each with its own shot sequence. They should NEVER share a skyline, even with free orbit or while scrolling backwards. The palace should feel like a hushed, low, enclosed historical precinct. Build a small visibility controller and a natural setting for each district. Leave the existing landmark geometry and cameras intact. First todo_write, read js/main.js, look at the exported names in js/geo_kit.js. One file per turn. Aim for compact code. A later task will direct the separate camera paths.

## Three locations

Create product/js/districts.js, integrate with short edits in product/js/main.js. Keep the original scene, registerLandmark, the landmarks object, the atmosphere and the first frame setup. Add the local landscapes to scene independently of the landmark roots. The group named urban_base is the present city. Keep it for Guomao alone. Determine which groups are visible before every render using the ACTUAL tour.state.progress after tour.update. No duplicate callbacks, no re-creating anything during movement. At a location change rebake the sun shadow once after setting visibility. Ensure the very first frame is correct too.

| Displayed progress | Only visible landmark root | Visible setting |
| --- | --- | --- |
| 0 through just before .40 | forbidden_city | palace_setting |
| .40 through just before .69 | cbd | urban_base |
| .69 through just before .925 | olympic | park_setting |
| .925 through 1 | cbd, back at night | urban_base |

Visibility must work in both directions. Use the actual registered landmark roots' visible flag. The cbd and olympic roots are built in later modules. Skip absent roots and still switch the settings. Do not move the buildings, reparent the landmarks, delete their registrations or create any placeholder towers. Keep the original API and all query parameters intact. Never show the modern urban_base around the palace or the park. Sun, sky, fog and mountain layers remain visible. There will be a dedicated tour transition step later.

## Land beyond the walls

One compact ES module for the new scenery. Use rng, instanced, marblePavingTexture and makeCanvasTexture from geo_kit. Each instanced transform has x, y, z with optional sx sy sz scale, rx ry rz radians and color as THREE.Color. Batch all repeated props. No per-tree canvas textures or ambient point lights. Realistic contact and shadows.

* palace_setting. A broad low continuous surface at Y=0, muted moss and warm grey with subtle organic surface variation, extending to the horizon under the trees. Directly under the entire existing compound, a stone apron x ±53, Z=23 to 131 at y=.015, directly below the original pavers. An open approach path from the south on the ground plane. A shallow blue-green reflecting moat immediately OUTSIDE the east, west and north walls, with stone banks. Surround the palace with deep green cypress and deciduous tree belts of varying heights up to 8. Irregular clusters of soft, overlapping, elongated natural canopies with dark trunks. No cones or single bright green spheres.
* Beyond the belts, show receding layers of traditional low courtyard roofs in slate gray. Break the horizon to the north with a gently wooded rise around Z=-35 with a small single traditional pavilion at the crest. Flat landscape elsewhere. Keep all construction beyond the compound, primarily Z below 17, X beyond ±60 or Z beyond 136. Preserve an unobstructed view from the south. Never put trees or new props on the bridges or in the inner court. The wanted effect is a golden roof glowing against a dark pine canopy and distant subdued blue-gray hills.
* park_setting. An independent continuous muted green field at Y=0, light stone podium at y=.015 ONLY directly below the future venue plot X -132..-29, Z -106..-12, and low wooded belts OUTSIDE its boundaries, receding into haze. No trees or objects within 10 of the site, nor directly in front of the future Olympic camera between Z=-12 and Z=40. Aim for a tree-lined park rather than urban blocks. Reuse the tree generator from the palace. No palace walls in the Olympic park.

## Horizon

In js/atmosphere.js apply three small changes, leave the sky palette and lighting presets. The sun currently has a white core 100 pixels wide. Make its core a crisp round luminous disc 25–32 pixels across at 1280 width. Use a smooth threshold between cosines .99978 and .99988 with a warm pale gold color, a much weaker halo of about .23 at exponent 900 and .12 at 60 so the center stays distinct from the glow. Ensure no sun at night. The mountain silhouettes are clipped at the peaks and float like clouds. Keep the existing harmonic frequencies but reduce the vertical coefficient of their summed profile from .5 to .116, centered around .64. Avoid any clipping in the gradient texture. Keep the bases darker and continuous to the ground, with only a touch of aerial haze. Tone down the density of background city lights and silhouettes with atmospheric perspective in the distance. Keep the icons and camera code unchanged.

Use inspect_page at [0,.115] then [.25,.305]. Review the actual old city alone against the wooded horizon. Do not add the other landmarks. Give a brief final answer to trigger acceptance.
