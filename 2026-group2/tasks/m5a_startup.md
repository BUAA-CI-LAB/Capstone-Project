# M5a · Time to first image

The real Chrome startup profile on desktop spends 3.6 seconds in the overlap predicate in product/js/urban_base.js, line 267. The next two pauses are shader compilation on first district entry. Only edit placement in urban_base.js and a shader warmup hook in main.js with a compact optional separate module. Start todo_write, then read only the code around placement and the startup order. Keep the exact random sequence and all existing building coordinates, hues, heights, streets, plot exclusions and registration. No change to rendering settings, camera keys, density or timing diagnostics.

## Avoid checking distant blocks

* Use spatial buckets for placed footprints. Every earlier building whose center could overlap the candidate is in the candidate's cell or one of its eight neighbors. GRID is 24, all sides are at most 16, and rotations are multiples of 90 degrees. Use the actual center coordinates divided by GRID with mathematical floor including at negative coordinates. Keep bucket keys unambiguous even near zero and at the outer edges. Don't scan all placed buildings.
* Keep the existing narrow-phase rectangle test on just the nearby candidates. A block must be registered only when it was actually accepted, at the old insertion point. Preserve every other decision and seeded random draw. Remove the obsolete linear scan. The verifier fingerprints the actual instance transforms, then checks the streets, lighting and counts.

## Preserve the outgoing shot on chapter clicks

* M5 already fixed the camera order on a snap. Keep tour.js unchanged. All seven desktop click transitions now capture the correct outgoing frame. Preserve the immediate update in setView, the normal direct URL snap and the timed dissolve. No additional renders or changes to the visible scene for warmup.

## First visit to each location

I observed a real pause of 2.78 seconds and 16 new shader programs on the first cut into the CBD, and 2.16 seconds with 16 additional programs on the first visit to the park. Return visits are smooth. Aim for a smooth first tour as well. The time must stay real and the presentation must remain responsive.

* In the background, just AFTER the visible first frame, warm the two other locations in likely order of travel with the existing renderer's Three.js compileAsync. Do not wait for completion to make the first frame or controls available. Use the browser's parallel shader compilation extension when available. No second WebGL context, no extra draw to the screen, no changing live visibility during an async wait. Avoid compiling hidden geometry with a different lighting configuration.
* In r170 compile gathers lights with traverseVisible and prepares materials with traverse. Shaders depend on the point light count of each location. One approach is a temporary detached scene per location, used ONLY for compiling. Retain the real scene's fog and environment. It needs the three global lights, the location's lights, and only that location's meshes and its setting. Use a temporary list of existing root references for this traversal. Never call add on a live root in another scene as it changes the parent. If any root must briefly be made visible for compilation, restore its flag in the same synchronous block before yielding to the browser. Avoid duplicate lights. Do not dispose of shared resources.
* Preserve automatic day/night, selected mode, current frame, scroll, the timed overlays and initial direct URL. Never compile every frame. Keep using normal rendering if the extension isn't present. Avoid any large synchronous pause. Avoid touching the current district's content.
* Inspect [0,.55] and [.82,1] to ensure the architecture and transitions look unchanged. Finish briefly so that verification runs.
