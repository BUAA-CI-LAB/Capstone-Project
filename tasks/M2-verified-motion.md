# M2 browser-proven repair

Edit only main.js. Return one JSON edits object. Both browsers load 41 meshes with no JS errors. Real scrolling reached 100%, but the browser readback had 0 moving meshes, and fresh URL ?p=1 stayed at 0. Fix these concrete issues.

1. During traversal, store a reference to each entry pushed into parts as well as the Mesh and original local position. Derive an outward direction from the initial mesh position relative to the assembled bounding-box center, with a deterministic fallback for zero length. Model coordinates are millimeters, spanning about 200 mm. Full motion needs tens of millimeters and different outward directions.
2. In updateScroll, update ALL real mesh local positions based on their originals and progress. Update world matrices once and read the world positions of the moved meshes into their matching parts entries. Restore originals exactly at progress zero. Do not fake the readback.
3. After scene.add(model) and before ready, initialize the actual scroll position from a finite, clamped URL search parameter p (including 1) with no animation. Call updateScroll after initializing and retain normal real scroll handling. Avoid resetting user scroll on resize.
4. Frame the geometry in narrow widths using the horizontal and vertical FOV and allow space for the explosion. Preserve drag and resize behavior. Allow normal mobile vertical scrolling even if the touch starts on the canvas.

Use short unique anchors, keep the existing DOM, local assets and 41-mesh contract.