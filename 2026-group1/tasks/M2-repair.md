# M2 repair

The previous model output only disabled OrbitControls zoom. The browser measured zero displaced meshes in both viewports, missing progress, and failed real scroll/restore. Keep its stable rendering and fix the behavior.

- Allow vertical document scrolling. The existing CSS hides overflow and restricts the app to one viewport; make the scrollable track several viewport heights while leaving the WebGL canvas fixed. Avoid a long standalone article. Show a small live progress indicator and honest instruction text.
- ?p=0 and ?p=1 must locate the actual scroll position after startup. Clamp to [0,1]; invalid input starts at 0. Use scroll to compute progress on every change. Scrolling or script-based document scrolling must work in both directions.
- Record each distinct mesh and immutable local position before moving anything. Use a continuous scalar from scroll progress to offset each mesh along its lateral direction or toward the headband. At zero, restore the exact initial transforms. Keep all 41 meshes and update the public parts positions from their actual world positions. Expose numeric window.__site.progress and preserve ready/errors/parts.
- Fit the camera to the expanded width and the horizontal field of view on mobile. Keep the title distinct from the main model at 390px. Retain pointer drag for rotation and disable zoom-on-wheel.
- Return exact edits. All files can be edited, with JS/CSS changes kept small. No new dependency.
