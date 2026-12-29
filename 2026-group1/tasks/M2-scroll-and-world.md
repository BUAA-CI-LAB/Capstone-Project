# M2 narrow integration edit

The current model-authored file already calculates outward mesh direction, offsets real meshes and contains a readback loop. Make a short integration repair rather than redesigning it.

1. Assign gltf.scene to the existing outer model variable. The inner const model currently shadows it, so both the coordinate readback and camera fit are skipped. Once the model is added, run resize before setting ready so initial mobile framing uses the existing horizontal and vertical FOV logic.
2. Replace the URL initialization block. Take p from the existing URLSearchParams, parse a finite numeric progress, clamp [0,1] and immediately scroll the actual document to the corresponding range with window.scrollTo. Have updateScroll derive progress every time from actual scrollY. Remove the initializedFromUrl latch because it prevents manual scroll. p=1 must load expanded, then scroll anywhere normally.
3. Replace the touchstart handler that calls preventDefault. Allow native vertical touch scroll on the canvas using touch-action: pan-y. Keep pointer rotation.

Use brief, unique exact anchors. Return the JSON edits object only. Keep existing mesh data, DOM and assets. No other changes.