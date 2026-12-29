# M2 motion only

The previous model's completed edits already created scroll-track HTML, scrollable CSS and a progress bar. Only edit main.js. Keep the existing renderer and HTML. Use at most four short exact edits. Never reprint the whole file.

- Use scrollY divided by the document scroll range, clamp to zero through one. Initialize the actual scroll position from ?p=, including p=1. Publish numeric window.__site.progress.
- Cache each mesh's starting local position and its direction when loading the GLB. On scroll, offset the live meshes with a continuous, reversible displacement. Keep 41 entries in window.__site.parts; update each position from the actual transformed mesh. At p=0 the original positions must be restored exactly.
- Update the existing progress bar value and label. Trigger on scroll, load and resize as needed. Wheel should move the document and dragging still rotates. No new dependencies. Keep changes compact and return exact JSON edits.
