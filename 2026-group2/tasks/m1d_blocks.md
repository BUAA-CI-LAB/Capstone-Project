# M1d · Two missing neighborhoods

First todo_write. The palace has been completed and must remain intact. Only edit product/js/urban_base.js. Keep the buildings instanced and maintain the existing look. Three small, targeted corrections from the desktop browser preview. Use edit_file with literal short matches. Keep the other files intact.

## Sites

Read the first 28 lines and the building placement around 262–330. The PLOTS list and inPlot at the top of the file already define the three correct landmark plots. The additional three broad rectangles in the placement loop around line 300 are wrong. They have removed two entire districts east AND west of the imperial city. The large asphalt grids in the foreground are empty. Remove those three erroneous hardcoded rectangles entirely. Use only PLOTS as the list of landmark plots.

* Put back low surrounding neighborhoods in both x=64..136 and x=−136..−64, z=38..129. Use the existing lot generator with central setbacks, including some pairs of long low blocks. Let the height in these two areas stay around 3 to 6 units so the camera can see the palace and skyline. Retain the short trees and the clear area around (96,141). Keep all the other heights varied and maintain a dense skyline.
* The existing center checks miss buildings with overhanging footprints. In the real city 5 intersect the central boulevard, 2 intersect the CBD plot, 2 intrude into the Olympic plot. Once width, depth and rotation have been chosen, check the **entire rectangle**. All rotations are 0 or 90 degrees so use the width and depth directly or swap them. Omit any lot if its final X range crosses the central avenue interval [−4,4], or its final Z range crosses [1,23], or it touches any of the existing three PLOTS rectangles. Use a .25 clearance buffer. The placement of the other buildings must respect the grid streets too. Keep at least 1400 background buildings.
* The current O(N²) SAT loop checks 5,000 buildings against ALL predecessors during page load. Simplify. A 24 unit cell has a clear 19 by 19 interior. Fit every footprint INSIDE it. In the case of twin lots give each half a separate 8.5-wide by 18 deep buildable area, centered at X offsets ±5, oriented to fit. Then there can be no intercell overlaps and no need for SAT. Keep heights modest near each of the landmark plots.

## Evening

Read around lines 350–389 and the final onModeChange. Dusk should have some illuminated windows with the same scale as night. The current opening does not initialize the same material as explicit dusk. Call the existing handler during setup after the building, car and lamp meshes exist. Apply patchFacadeMat to the dusk material too. Maintain exactly the same UV transforms for glass and lights on all three modes. Cap the upper faces with the existing roof material across their full extent. In twilight, suggest scattered warm windows, more subdued than the palace, emissive intensity around .14. Night should have champagne and cool pearl windows at intensity about 1.2 preserving the detail of the dark glass between them. Check day has no lit rooms. Keep the streetlights.

Inspect [0,1] and [.25]. Check both sides of the palace. Other landmarks are under construction. Avoid edits to any other files. Reply briefly when complete.
