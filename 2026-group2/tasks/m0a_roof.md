# Study 01 · Golden glazed roof

Create only product/vendor/arch/roof.js. Single named export roof(w,d,h) returns a Group. Import local Three.js r170 from 'three'. First todo_write, list_dir product/vendor, then write_file once. The visual gallery takes care of rendering. After your write, inspect_page with no arguments.

Use the built-in PlaneGeometry primitive for ALL four slopes. It already provides a complete indexed mesh, correct winding, coordinates and UVs. Deform those vertices. NO custom triangle indices, no hand-built grids, no wrapping or stitching, no cross product. The traditional wudian roof has two trapezoid slopes and two triangular ends. Make just two templates (front, right), each cloned and rotated half a turn around Y to make the opposite face.

## Exact template coordinates measured on a 35 × 21 × 6 roof

Each template is a PlaneGeometry of width 2, height 1, 32 width segments and 10 height segments. Its original x goes from -1 to +1 in every row. Keep it as the horizontal parameter. Each row contains 33 vertices. Rows are in the file order below, top down. The first is at the ridge. The last is at the eaves.

| Half width | Half depth | Middle Y | End Y |
| ---: | ---: | ---: | ---: |
| 7.875 | 0 | 6 | 6 |
| 8.8375 | 1.05 | 5.12 | 5.12 |
| 9.80 | 2.10 | 4.30 | 4.31 |
| 10.7625 | 3.15 | 3.54 | 3.56 |
| 11.725 | 4.20 | 2.84 | 2.88 |
| 12.6875 | 5.25 | 2.21 | 2.27 |
| 13.65 | 6.30 | 1.64 | 1.74 |
| 14.6125 | 7.35 | 1.13 | 1.31 |
| 15.575 | 8.40 | .68 | .99 |
| 16.5375 | 9.45 | .30 | .85 |
| 17.5 | 10.5 | 0 | .88 |

* Front sheet. On each row the leftmost xyz is (negative half width, End Y, half depth). Middle is (0, Middle Y, half depth). Rightmost is (half width, End Y, half depth). Z is always that row's half depth. X is the original horizontal parameter times that row's half width.
* Right sheet. Each row has constant X equal to that row's half width. Z goes from positive half depth at left through zero to negative half depth at right. The first row collapses to a point. Both sheets share the identical end heights.
* Y between center and ends of every row is a fourth-power interpolation of Middle Y to End Y by distance from the center. The lift is already in this table. Keep V between 0 and 1 from the original UV attribute. Recompute smooth normals at the end. DoubleSide.
* Each eave fascia is a curved teal band .30 deep. Use a PlaneGeometry with 32 width segments and only one height segment. Copy its top row directly from the deformed tile sheet's last 33 positions, starting at vertex 330, INCLUDING their raised heights. Copy the same positions .30 lower on its second row. This must sweep from .88 at the first vertex to 0 at midpoint to .88 at the last.
* Both templates are already in their correct final positions. Attach the appropriate fascia to each. Assemble exactly the following four faces using Y rotations. Front template 0 degrees, front copy 180 degrees, right template 0 degrees, right copy 180 degrees. A quarter turn is incorrect because the right template already faces +X. No offset, no other rotation.
* Gold ochre sRGB CanvasTexture with 110 fine rounded barrel ribs across one canvas, 30 narrow horizontal courses, subtle seeded patina, mipmaps, anisotropy. Map this entire texture ONCE across the full 35 units. U is .0 / .5 / 1 at front X -17.5 / 0 / 17.5 respectively, and .2 / .5 / .8 at right Z 10.5 / 0 / -10.5. Warm glossy MeshStandardMaterial, white base color to preserve texture.
* The short continuous ridge has length 15.75 along X, .45 high, .44 deep, centered at (0,6.18,0). Small raised curved ceramic finials at X ±7.875. Each of four curved golden hip ridges uses a CatmullRomCurve3 through ALL ELEVEN table corners, starting from the main ridge and ending at the corner of the eave. For each of the four XZ sign pairs take every table row in order, X signed half width, Y End Y and Z signed half depth. Follow that path with a tube of radius .12. Straight segments between only two endpoints float above the slope and fail the tests. No loose rods or beads. Never add lights. Cast and receive shadows.
* Build the entire reference roof once. Return a clone with group scale of width/35, rise/6 and depth/21 on the respective X, Y, Z axes. The gallery checks a wide flat apron and small pavilions too. Reuse geometry and materials. Keep the code short, under 2900 tokens.

Review gallery geometry_errors and visual feedback, refine via edit_file, check again. Finish with a brief reply when clean.
