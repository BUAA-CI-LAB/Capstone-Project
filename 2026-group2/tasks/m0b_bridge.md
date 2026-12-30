# Study 02 · Golden Water marble bridge

Create product/vendor/arch/bridge.js. Only named export bridge(w,length,rise), returning a reusable local Three.js r170 Object3D. Import from 'three'. First todo_write, list_dir product/vendor/arch. Write this one study using write_file. The gallery tests the component with no surroundings. After your write, inspect_page without arguments. Give a brief final answer after fixing any problems.

The imperial bridge has a single shallow stone arch, two rows of carved open balustrades and a softly aged warm grey marble surface. Use the reference size 5 wide in X, 15 long in Z and 2.30 center rise in Y. Build once and return a clone scaled by w/5, rise/2.3 and length/15 along X, Y and Z respectively. Reuse geometry and materials.

## Exact deck cross section

Use one stock BoxGeometry for the entire arch. Dimensions 5 × 1 × 15. Width and height segments 1 each, depth segments 20. This gives exactly the 21 Z stations in the table. The geometry is already oriented correctly. Leave X and Z unchanged. Only set Y of every existing vertex, then recompute vertex normals. The bridge is mirrored around its high point at Z=0. Use absolute distance from there, in steps of .75, to find the row in the half-profile below. Index 0 always means the HIGHEST elevation. Index 10 is ground. Vertices originally at positive Y take the Deck top height. Vertices originally at negative Y take the Underside height. At Z=0 these are 2.30 and 1.71 respectively, leaving the arch open below. The same 11 rows describe both halves. No custom faces or indices, no extrusion. The top itself is the walkway. No other mesh between the two railings, no separate underside, strips, plates, blocks, steps or supports.

| Distance from center | Deck top | Underside |
| ---: | ---: | ---: |
| 0 | 2.300 | 1.710 |
| .75 | 2.277 | 1.686 |
| 1.50 | 2.208 | 1.615 |
| 2.25 | 2.093 | 1.495 |
| 3.00 | 1.932 | 1.328 |
| 3.75 | 1.725 | 1.114 |
| 4.50 | 1.472 | .851 |
| 5.25 | 1.173 | .541 |
| 6.00 | .828 | .183 |
| 6.75 | .437 | 0 |
| 7.50 | 0 | 0 |

## Balustrades and stone

* At x = ±2.30, post stations from −6.75 to +6.75 in steps of 1.5. Use the exact table height of the deck at that station. Each .23 square post starts on the deck and rises 1.0 to a slightly wider capstone. Small turned finial on each cap. There are exactly ten posts per side, twenty in total. Each InstancedMesh of posts and caps needs room for all 20 instances.
* Two slender handrails .15 wide × .12 high follow the top arc .86 ABOVE the deck, between the outer posts. Shallow lower carved panel band .13 wide between .09 and .39 above the deck. Leave an open space under the handrail. Each uses the same BoxGeometry technique, length 13.5 and depth segments 18. Start the box at the correct width and thickness. Never scale a finished band. For each vertex keep the original Y and add the deck top height at that station plus the band's center offset. Mirror exactly on both sides. No loose ends.
* Use warm pale stone, grey shaded arch edge, fine veining, a few irregular slab joints and restrained mottling. A seamless seeded sRGB CanvasTexture for marble, low contrast, roughness .47. Visible detail even in bright light. Distinct tones on capstones, rails, shaded underside and deck. Avoid pure white. Cast & receive shadows. No lights. Target 1800–2400 tokens.
* The gallery checks center height, landing continuity, arch opening and exposed railings. The entire approach on each bank must stay clear. Preserve the table in all revisions.
