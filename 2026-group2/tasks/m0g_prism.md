# Study 07 · Glazed slanted volume

## Existing file repair

If prism.js exists, keep the verified geometry, corner heights and UVs intact. Start todo_write and read_file prism.js. Use edit_file for these two repairs only. Reusing a pitch and seed throws a ReferenceError. The cache read has a misspelled variable name. Also only one diagonal family is visible. Remove manual clipping and the conditional skip. The canvas clips automatically. For BOTH slopes use the full horizontal range from X=0 to X=canvas width every time. Preserve the existing intercept range and graphite and silver strokes. Run inspect_page again, check the second instance and both measured diagonal contrasts, finish briefly.

Create only product/vendor/arch/prism.js. One named export prism(lower,upper,spacing=5,seed=1) returns a single closed Mesh. Import 'three' and the named export glass from './glass.js'. First todo_write, list_dir product/vendor/arch, write_file once, then inspect_page without arguments. Aim for 1200 to 1600 tokens. Correct defects by edit_file and finish briefly.

## Stock closed box, no new faces

Use ONE unsegmented stock BoxGeometry. The built-in 24 positions and UVs already have the correct orientation. **Never hardcode the vertex order, signs or indices.** Read original X, Y, Z from the position attribute at each vertex BEFORE modifying it, and original U from the UV attribute. Modify those two attributes in place. Preserve every existing triangle, index, winding and face group. Recompute vertex normals at the end.

1. Select either the lower or upper section based on the original sign of Y. Negative is lower, positive is upper.
2. Each section is [minX, maxX, minZ, maxZ, elevation]. Use that section's own bounds for this vertex. The two sections may have different widths and depths. Negative original X selects minX, otherwise maxX. Negative original Z selects minZ, otherwise maxZ. No offsets, no recentering.
3. Elevation is either a single number or four heights ordered NW, NE, SE, SW. NW means minX minZ, SE means maxX maxZ. A horizontal upper section and a lower section above the ground are valid too.
4. Retain the original horizontal U from BoxGeometry, scaled to one repeat per 24 units of wall width. A side with X normal has width along Z. A side with Z normal has width along X. Vertical V is absolute elevation divided by 48. Use the same UVs for the glass and the lights. A smudged wall means U is constant.
5. Use the six stock material slots. Slots 2 and 3 are sealed charcoal steel roof and underside. All four other slots share the glazed material. Cast and receive shadows.

Read the original signs and **directly choose** one of these four corner heights. No index arithmetic. Never compare a transformed coordinate against a section bound. For instance, the selected minimum X is always EQUAL to the minimum, never smaller.

| Original X | Original Z | Corner | Height in array | Gallery top |
| --- | --- | --- | --- | --- |
| negative | negative | NW | first | 35 |
| positive | negative | NE | second | 32 |
| positive | positive | SE | third | 32 |
| negative | positive | SW | fourth | 35 |

For the wall width read the X **normal**, whose magnitude is one for the two east-west facing walls and zero elsewhere. The magnitude of a vertex X position is always 0.5 and cannot identify the wall.

## Bake the graphite diagrid onto the glass itself

One cached material per seed and pitch. Start from glass(46,54,seed) which creates an sRGB glass map and separate office light emissiveMap. Enable horizontal RepeatWrapping on BOTH textures. Make the walls slightly paler silvery slate for the CCTV facade. Avoid pure black faces.

The diffuse map's image is already a 1024×2048 canvas with fine glass detail. Draw two crossing families of diagonal graphite lines **directly on this existing canvas**. It measures 24 by 48 world units, with a uniform 42.67 pixels per unit. Space parallel lines about spacing units apart horizontally, so a pitch of 5 gives five diamonds across the texture. Use ±45 degree slants, moderate near-black strokes about 6 pixels thick with a narrow lighter silver edge. Fill the entire canvas including its top and bottom corners. Both families need intercepts spanning from minus the canvas width to a full canvas width beyond its height. Leave office lights intact. Flag the map for upload. This is the only diagrid needed. No overlays, second mesh, custom triangles, transparency, fake reflections or separate beam objects.

The gallery tests a leaning sloped volume from [-7,7,-5,5,0] to [-2,12,-7,3,[35,32,32,35]], plus a tapering elevated cantilever. Inspect the sealed top, all four glazed walls, measured taper and diamond pattern. No ground, surroundings or lights.
