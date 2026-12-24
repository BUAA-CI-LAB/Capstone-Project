# Study 06 · Water Cube

Create only product/vendor/arch/membrane.js. Only named export membrane() returns a Three.js r170 MeshStandardMaterial. Import from 'three'. The gallery supplies lights and a square 144 by 144 segment plane. First todo_write and list_dir product/vendor/arch. Then write_file once, inspect_page without arguments, fix defects and finish briefly. Aim for 1700 tokens. No geometry, lights or HTML. No external imports.

## A single entire panel

Nine by nine large, organically varied, shared-edge Voronoi cushions fill one 1024×1024 pixel canvas. The whole square is a SINGLE panel. No tiling, no wraparound, no modulo, no cell offsets and no clipping beyond this rectangle.

* Generate 81 sites in pixel coordinates. One site in every grid square, with a seeded jitter of up to ±39 pixels per axis from each center. Keep them fixed throughout painting.
* At each site A start the polygon as the FULL CANVAS rectangle (0,0), (1024,0), (1024,1024), (0,1024). Clip against **all 80 other sites** in pixel coordinates. No neighborhood logic. Use Sutherland–Hodgman clipping to retain the points closer to A.
* The bisector goes through the **midpoint of A and B**. The signed value of a point P is its squared distance to A minus its squared distance to B. Keep nonpositive values. Interpolate an edge whose values have opposite signs at the zero of this linear function. Numeric check for sites (100,50) and (300,50) gives zero at x=200, never at the first site. The result has exactly 81 nonempty polygons.
* Populate material.userData.seams with one flat array [x1,y1,x2,y2] per polygon edge. Coordinates normalized by 1024, canvas axes. About 450 edges counting both copies of shared edges.

## Light through an inflated blue skin

Use an opaque sky blue sRGB canvas texture for both map and emissiveMap. Paint the full polygon with an off-center radial gradient from a bright glacier blue upper left highlight through luminous azure to a recessed cobalt blue edge. Vary center color subtly per cushion. Add a delicate curved reflected sky arc near the upper edge and a soft shadow along the inner perimeter. Fine pearl shared seams. No black lines, cartoon spots, blank spaces or confetti. Sky and ice hues such as #8dd9f9, #2da5db, #1769b6. Aim for glossy highlights and beautiful luminous blue in BOTH daylight and dusk. Cool pale emitted light around .48 intensity.

Use a second grayscale canvas for broad raised bulges fading to black at the seams. Use as both displacementMap with displacementScale .17 and bumpMap for real reflections. No color space conversion on the height canvas. Linear mipmaps and anisotropy. No per-pixel loops. Cache the maps. Inspect the live gallery, repair the actual drawing and finish after clean geometry and a good visual review.
