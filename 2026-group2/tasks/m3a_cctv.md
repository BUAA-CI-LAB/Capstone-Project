# M3a · The three-dimensional CCTV loop

Assemble the CCTV Headquarters in isolation, viewed from the southeast. Start todo_write, read the registration in product/js/main.js. Create product/js/landmarks/cbd.js plus a compact cctv.js builder. Register the district as cbd, with the actual group in window.__landmarks.cbd. Name the entire loop group cctv_hq. Other towers, street life and the interchange follow later.

Mirror the calling convention of buildForbiddenCity. The existing main.js supplies scene, registerLandmark and atmosphere in that order before loop starts. Leave that registration intact and add yours alongside it. Call the registrar with the district id, the actual group and an optional update callback. The registrar adds the group to the scene. The SDK prism returns a Mesh with an ARRAY of materials, including a shared glass material with an emissiveMap. Retain the steel cap color and adjust intensity only on the glass, dim in daylight and brighter after sunset. Call the lighting adjustment at setup too.

The [OMA design](https://www.oma.com/projects/cctv-headquarters) cantilevers 75 m. The [two legs are unequal](https://www.istructe.org/structural-awards/projects/2013/china-central-television-new-headquarters/), 234 m and 194 m high. The closed circuit steps out in depth and sideways. The near shaft rises on the left to continue to the right above a very large opening of sky. A folded vertical return of the cantilever heads back to the upper right leg. The lower podium connects the feet on the opposite side.

## Four pieces of a single silver loop

Set the local origin of the assembly at world (55,0,-31), +Z towards the camera. Use ONLY prism(lower,upper,spacing,seed) from arch_sdk for the two slanted legs and the cantilever. It returns a ready-to-use closed Object3D including sharp corners, silvery reflective curtain walls, metal caps, dark underside, window lights and a graphite diagrid. Use the same seed on all four. No hand-designed vertices, struts, new facade maps or duplicate beams.

Each row below supplies the local lower and upper sections, then the diagrid pitch. Each section consists of minX, maxX, minZ, maxZ and elevation. The last entry can be a single number or four corner heights in NW, NE, SE, SW order. NW is (minX,minZ). Use exactly these joined dimensions, measured in design units. No extra scaling or rotations.

| Volume | Lower section | Upper section | Pitch |
| --- | --- | --- | ---: |
| West leg | [-16.5,-5.5,3.7,13.7,0] | [-13.3,-2.3,0.5,10.5,32] | 5.4 |
| East leg | [6.5,16.5,-14.2,-4.2,0] | [3.3,13.3,-11,-1,32] | 5.4 |
| Front overhang | [-13.3,13.3,0.5,10.5,32] | [-11.8,12.3,-0.5,9.5,[47,44,44,47]] | 3.5 |
| Folded return | [3.3,13.3,-11,0.5,32] | [2.3,12.3,-10,-0.5,[40.245,39,44,45.245]] | 3.5 |

## Forecourt and night

The desktop location switch is live. Two small context fixes in js/urban_base.js matter for this shot. The first PLOTS array still reserves two empty grey rectangles for the former palace and park. They are completely separate locations now. Keep only the CBD plot (38..136, -66..21) in that one array so the ordinary low blocks and streets fill the other two voids. Keep LOWZONES. At building placement, near the final height caps around line 325, keep the background skyline low in the sightline through the CCTV opening. Limit final heights behind the loop to 9 units in X -12 to 76, Z -245 to -66. Preserve the current street clearance, current rooftops and road markings. Do not change other districts.

Connect the feet with an L-shaped podium no taller than 5 on the rear and west edges, garden roofs and a recessed entrance. A shaded plaza and a few planted terraces establish scale. Keep a clear central void from y=6 to 31. Glazed apertures and a few warm lamps may catch the underside, enough to show depth. Avoid oversaturated neon and glowing outlines. Use existing atmosphere hooks.

One file per response. Inspect positions [.48,.55], then .48 in day. Check uninterrupted sky through the angled legs, silhouette, diagrid, lighting, camera framing and joins. Keep the surrounding plot free for the later district. Resolve defects and finish briefly for automatic acceptance.
