# M5i · A flight over the palace

Complete the scroll-driven shape change requirement in WebGL itself. Add one restrained natural detail to the opening of the Beijing desktop tour. Build a small flock of swifts crossing the open sky above the historic roofs, the wings visibly changing shape with the scroll. Architecture is the subject. Preserve every existing SDK call, setting boundary, tour key, free-view control, warmup, lighting and UI. Use only a new compact product/js/swifts.js and small edits in product/js/districts.js. Start todo_write. Read the last part of districts.js. No extra dependencies.

## Physical silhouettes

* Place a group named palace_swifts under the existing palace_setting. Give it seven individual small Mesh birds sharing one three-dimensional BufferGeometry and a matte double-sided material in a smoky warm slate, dark enough to read on the peach sky. No shadows, sprite planes, text, particles or new lights. The birds should read as distant curved scythes, not thick gamelike planes. Each silhouette has a slim tapered body, small swept fork at the tail, a short head and two long curved wings, subtly arched and narrowing to needle points. Let one wing dip as the other rises with slight changes of bank. Actual mesh surfaces with depth and a few sections along each wing, no straight chevrons. Aim for wingspans of 1.1 to 1.65 world units and body lengths around .47. A few hundred triangles in total suffice.
* Animate the SHAPE of the wings as the viewer scrolls using a genuine Three.js position morph target from an extended, slightly raised glide to a swept lower wing beat. Give each Mesh its own varying morphTargetInfluences. Use several smooth beats along the path, varying phase across birds. Keep the center, head and tail attached through each beat. Use enough displacement at the tips to see the transformation even in a small silhouette.
* Treat the entire flight as scroll-driven slow motion. Pose, track, bank and morph depend only on displayed eased global progress, so reversing the wheel retraces the same movement and a still frame is a photograph. No Math.random, wall clock, extra loops, camera attachment or per-frame geometry creation. Reuse scratch objects. The existing createDistricts.apply receives that progress every frame. Keep apply cheap at rest. Suppress the flock in night light and once it has flown past by .31. It must never enter another district.

## Choreography

A camera projection study gives these center points for one continuous gliding arc. Interpolate smoothly, honoring the actual progress values (including unequally spaced samples). Put the flock in the world. Face along its flight, changing bank gently. Spread it out in a natural asymmetrical loose arc, approximately 13 units from leftmost bird to rightmost and 3.5 to 4 units from lowest to highest. Keep close pairs and wider gaps, slight depth changes, at least two wing lengths between neighbors and slightly different glide and turn phases.

| Progress | X | Y | Z |
| --- | --- | --- | --- |
| 0 | -23.4 | 25.2 | 89.6 |
| .056 | -22.7 | 31.7 | 84.2 |
| .115 | 1.2 | 35.8 | 63.2 |
| .177 | 20.9 | 26.9 | 57 |
| .217 | 26.9 | 25.9 | 49.7 |
| .25 | 30.4 | 24.4 | 40.4 |
| .305 | 62.7 | 27 | 37.4 |

At 1280 by 720 the flock should start in the empty sky left of the sun about (215,158). The camera tilts down and lets it go offscreen around .115, then it reappears above the roofs at the right around (1060,128) at .25 and leaves the frame before the plaque close-up. No huge or solid black silhouettes. Keep them easily discernible at around 10 to 24 pixels across each, with taper to the tips, no collisions, readable contrast and all major architecture still fully legible.

Use inspect_page for real views at [0,.25] and [.056,.217] in dusk. Check the skyline and material, then finish promptly for numerical verification. No changes in other files.
