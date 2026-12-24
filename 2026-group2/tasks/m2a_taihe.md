# M2a · Hall of Supreme Harmony

Only the principal Taihe Hall and its ceremonial marble terrace at this stage. A near view of the double eaves must be a complete architectural portrait even before the rest of the district is built.

Start todo_write. Read product/js/main.js to understand district registration. The specifications here are complete. Do not read vendor sources. Three.js r170, 'arch_sdk' exports roof(w,d,h) with a centered ground-level eave and rise h to the main ridge. It includes the tiled surface, upturned corners, ridge and ornaments. Use it. One file per response, aim for 1500–2600 tokens per file. Prefer small edit_file patches. No placeholders.

## Massing

Create product/js/landmarks/forbidden_city.js exporting buildForbiddenCity. Register a real THREE.Group named forbidden_city in the scene and window.__landmarks.forbidden_city. Its child group named taihe_hall must contain the entire building including terrace and all stairs at world center (0,0,60), +Z south front, Y up. Its base on ground y=0. Use separate modules for stonework and timber architecture to keep each write short. Do not include the perimeter, gate or river yet.

Preserve the authentic low broad silhouette. 11 front bays and 5 side bays. The width between outer posts is 38, the depth 21.8. The triple white marble terrace rises to 5.1, lower eave height 11.5, upper eave around 14.8, main ridge height around 21.6 and finial tips a little higher. The lower roof 44×26 serves as a short flaring apron around a solid recessed second storey. Upper roof 39×22.4, tall concave sweep. The two roof skirts must look separated by a visible decorated horizontal band in the near view. Hide the lower roof peak and its ornaments fully INSIDE the upper body. No crossing poles. The walls extend up behind each roof skirt. Dark soffits under the eaves, no daylight slits or floating hats.

## Carved stone

The existing ../geo_kit.js exports rng(seed), marblePavingTexture(seed,size), makeCanvasTexture(size,painter,options) calling painter with the 2D context and square size, and instanced(geometry,material,transforms). Each transform supplies x y z position, optional rx ry rz in radians, optional sx sy sz for scale and optional color as a THREE.Color. This returns one InstancedMesh with shadows enabled. Reuse for repeated details. The returned SDK roof groups share the tile material. Clone that material before tinting a single building.

* Three successively smaller Sumeru platforms 55×35×1.8, 50×31.5×1.7 and 45×28×1.6, with inset warm grey courses, carved shadow bands, ivory upper lip, aged marble paving and stone joints. No solid glowing white plastic.
* Repeated marble balustrades on all tiers with individually spaced low carved stone relief panels, thinner rails, square watch posts and round finials. Interrupt them precisely for stairs. Tiny sculptural water spouts under the outer cornices.
* Three sets of broad south staircases in the center and to either side. Run individual shallow steps fully from pavement to top, align landings and guardrails. An inclined carved imperial ramp divides the central flight between its left and right steps. Sculpt raised curbs and relief or inlaid carved cloud motifs. No rails through steps, unsupported slabs, flickering planes or steps buried in plinths. A few small bronze ritual vessels on the terrace establish scale.

## Painted timber

Use roof dimensions (44,26,4.2) at y=11.5 and (39,22.4,6.8) at y=14.8. The high part of the lower roof fits fully inside the upper roof cavity. A recessed upper drum, about 33.6 wide and 17.4 deep, rises from inside the lower skirt to just above the upper eave. Its exposed south face between the roofs should show two stepped ribbons of richly painted brackets. Set the blue plaque and its gold 太和殿 characters in front of that band, around y=13.45. The lower colonnade stays in shade. Keep daylight visible between round columns, the wall backing and the darker relief of the eaves. A few small rising gold guardian silhouettes at the roof tips are enough at this scale.

* Twelve round vermilion columns spanning eleven bays, six along each side including shared corners, with carved plinths. Recessed wall behind the colonnade so light catches post silhouettes. Alternate closed crimson panel doors and lattice windows. Dark recesses, elaborate gold-flecked rhombus lattice, decorative dark brass door bases and thin highlights in high-resolution procedural maps. Solid red end walls. No blank gold panels.
* Teal, lapis, gilding and turquoise painted beam bands at both cornices. Imbricated rows of stepped dougong bracket arms under both roof eaves directly above the posts. Recessed red upper drum. Central dark lapis plaque with a narrow gold frame and Chinese gold calligraphy 太和殿, just beneath the upper eave. Fine details proportionate to the building. Use varied roughness and subdued weathering to break the perfection of solids.
* Keep the actual roof texture and hip edges clearly visible. Ground the terrace, sconces and architectural cornice lighting with restrained warm illumination, no neon or harsh hotspots. Use material emission for most light, respond to day/dusk/night. No more than one non-shadow accent light for this building. Reuse stone/timber textures, geometries and materials. Batch by material, instance repetitive objects. Try to keep the whole building below 140 draws.

## Check

Run inspect_page positions [.25,.305] to see the oblique portrait and axial close-up. Then view forbidden_city in day. Judge just the hall, stairs, marble terraces, roof and eave details. Surrounding courts are added next. The whole hall including finials should fit at .25, with clear sky behind the main roof, base visible, no foreground obstructions. Full frontal close-up at .305 can crop extremities but not the main ridge. Correct defects, then finish briefly for automatic acceptance.
