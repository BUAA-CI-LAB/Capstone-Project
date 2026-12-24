# M5f · Desktop exhibition finish

A last pass on desktop presentation only. Keep the architecture, SDK, camera choreography, pointer parallax, lighting presets, shader warmup, shot dissolves and measured timing intact. Start todo_write and inspect only product/index.html, css/style.css and js/ui.js. You can add a small boot module, and a light reset method alongside setMode in main.js. Use edit_file on existing sources. Avoid duplicate or unused implementations.

## First paint

* In real Chrome the first visible paint can take seconds. The current veil only gets created after all the expensive work. Move that same veil and initial gold eave outline into static HTML outside ui-root. Show the title 京华漫游 on a deep inky background straight away. Give the thin outline a quiet CSS shimmer or reveal while the real scene prepares. No loading percentages or fake times. Give the browser time to paint before starting heavy work. A tiny ES module entry may wait for two browser animation frames and then dynamically import the existing main module. Keep exactly one external module entry, local ES modules, no top-level await, no new dependencies. It must work through the existing ES2020 esbuild packaging.
* Keep the current successful removal of this one veil on the first real frame. Avoid duplicate IDs. The remaining controls should be fully visible and operable when ready. Use 京华漫游 in the browser title too. Preserve zero external network requests.

## Legibility in daylight

* Use modest, tasteful changes to retain this full-bleed scene. The old lower left shadow is centered too low to reach the captions. On light skies at .115 and .655 small text is pale against pale. Place a soft elliptic ink wash centered on the actual lower-left text group, taper smoothly to transparent without a visible edge. It should stay clear of the middle third and fade away entirely during immersion. Give the top controls a stronger dark-to-clear gradient at y=35 and a subtle text shadow. Increase contrast for secondary controls and English eyebrow text. Use a warm pale gold selected accent which is legible on a bright sky. Keep the existing serif Chinese titles, cream color, small gold details and understated typography. No frosted cards, large boxes or extra panels.
* Keep the labels for light, orbit, play and immersion readable on 1024 by 720 as well. Compress unnecessary horizontal gaps and tracking on narrow desktop, maintaining a single row and centered navigation. Buttons should be comfortably clickable, at least 28px high. Keep a visible focus treatment. Prevent overlapping captions at chapter changes by staggering opacity of incoming and outgoing text. The new text must be fully visible in 440ms. Keep a short, subtle upward ease, honor reduced motion.
* The old text wraps a lone one or two characters onto a 3rd line. Use these exact two lines per chapter, with deliberate line breaks. Fit them down to 1024 by 720 (wide enough for 18 Chinese characters at 15px). Keep the existing chapter titles, wordmark, numbers, essays in Chinese, English eyebrows and chapter IDs.

| Chapter | First line | Second line |
| --- | --- | --- |
| overview | 从紫禁城出发，穿过国贸的暮色， | 再到中轴北端，看奥林匹克公园入夜。 |
| forbidden_city | 沿中轴越过金水桥，抬头看太和殿。 | 两重琉璃檐在朱墙上方舒展。 |
| cbd | 高 528 米的中国尊在腰部收窄。 | 西侧，央视总部的双塔在空中相接。 |
| olympic | 鸟巢和水立方隔着中轴东西相望。 | 钢梁在屋顶交错，水面映着蓝色气枕。 |
| night | 车灯沿东三环划出弧线。 | 夜幕下，写字楼的灯一盏盏亮起。 |

## A more recognizable morph and precise controls

* The wordmark's fine stroke is currently clipped at x=4 and x=3 at the two skyline stops. Make the scroll-driven shape transformation an intentional, legible signature. Size the emblem about 58 by 32. Use the same 17 carefully plotted points per key, with the same endpoints x=-10 and x=10 throughout, one continuous warm-gold line with delicate round joins. From the graceful upturned roof, grow two stepped palace eaves at .25, then verticals with an offset cantilever, a tall slender central spire and a lower stepped tower at .55, sweep down into the bird's nest saddle with a visible dip at .82, and rise into a different layered night skyline at 1. Interpolate all points with smooth easing both ways and keep every vertex in the viewBox. The mark should be clearly visible even on a small desktop. No NaN. Keep the same SVG id city-mark and actual reversible stroke.
* At present the little gold point is displaced from its projected roof by half a label width. Center the visible dot itself on the projected anchor inside a 28 pixel clickable circle. Position the short text to one side independently. Supply a fine halo or keyline so it remains visible on white roofs. On hover or focus, reveal the label over a compact ink shadow. Keep tags out of the header, captions and bottom controls. Suppress offscreen pins and keep hidden ones out of the tab order. Maintain all five current click destinations. Make the 恢复界面 control keyboard operable with visible focus and keep Escape.
* Give the light selector a discreet 随行 control that restores automatic light after a manual selection. The existing three buttons must keep their values and explicit mode lock. Restoring automatic mode should unlock the existing dusk and night transition and immediately follow the current location. The initial state still follows the tour except for explicit mode URLs. Preserve the pause and replay fixes. Keep the small bottom right play control discoverable in all desktop sizes. Keep the current three Chinese labels.
* Inspect [0,.115], [.55,.655], [.82,1]. Check the layout, heading and crest, city visibility, then finish briefly for independent verification.
