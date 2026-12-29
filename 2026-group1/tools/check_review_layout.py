"""Browser acceptance for the review screenshot's occlusion and camera issues."""
import base64
import math
import time


LAYOUT = """(() => {
    const rect = selector => {
        const e = document.querySelector(selector);
        if (!e?.getClientRects().length) return null;
        const r = e.getBoundingClientRect();
        return [r.left, r.top, r.right, r.bottom];
    };
    return {stage: rect('canvas'), title: rect('.hero'), nav: rect('#part-nav'),
        strip: rect('#part-strip'), detail: rect('#part-detail'), footer: rect('.foot'), dock: rect('.part-dock'),
        legendVisible: Boolean(rect('.legend')), active: window.__site.selectedPart};
})()"""


def intersects(first, second):
    l, t, r, b = first
    x, y, u, v = second
    return min(r, u) - max(l, x) > 1 and min(b, v) - max(t, y) > 1


def yaw_change(a, b):
    return abs(math.remainder(b - a, 360))


def verify_review(call, evaluate, wait_for, origin, output, part_details=False, chapter_sequence=False, chapter_cues=False, isolation=False, compact=False, picking=False):
    def navigate(width, height, path):
        call("Emulation.setDeviceMetricsOverride", width=width, height=height,
             deviceScaleFactor=1, mobile=width < 700)
        call("Emulation.setTouchEmulationEnabled", enabled=False)
        call("Page.navigate", url=origin + path)
        wait_for(lambda: evaluate("Boolean(window.__site?.ready && window.__drawn > 0)"), 18)

    def scroll(progress):
        evaluate("window.scrollTo(0, Math.round((document.documentElement.scrollHeight"
                 f"-innerHeight)*{progress}))")
        wait_for(lambda: evaluate(f"Math.abs((window.__site?.progress ?? -1)-{progress})<.006"), 5)
        time.sleep(.25)

    def shot(name):
        data = call("Page.captureScreenshot", format="png")["data"]
        (output / name).write_bytes(base64.b64decode(data))

    def pose(progress):
        scroll(progress)
        state = evaluate("""(() => {
            const {cameraPosition, cameraTarget, progress} = window.__site;
            return {cameraPosition, cameraTarget, progress};
        })()""")
        if not state.get("cameraPosition"):
            raise ValueError("Browser could not read the rendered camera position")
        if not state.get("cameraTarget"):
            return state
        offset = [p - q for p, q in zip(state["cameraPosition"], state["cameraTarget"])]
        if not all(math.isfinite(value) for value in offset) or math.hypot(*offset) <= 0:
            raise ValueError("Rendered camera offset is invalid")
        state["yaw"] = math.degrees(math.atan2(offset[0], offset[2]))
        state["elevation"] = math.degrees(math.atan2(offset[1], math.hypot(offset[0], offset[2])))
        return state

    result = {"passed": False, "layout": [], "camera": []}
    try:
        call("Emulation.setEmulatedMedia", features=[{"name":"prefers-reduced-motion","value":"no-preference"}])
        for width, height in [(3236, 1309), (1440, 900), (768, 1024), (390, 844)]:
            navigate(width, height, "?p=.68&dock=1")
            evaluate("document.querySelector('button[data-part-id]').click()")
            wait_for(lambda: evaluate("Boolean(window.__site.selectedPart)"), 5)
            rects = evaluate(LAYOUT)
            stage, title, nav, strip, card, foot = (
                rects[key] for key in ("stage", "title", "nav", "strip", "detail", "footer"))
            rectangles = [stage, title, nav, strip, card, foot]
            visible = all(rect and rect[0] >= -1 and rect[1] >= -1 and rect[2] <= width + 1
                          and rect[3] <= height + 1
                          and rect[2] - rect[0] > 1 and rect[3] - rect[1] > 1
                          for rect in rectangles)
            separated = visible and not any(intersects(a, b) for index, a in enumerate(rectangles)
                                            for b in rectangles[index+1:])
            result["layout"].append({"width":width, "height":height, **rects,
                                     "passed":bool(separated and not rects["legendVisible"])})
            shot(f"dock-selected-{width}.png")

        if part_details:
            result["part_details"] = []
            expected = [
                ("HEB_-_Headband-23", "/wiki/Part-4:-Headband", ("滑块", "头梁")),
                ("HPH-013-06", "/wiki/Part-3:-Ear-Cups", ("耳罩", "旋")),
                ("HPH-032-18", "/wiki/Part-2:-Drivers", ("磁", "环")),
            ]
            for width, height in ((1440, 900), (390, 844)):
                navigate(width, height, "?p=.68&part-details=1")
                for part, path, words in expected:
                    point = evaluate("""(() => {
                        const button = [...document.querySelectorAll('button[data-part-id]')]
                            .find(node => node.dataset.partId === %r);
                        if (!button) return null;
                        const r=button.getBoundingClientRect();
                        return [r.x+r.width/2,r.y+r.height/2];
                    })()""" % part)
                    if not point:
                        raise ValueError("Missing detailed part control: " + part)
                    x,y=point
                    call("Input.dispatchMouseEvent", type="mousePressed", x=x, y=y, button="left", clickCount=1)
                    call("Input.dispatchMouseEvent", type="mouseReleased", x=x, y=y, button="left", clickCount=1)
                    wait_for(lambda: evaluate("window.__site.selectedPart === " + repr(part)), 5)
                    card = evaluate("""(() => {
                        const a = document.querySelector('#part-detail-source');
                        return {id: document.querySelector('#part-detail-id')?.textContent.trim(),
                                url: a?.href, body: document.querySelector('#part-detail-body')?.textContent,
                                rel: a?.rel, target:a?.target};
                    })()""")
                    ok = (card.get("id")==part and card.get("url","").endswith(path)
                          and all(word in (card.get("body") or "") for word in words)
                          and card.get("target")=="_blank" and "noopener" in (card.get("rel") or "").split())
                    result["part_details"].append({"width":width, "part":part, "passed":ok, **card})
                    shot(f"part-{part}-{width}.png")
                    for kind in ("keyDown","keyUp"):
                        call("Input.dispatchKeyEvent", type=kind, key="Escape", code="Escape",
                             windowsVirtualKeyCode=27)
                    wait_for(lambda: evaluate("window.__site.selectedPart === null"), 5)

        if chapter_sequence:
            result["chapter_sequence"] = []
            stops = [0, .16, .36, .56, .76, 1]
            expected_counts = [4, 11, 17, 8, 1]
            for width, height in ((1440, 900), (390, 844)):
                navigate(width, height, "?p=0&chapters=1")
                links = evaluate("""[...document.querySelectorAll('[data-stage-index]')].map(
                    e => ({label:e.innerText.trim(), progress:Number(e.dataset.stageProgress)}))""")
                if [item["progress"] for item in links] != stops:
                    raise ValueError("The six chapter targets must match the tested stops")
                positions = []
                cues = []
                for index, progress in enumerate(stops):
                    evaluate(f"document.querySelector('[data-stage-index=\"{index}\"]').click()")
                    wait_for(lambda: evaluate(f"Math.abs(window.__site.progress-{progress})<.008 "
                                              f"&& window.__site.section==={index}"), 5)
                    time.sleep(.2)
                    stage = evaluate("""(() => {
                        const link = document.querySelector('[aria-current=step][data-stage-index]');
                        const cue=document.querySelector('.hero .subtitle');
                        return {active: Number(link?.dataset.stageIndex), parts: window.__site.parts,
                                cue:cue?.innerText.trim(), live:cue?.getAttribute('aria-live')};
                    })()""")
                    if stage["active"] != index:
                        raise ValueError("Active chapter ARIA state does not match the real scroll target")
                    positions.append({part["name"]:part["position"] for part in stage["parts"]})
                    if chapter_cues:
                        cues.append({"body":stage.get("cue"), "live":stage.get("live")})
                    if width == 390 or index in (1,4):
                        shot(f"chapter-{index}-{width}.png")
                changes=[]
                for a,b in zip(positions,positions[1:]):
                    changes.append([name for name in a.keys() & b.keys() if math.dist(a[name],b[name]) > .8])
                scroll(0)
                last = evaluate("window.__site.parts")
                restored=max(math.dist(p["position"],positions[0][p["name"]]) for p in last)
                cue_checks = None
                if chapter_cues:
                    keywords = [("装配","整体","组装"), ("头梁","滑块"), ("连接","支撑"),
                                ("耳罩",), ("磁","环","驱动"), ("41",)]
                    bodies = [item.get("body") or "" for item in cues]
                    direct_ok = False
                    navigate(width,height,"?p=.56&cues=direct")
                    wait_for(lambda: evaluate("window.__site.section===3"),5)
                    direct_ok = evaluate("document.querySelector('.hero .subtitle').innerText.trim()") == bodies[3]
                    cue_checks = (direct_ok and len(set(bodies)) == 6 and
                        all(item["live"]=="polite" and 7 <= len(body) <= 72 and
                            any(word in body for word in words)
                            for item,body,words in zip(cues,bodies,keywords)))
                result["chapter_sequence"].append({"width":width,"links":links,
                    "moved_counts":list(map(len,changes)),
                    "changed_parts":[sorted(group) for group in changes],
                    "cues":cues, "cue_checks":cue_checks,
                    "restore_distance":restored,
                    "passed":list(map(len,changes)) == expected_counts and restored < .25
                            and (not chapter_cues or cue_checks)})

        if isolation:
            result["isolation"] = []
            for width, height in ((1440,900),(390,844)):
                navigate(width,height,"?p=.76&isolation=1")
                wait_for(lambda: evaluate("window.__site.visibleParts?.length===41"),5)
                before = evaluate("({camera:window.__site.cameraPosition, chapter:window.__site.section})")
                for index,id in enumerate(("HEB_-_Headband-23","HPH-013-06")):
                    evaluate("""[...document.querySelectorAll('button[data-part-id]')]
                                .find(button=>button.dataset.partId===%r).click()""" % id)
                    wait_for(lambda: evaluate("window.__site.selectedPart===" + repr(id)),5)
                    if not index:
                        ready=evaluate("""(() => {
                            const btn=document.querySelector('#part-isolate');
                            if (!btn || btn.tagName!=='BUTTON') return false;
                            btn.focus();
                            return btn===document.activeElement;
                        })()""")
                        if not ready:
                            raise ValueError("Isolation must be a focusable native button")
                        call("Input.dispatchKeyEvent", type="keyDown", key="Enter", code="Enter",
                             windowsVirtualKeyCode=13,nativeVirtualKeyCode=13,text="\r")
                        call("Input.dispatchKeyEvent", type="keyUp", key="Enter", code="Enter",
                             windowsVirtualKeyCode=13)
                    wait_for(lambda: evaluate("JSON.stringify(window.__site.visibleParts)===JSON.stringify(["+repr(id)+"])"),5)
                    shot(f"isolated-{index}-{width}.png")
                    if not evaluate("document.querySelector('#part-isolate')?.getAttribute('aria-pressed')==='true'"):
                        raise ValueError("Isolation button does not expose its actual pressed state")
                evaluate("document.querySelector('#part-isolate').click()")
                wait_for(lambda: evaluate("window.__site.visibleParts?.length===41"),5)
                evaluate("document.querySelector('#part-isolate').click()")
                wait_for(lambda: evaluate("window.__site.visibleParts?.length===1"),5)
                for kind in ("keyDown","keyUp"):
                    call("Input.dispatchKeyEvent", type=kind, key="Escape", code="Escape",windowsVirtualKeyCode=27)
                wait_for(lambda: evaluate("window.__site.visibleParts?.length===41 && window.__site.selectedPart===null"),5)
                after = evaluate("({camera:window.__site.cameraPosition, chapter:window.__site.section})")
                result["isolation"].append({"width":width,"restored_visible":41,
                    "camera_drift":math.dist(before["camera"],after["camera"]),
                    "before_chapter":before["chapter"],"after_chapter":after["chapter"],
                    "passed":before["chapter"]==after["chapter"]
                             and math.dist(before["camera"],after["camera"])<.25})

        if compact:
            result["compact"] = []
            for width,height,min_stage in ((375,667,200),(844,390,180)):
                navigate(width,height,"?p=.76&compact=1")
                evaluate("document.querySelector('button[data-part-id=HPH-032-18]').click()")
                wait_for(lambda: evaluate("window.__site.selectedPart==='HPH-032-18'"),5)
                layout=evaluate(LAYOUT)
                stage,title,dock,footer=(layout[key] for key in ("stage","title","dock","footer"))
                separated=not any(intersects(stage,zone) for zone in (title,dock,footer)) and not intersects(dock,footer)
                point=[(dock[0]+dock[2])/2,(dock[1]+dock[3])/2]
                scrollable=evaluate("document.querySelector('.part-dock').scrollHeight > "
                                    "document.querySelector('.part-dock').clientHeight + 1")
                if scrollable:
                    call("Input.dispatchMouseEvent",type="mouseWheel",x=point[0],y=point[1],deltaX=0,deltaY=600)
                    wait_for(lambda: evaluate("document.querySelector('.part-dock').scrollTop > 0"),5)
                accessible=evaluate("""(() => {
                    const a=document.querySelector('#part-detail-source');
                    if (!a || !a.getClientRects().length) return false;
                    const r=a.getClientRects()[0];
                    const el=document.elementFromPoint(r.x+r.width/2,r.y+r.height/2);
                    return el===a || a.contains(el);
                })()""")
                result["compact"].append({"width":width,"height":height,**layout,
                    "internal_scroll":bool(scrollable),"source_clickable":bool(accessible),
                    "passed":bool(separated and stage[3]-stage[1]>=min_stage and accessible)})
                shot(f"compact-{width}x{height}.png")

        if picking:
            from io import BytesIO
            from PIL import Image
            result["picking"] = []
            part="HEB_-_Headband-23"
            for width,height in ((1440,900),(390,844)):
                navigate(width,height,"?p=.76&raycast=1")
                evaluate("document.querySelector('button[data-part-id=HEB_-_Headband-23]').click()")
                evaluate("document.querySelector('#part-isolate').click()")
                wait_for(lambda: evaluate("window.__site.selectedPart===" + repr(part)
                                        + " && window.__site.visibleParts?.length===1"),5)
                screen=call("Page.captureScreenshot",format="png")["data"]
                image=Image.open(BytesIO(base64.b64decode(screen))).convert("RGB")
                bounds=evaluate(LAYOUT)["stage"]
                left,top,right,bottom=map(round,bounds)
                pixels=image.load()
                points=[]
                for y in range(top+4,bottom-4,2):
                    for x in range(left+4,right-4,2):
                        r,g,b=pixels[x,y]
                        if b>93 and b>r*1.35 and b>g*1.12:
                            points.append((x,y))
                if len(points)<10:
                    raise ValueError("Could not locate the isolated blue mesh in the real browser frame")
                center=[sum(p[i] for p in points)/len(points) for i in (0,1)]
                x,y=min(points,key=lambda point:math.dist(point,center))
                initial=evaluate("window.__site.pointerPickCount||0")
                touch=width<500
                if touch:
                    call("Emulation.setTouchEmulationEnabled",enabled=True,maxTouchPoints=1)
                    call("Input.dispatchTouchEvent",type="touchStart",touchPoints=[{"x":x,"y":y}])
                    call("Input.dispatchTouchEvent",type="touchEnd",touchPoints=[])
                else:
                    call("Input.dispatchMouseEvent",type="mousePressed",x=x,y=y,button="left",clickCount=1)
                    call("Input.dispatchMouseEvent",type="mouseReleased",x=x,y=y,button="left",clickCount=1)
                wait_for(lambda: evaluate("window.__site.lastPointerPart===" + repr(part)
                                        + f" && window.__site.pointerPickCount==={initial+1}"),5)
                drag_ignored=None
                if not touch:
                    call("Input.dispatchMouseEvent",type="mousePressed",x=x,y=y,button="left",buttons=1,clickCount=1)
                    for offset in (15,30,45,60,40,20,0):
                        call("Input.dispatchMouseEvent",type="mouseMoved",x=x+offset,y=y,buttons=1)
                    call("Input.dispatchMouseEvent",type="mouseReleased",x=x,y=y,button="left",clickCount=1)
                    time.sleep(.25)
                    drag_ignored=evaluate(f"window.__site.pointerPickCount==={initial+1}")
                result["picking"].append({"width":width,"pointer":"touch" if touch else "mouse",
                    "hit":part,"canvas_point":[x,y],"drag_ignored":drag_ignored,
                    "passed":drag_ignored is not False})
                shot(f"raycast-{width}.png")

        for width, height in ((1440, 900), (390, 844)):
            navigate(width, height, "?p=0&camera=1")
            frames = [pose(p) for p in (0, .32, .33, .34, .68, 1, 0)]
            start, before, keyframe, after, focus, end, back = frames
            if any("yaw" not in frame for frame in frames):
                result["camera"].append({"width": width, "samples": frames, "passed": False,
                    "max_camera_movement": max(math.dist(start["cameraPosition"], frame["cameraPosition"]) for frame in frames),
                    "error": "Rendered orbit target unavailable"})
                continue
            for p, label in ((0, "start"), (.33, "side"), (.68, "detail"), (1, "end")):
                scroll(p)
                shot(f"camera-{label}-{width}.png")
            sweep = yaw_change(start["yaw"], focus["yaw"])
            neighbor_step = max(yaw_change(before["yaw"], keyframe["yaw"]),
                                yaw_change(keyframe["yaw"], after["yaw"]))
            restoration = math.dist(start["cameraPosition"], back["cameraPosition"])
            stationary = math.dist(end["cameraPosition"], pose(1)["cameraPosition"])
            result["camera"].append({
                "width": width, "samples": frames, "sweep_degrees": sweep,
                "keyframe_neighbor_max_degrees": neighbor_step, "restore_distance": restoration,
                "same_progress_distance": stationary,
                "passed": sweep > 40 and 5 < yaw_change(start["yaw"], keyframe["yaw"])
                and yaw_change(focus["yaw"], end["yaw"]) > 5 and neighbor_step < 5
                and restoration < .25 and stationary < .25})

        call("Emulation.setEmulatedMedia", features=[{"name":"prefers-reduced-motion","value":"reduce"}])
        navigate(390, 844, "?p=0&camera-reduced=1")
        start, end = pose(0), pose(1)
        if "yaw" in start and "yaw" in end:
            result["reduced_yaw_degrees"] = yaw_change(start["yaw"], end["yaw"])
            result["reduced_elevation_degrees"] = abs(start["elevation"] - end["elevation"])
            result["passed"] = (all(row["passed"] for row in result["layout"] + result["camera"])
                                and result["reduced_yaw_degrees"] < .5
                                and result["reduced_elevation_degrees"] < .5
                                and all(row["passed"] for row in result.get("part_details", []))
                                and all(row["passed"] for row in result.get("chapter_sequence", []))
                                and all(row["passed"] for row in result.get("isolation", []))
                                and all(row["passed"] for row in result.get("compact", []))
                                and all(row["passed"] for row in result.get("picking", [])))
    except (TimeoutError, KeyError, ValueError, TypeError, RuntimeError) as error:
        result["error"] = str(error)
    return result

