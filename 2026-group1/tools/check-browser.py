"""Local Chromium check for assembled and exploded Ploopy states; records screenshots/JSON."""
import argparse
import base64
from contextlib import closing
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import subprocess
from threading import Thread
import time
from urllib.request import urlopen

import websocket

from check_review_layout import verify_review


def wait_for(fn, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        value = fn()
        if value:
            return value
        time.sleep(.12)
    raise TimeoutError("Browser or page did not reach expected state")


def check(args):
    args.output.mkdir(parents=True, exist_ok=False)
    profile = (args.output / "browser-profile").resolve()
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(
            SimpleHTTPRequestHandler, directory=args.product.resolve())) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        with (args.output / "browser.log").open("wb") as log:
            chrome = subprocess.Popen([str(args.chrome), "--headless=new", "--no-first-run",
                "--disable-background-networking", "--remote-debugging-port=0",
                "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                f"--user-data-dir={profile}", "about:blank"], stdout=log, stderr=log)
            try:
                port_file = profile / "DevToolsActivePort"
                wait_for(port_file.is_file, 25)
                port = int(port_file.read_text().splitlines()[0])
                with urlopen(f"http://127.0.0.1:{port}/json/list", timeout=5) as response:
                    tabs = json.load(response)
                tab = next(x for x in tabs if x["type"] == "page")
                with closing(websocket.create_connection(tab["webSocketDebuggerUrl"], timeout=10,
                        suppress_origin=True)) as ws:
                    report = verify(ws, server.server_port, args)
            finally:
                chrome.terminate()
                try:
                    chrome.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    chrome.kill()
                server.shutdown()
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


def verify(ws, port, args):
    seq = 0
    events = []

    def call(method, **params):
        nonlocal seq
        seq += 1
        ws.send(json.dumps({"id": seq, "method": method, "params": params}))
        while True:
            event = json.loads(ws.recv())
            if event.get("id") == seq:
                if "error" in event:
                    raise RuntimeError(event["error"])
                return event["result"]
            events.append(event)

    def evaluate(expression):
        result = call("Runtime.evaluate", expression=expression, returnByValue=True)
        if "exceptionDetails" in result:
            raise RuntimeError(result["exceptionDetails"])
        return result["result"].get("value")

    call("Page.enable")
    call("Runtime.enable")
    call("Network.enable")
    call("Page.addScriptToEvaluateOnNewDocument", source="""
    window.__drawn = 0;
    for (const kind of [WebGLRenderingContext, WebGL2RenderingContext]) {
      for (const method of ['drawArrays', 'drawElements']) {
        const raw = kind.prototype[method];
        kind.prototype[method] = function (...args) {
          window.__drawn++;
          return raw.apply(this, args);
        };
      }
    }
    """)
    origin = f"http://127.0.0.1:{port}/"
    states = []
    sizes = [(1440, 900), (390, 844)]
    for width, height in sizes:
        call("Emulation.setDeviceMetricsOverride", width=width, height=height,
             deviceScaleFactor=1, mobile=width < 500)
        for position in ([0, 1] if args.explode else [0]):
            call("Page.navigate", url=f"{origin}?p={position}&viewport={width}")
            try:
                wait_for(lambda: evaluate("Boolean(window.__site?.ready && window.__drawn > 0)"), 15)
            except TimeoutError:
                pass
            time.sleep(.6)
            state = evaluate("""(() => {
                const c = document.querySelector('canvas');
                const s = window.__site || {};
                const nav=document.querySelector("#part-nav")?.getBoundingClientRect();
                return {ready:s.ready, errors:s.errors, progress:s.progress,
                  parts:s.parts, draws:window.__drawn,
                  layout:{legendVisible:Boolean(document.querySelector(".legend")?.getClientRects().length),
                          nav:nav ? [nav.left,nav.top,nav.width,nav.height] : null},
                  canvas:c ? [c.clientWidth,c.clientHeight] : null};
            })()""")
            state.update(width=width, height=height, target=position)
            states.append(state)
            shot = call("Page.captureScreenshot", format="png")
            (args.output / f"p{position}-{width}.png").write_bytes(base64.b64decode(shot["data"]))
    scroll_roundtrip = None
    if args.explode:
        def points(items):
            return {part["name"]: part["position"] for part in items or []
                    if isinstance(part.get("position"), list)
                    and len(part["position"]) == 3
                    and all(isinstance(v, (int, float)) and math.isfinite(v)
                            for v in part["position"])}

        try:
            def scroll(top, expected):
                evaluate(f"window.scrollTo(0, {top})")
                wait_for(lambda: evaluate(
                    f"Math.abs((window.__site?.progress ?? -1) - {expected}) < 0.04"), 10)
                time.sleep(.75)
                return evaluate("({parts:window.__site.parts, scrollY, draws:window.__drawn})")

            top0 = scroll("0", 0)
            end = scroll("document.documentElement.scrollHeight", 1)
            top1 = scroll("0", 0)
            before, after, back = (points(snapshot["parts"]) for snapshot in (top0, end, top1))
            names = before.keys() & back.keys() & after.keys()
            changed = sum(math.dist(before[n], after[n]) > .1 for n in names)
            error = max((math.dist(before[n], back[n]) for n in names), default=None)
            distinct_offsets = {tuple(round(y-x, 1) for x, y in zip(before[n], after[n]))
                                for n in names}
            scroll_changed = end["scrollY"] > top0["scrollY"]
            redrawn = end["draws"] > top0["draws"] and top1["draws"] > end["draws"]
            scroll_roundtrip = {"nodes":len(names),"changed":changed,
                                "distinct_offsets":len(distinct_offsets),
                                "restore_max_distance":error,
                                "scroll_y":[top0["scrollY"], end["scrollY"], top1["scrollY"]],
                                "redrawn_on_scroll_and_restore":redrawn,
                                "passed":len(names)==41 and changed >= 4
                                and len(distinct_offsets) > 1 and error < .25
                                and scroll_changed and redrawn}
        except (TimeoutError, KeyError, TypeError, RuntimeError) as exc:
            scroll_roundtrip = {"passed":False,"error":str(exc)}

    guide = None
    if args.guide:
        try:
            evaluate("window.scrollTo(0, Math.round((document.documentElement.scrollHeight-innerHeight)*.5))")
            wait_for(lambda: evaluate("Math.abs((window.__site?.progress ?? -1)-.5)<.07"), 8)
            mapped = evaluate("""(() => {
              const names = new Set(window.__site.parts.map(part=>part.name));
              return [...document.querySelectorAll('button[data-part-id]')].map(
                b=>({id:b.dataset.partId,real:names.has(b.dataset.partId)}));
            })()""")
            if len(mapped) < 3 or not all(row["real"] for row in mapped):
                raise ValueError(f"Guide buttons without verified model parts: {mapped}")
            marker = evaluate("""(() => {
              const target = [...document.querySelectorAll('button[data-part-id]')].find(
                b => !b.disabled && b.getBoundingClientRect().width && b.getBoundingClientRect().height);
              if (!target || target.tabIndex < 0) return null;
              target.focus();
              return {id: target.dataset.partId, focused: document.activeElement === target,
                real: window.__site.parts.some(part => part.name === target.dataset.partId)};
            })()""")
            if not marker or not marker["focused"] or not marker["real"]:
                raise ValueError("No focusable control refers to a real mesh")
            def key(name, code):
                for kind in ("keyDown", "keyUp"):
                    call("Input.dispatchKeyEvent", type=kind, key=name, code=name,
                         windowsVirtualKeyCode=code)
            key("Enter", 13)
            wait_for(lambda: evaluate("window.__site?.selectedPart === " + json.dumps(marker["id"])), 5)
            details = evaluate("document.querySelector('#part-detail')?.innerText.trim() || ''")
            nav = evaluate("""(() => {
              const current = document.querySelector('[data-stage-index][aria-current="step"]');
              return current && Number(current.dataset.stageIndex)===window.__site.section;
            })()""")
            shot = call("Page.captureScreenshot",format="png")
            (args.output/"guide-selected.png").write_bytes(base64.b64decode(shot["data"]))
            key("Escape",27)
            wait_for(lambda: evaluate("window.__site?.selectedPart === null"), 5)
            panel_closed = evaluate("document.querySelector('#part-detail')?.hidden === true")
            sections = []
            expected = ((0,0),(.20,1),(.40,2),(.60,3),(.80,4),(1,5)) if args.chapter_sequence else ((0,0),(.34,1),(.66,2),(1,3))
            for progress,index in expected:
                evaluate(f"window.scrollTo(0,Math.round((document.documentElement.scrollHeight-innerHeight)*{progress}))")
                active = wait_for(lambda: evaluate(f"""(() => {{
                  const site=window.__site;
                  if (Math.abs(site.progress-{progress}) >= .04) return null;
                  const links=[...document.querySelectorAll('[data-stage-index][aria-current="step"]')];
                  return {{progress:site.progress,section:site.section,links:links.map(x=>x.dataset.stageIndex)}};
                }})()"""), 8)
                active["matches"] = active["section"] == index and active["links"] == [str(index)]
                sections.append(active)
            guide={"passed":bool(details and nav and panel_closed and all(row["matches"] for row in sections)),
                   "part":marker["id"],"bindings":mapped,"description":details[:300],"active_section_matches":nav,
                   "panel_closed_on_escape":panel_closed,"sections":sections}
        except (TimeoutError,ValueError,RuntimeError) as exc:
            guide={"passed":False,"error":str(exc)}

    performance = None
    if args.performance:
        performance = {"passed":False}
        try:
            call("Emulation.setEmulatedMedia", features=[{"name":"prefers-reduced-motion","value":"reduce"}])
            call("Emulation.setDeviceMetricsOverride", width=390, height=844, deviceScaleFactor=3, mobile=True)
            call("Page.navigate", url=origin+"?p=.5&perf=1")
            wait_for(lambda: evaluate("Boolean(window.__site?.ready && window.__drawn > 0)"), 15)
            time.sleep(.6)
            perf = call("Runtime.evaluate",awaitPromise=True,returnByValue=True,expression="""new Promise(resolve => {
              const times = [];
              const canvas = document.querySelector('canvas');
              const gl = canvas && (canvas.getContext('webgl2') || canvas.getContext('webgl'));
              const ext = gl && gl.getExtension('WEBGL_debug_renderer_info');
              const before = window.__drawn;
              function frame(t) {
                times.push(t);
                if (times.length < 36) requestAnimationFrame(frame);
                else resolve({deltas:times.slice(1).map((v,i)=>v-times[i]),
                  draws:window.__drawn-before,cells:[canvas?.width,canvas?.height],
                  css:[canvas?.clientWidth,canvas?.clientHeight],device_dpr:devicePixelRatio,
                  reduced:matchMedia('(prefers-reduced-motion: reduce)').matches,
                  renderer:gl && (ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER))});
              }
              requestAnimationFrame(frame);
            })""")
            performance.update(perf["result"]["value"])
            ratios = [backing/css for backing, css in zip(performance["cells"], performance["css"])]
            performance["canvas_pixel_ratio"] = ratios

            call("Emulation.setDeviceMetricsOverride", width=1440, height=900, deviceScaleFactor=1, mobile=False)
            performance["interaction_stage"] = "desktop_drag"
            call("Emulation.setTouchEmulationEnabled",enabled=False)
            call("Page.bringToFront")
            call("Page.navigate", url=origin+("?p=.68&drag=1" if args.camera_dock else "?p=0&drag=1"))
            wait_for(lambda: evaluate("Boolean(window.__site?.ready && window.__drawn > 0)"), 15)
            before = evaluate("window.__site.cameraPosition")
            if not isinstance(before, list) or len(before) != 3:
                raise ValueError("Camera position readback is absent or malformed")
            point = evaluate("""(() => {
              for (const y of [430,470,530]) for (const x of [700,650,755]) {
                if (document.elementFromPoint(x,y)?.tagName==='CANVAS') return [x,y];
              }
              return null;
            })()""")
            if point is None:
                raise ValueError("No draggable point on the WebGL canvas")
            x, y = point
            performance["camera_before_drag"] = before
            call("Input.dispatchMouseEvent",type="mouseMoved",x=x,y=y,buttons=0)
            call("Input.dispatchMouseEvent",type="mousePressed",x=x,y=y,button="left",buttons=1,clickCount=1)
            for step in range(1,8):
                call("Input.dispatchMouseEvent",type="mouseMoved",x=x+15*step,y=y+3*step,buttons=1)
                time.sleep(.025)
            call("Input.dispatchMouseEvent",type="mouseReleased",x=x+105,y=y+21,button="left",buttons=0,clickCount=1)
            time.sleep(.2)
            performance["camera_after_drag"] = evaluate("window.__site.cameraPosition")
            origin_pose=json.dumps(before)
            moved_pose=wait_for(lambda: evaluate(f"""(() => {{
              const now=window.__site.cameraPosition;
              return Math.hypot(...now.map((x,i)=>x-{origin_pose}[i])) > .25 ? now : null;
            }})()"""), 5)
            performance["interaction_stage"] = "keyboard_reset"
            focused=evaluate("""(() => {
              const target=document.querySelector('button[data-camera-reset]');
              target?.focus();
              return Boolean(target && document.activeElement===target);
            })()""")
            if not focused:
                raise ValueError("Camera reset button cannot receive keyboard focus")
            call("Input.dispatchKeyEvent",type="keyDown",key="Enter",code="Enter",
                 windowsVirtualKeyCode=13,nativeVirtualKeyCode=13,text="\r")
            call("Input.dispatchKeyEvent",type="keyUp",key="Enter",code="Enter",windowsVirtualKeyCode=13)
            time.sleep(.2)
            performance["camera_after_reset"] = evaluate("window.__site.cameraPosition")
            reset_pose=wait_for(lambda: evaluate(f"""(() => {{
              const now=window.__site.cameraPosition;
              return Math.hypot(...now.map((x,i)=>x-{origin_pose}[i])) < .25 ? now : null;
            }})()"""), 5)
            performance["drag_and_reset"]={"initial":before,"dragged":moved_pose,"reset":reset_pose}

            performance["interaction_stage"] = "mobile_touch"
            call("Emulation.setDeviceMetricsOverride",width=390,height=844,deviceScaleFactor=2,mobile=True)
            call("Emulation.setTouchEmulationEnabled",enabled=True,maxTouchPoints=1)
            call("Page.navigate",url=origin+"?p=0&touch=1")
            wait_for(lambda: evaluate("Boolean(window.__site?.ready && window.__drawn > 0)"),15)
            canvas = evaluate("document.querySelector('canvas').getBoundingClientRect().toJSON()")
            x = round(canvas["x"] + canvas["width"] / 2)
            ys = [round(canvas["y"] + canvas["height"] * f) for f in (.85, .65, .45, .25)]
            for index, y in enumerate(ys):
                call("Input.dispatchTouchEvent", type="touchStart" if not index else "touchMove",
                     touchPoints=[{"x":x,"y":y}])
            call("Input.dispatchTouchEvent",type="touchEnd",touchPoints=[])
            performance["touch_scroll_y"]=wait_for(lambda: evaluate("scrollY>50 && scrollY"),5)

            call("Page.addScriptToEvaluateOnNewDocument", source="""
              if (new URL(location.href).searchParams.has('no-webgl')) {
                const getContext = HTMLCanvasElement.prototype.getContext;
                HTMLCanvasElement.prototype.getContext = function(type, ...extra) {
                  return /webgl/i.test(type) ? null : getContext.call(this,type,...extra);
                };
              }
            """)
            call("Page.navigate", url=origin+"?no-webgl")
            fallback = wait_for(lambda: evaluate("""(() => {
              const node=document.querySelector('#webgl-fallback');
              if (!node?.textContent.trim() || !node.getClientRects().length ||
                  getComputedStyle(node).visibility === "hidden") return null;
              return {text:node.textContent.trim().slice(0,300), has_title:Boolean(document.querySelector('h1')?.innerText),
                      controls_hidden:['#part-nav','#part-strip','.progress-wrap'].every(
                        query=>!(document.querySelector(query)?.getClientRects().length))};
            })()"""), 5)
            performance["webgl_fallback"] = fallback
            shot = call("Page.captureScreenshot",format="png")
            (args.output/"webgl-fallback.png").write_bytes(base64.b64decode(shot["data"]))
            performance["passed"] = bool(performance["reduced"] and performance["device_dpr"] == 3
                                         and max(ratios) <= 2.01 and performance["draws"] <= 82
                                         and len(performance["deltas"]) == 35 and fallback["has_title"])
        except (TimeoutError, ValueError, RuntimeError, KeyError, TypeError, ZeroDivisionError) as exc:
            performance["error"] = str(exc)

    review = verify_review(call, evaluate, wait_for, origin, args.output, args.part_details, args.chapter_sequence, args.chapter_cues, args.isolation, args.compact_viewports, args.picking) if args.camera_dock else None

    details = [event["params"]["exceptionDetails"] for event in events
               if event.get("method") == "Runtime.exceptionThrown"]
    errors = [detail.get("exception", {}).get("description") or detail.get("text")
              for detail in details]
    remote = sorted({e["params"]["request"]["url"] for e in events
                     if e.get("method") == "Network.requestWillBeSent"
                     and e["params"]["request"]["url"].startswith(("https://", "http://"))
                     and not e["params"]["request"]["url"].startswith(origin)})
    model_loaded = any(e.get("method") == "Network.responseReceived"
                       and e["params"]["response"]["url"].endswith("ploopy-reva.glb")
                       and e["params"]["response"]["status"] == 200 for e in events)
    missing_assets = sorted({
        e["params"]["response"]["url"].split(origin, 1)[-1]
        for e in events if e.get("method") == "Network.responseReceived"
        and e["params"]["response"]["status"] >= 400
        and e["params"]["response"]["url"].endswith((".js", ".css", ".glb"))
    })
    valid = all(state.get("ready") and state.get("draws", 0) > 0
                and (state.get("canvas") or [0, 0])[0] >= (140 if args.camera_dock else .85 * state["width"])
                and (state.get("canvas") or [0, 0])[1] >= (210 if args.camera_dock else .85 * state["height"])
                and len(state.get("parts") or []) == 41 and not state.get("errors")
                for state in states)
    moved = []
    if args.explode:
        for initial, final in zip(states[::2], states[1::2]):
            a, b = points(initial.get("parts")), points(final.get("parts"))
            moved.append(sum(math.dist(a[name], b[name]) > .1 for name in a.keys() & b.keys()))
        fixed_progress_ok = all(isinstance(state.get("progress"), (int, float))
                                and abs(state["progress"] - state["target"]) < .04 for state in states)
        valid = valid and fixed_progress_ok and all(n >= 4 for n in moved) and scroll_roundtrip["passed"]
    if args.guide:
        valid = valid and guide["passed"]
    if args.performance:
        valid = valid and performance["passed"]
    layout_valid = None
    if args.layout:
        def visible_guide(state):
            layout = state["layout"]
            nav = layout["nav"]
            return (not layout["legendVisible"] and nav is not None and 0 <= nav[0]
                    and nav[2] > 1 and nav[3] > 1 and nav[0]+nav[2] <= state["width"]+1
                    and (state["width"] > 640 or nav[1]+nav[3] < state["height"]*.44))
        layout_valid=bool(all(map(visible_guide,states)) and performance.get("webgl_fallback",{}).get("controls_hidden"))
        valid = valid and layout_valid
    if args.camera_dock:
        valid = valid and review["passed"] and bool((performance or {}).get("webgl_fallback", {}).get("controls_hidden"))
    accepted = bool(valid and model_loaded and not errors and not remote and not missing_assets)
    demo = None
    if args.demo_frames and accepted:
        frame_dir = args.output / "demo-frames"
        frame_dir.mkdir()
        call("Emulation.setEmulatedMedia", features=[])
        call("Emulation.setDeviceMetricsOverride", width=1280, height=720, deviceScaleFactor=1, mobile=False)
        call("Page.navigate", url=origin+"?p=0&demo")
        wait_for(lambda: evaluate("Boolean(window.__site?.ready && window.__drawn > 0)"), 15)
        steps = [0.0]*10 + [i/36 for i in range(1,37)] + [1.0]*12 + [i/36 for i in range(35,-1,-1)] + [0.0]*10
        sample = []
        frame = 0
        prev_progress = 0.0
        selected = None
        for i, progress in enumerate(steps):
            before = evaluate("window.__drawn")
            scroll=f"window.scrollTo(0, Math.round((document.documentElement.scrollHeight-innerHeight)*{progress}))"
            evaluate(scroll)
            wait_for(lambda: evaluate(f"Math.abs(window.__site.progress-{progress}) < .014"), 5)
            if progress != prev_progress:
                wait_for(lambda: evaluate(f"window.__drawn>{before}"),5)
            prev_progress = progress
            shot=call("Page.captureScreenshot",format="png")
            (frame_dir/f"{frame:04d}.png").write_bytes(base64.b64decode(shot["data"]))
            frame += 1
            if i in (0,45,93):
                sample.append(evaluate("({progress:window.__site.progress,scrollY,draws:window.__drawn})"))
            if args.guide and i == 30:
                wanted = evaluate("""(() => {
                  const target=document.querySelector('button[data-part-id]');
                  target?.focus();
                  return target?.dataset.partId;
                })()""")
                key("Enter",13)
                selected=wait_for(lambda: evaluate("window.__site.selectedPart === "+json.dumps(wanted)+
                                                   " && window.__site.selectedPart"),5)
                shot=call("Page.captureScreenshot",format="png")
                live=base64.b64decode(shot["data"])
                for _ in range(18):
                    (frame_dir/f"{frame:04d}.png").write_bytes(live)
                    frame += 1
                key("Escape",27)
                wait_for(lambda: evaluate("window.__site.selectedPart === null"),5)
        demo={"frame_count":frame,"viewport":[1280,720],"samples":sample,"part_selected":selected}
    return {"passed": accepted,
            "renderer_config": "Chromium headless, ANGLE SwiftShader",
            "model_loaded": model_loaded, "states": states,
            "moved_part_counts": moved, "scroll_roundtrip": scroll_roundtrip, "external_requests": remote, "runtime_errors": errors,
            "missing_assets": missing_assets,"layout_passed":layout_valid,"guide":guide,"performance":performance,"review":review,"demo":demo}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--chrome", type=Path, required=True)
    p.add_argument("--product", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--explode", action="store_true")
    p.add_argument("--guide", action="store_true")
    p.add_argument("--performance", action="store_true")
    p.add_argument("--demo-frames", action="store_true", help="Record real scroll after a passing browser check.")
    p.add_argument("--layout", action="store_true")
    p.add_argument("--camera-dock", action="store_true", help="Validate the separated dock and scroll-driven camera")
    p.add_argument("--part-details", action="store_true", help="Check all three card facts, mesh IDs and assembly links")
    p.add_argument("--chapter-sequence", action="store_true", help="Check six real navigation stops and per-stage mesh displacement")
    p.add_argument("--chapter-cues", action="store_true")
    p.add_argument("--isolation", action="store_true")
    p.add_argument("--compact-viewports", action="store_true")
    p.add_argument("--picking", action="store_true")
    args = p.parse_args()
    if (args.layout or args.camera_dock) and not args.performance:
        p.error("--layout and --camera-dock require --performance")
    if (args.part_details or args.chapter_sequence) and not args.camera_dock:
        p.error("--part-details and --chapter-sequence require --camera-dock")
    if args.chapter_cues and not args.chapter_sequence:
        p.error("--chapter-cues requires --chapter-sequence")
    if (args.isolation or args.compact_viewports) and not args.camera_dock:
        p.error("--isolation and --compact-viewports require --camera-dock")
    if args.picking and not args.isolation:
        p.error("--picking requires --isolation")
    if args.demo_frames and not args.explode:
        p.error("--demo-frames requires --explode")
    raise SystemExit(check(args))
