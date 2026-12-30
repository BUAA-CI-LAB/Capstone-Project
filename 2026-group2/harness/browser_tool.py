"""Headless browser 3D geometric & visual verifier for Three.js WebGL pages."""

from __future__ import annotations

import functools
import re
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


class _QuietHandler(SimpleHTTPRequestHandler):
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".js": "application/javascript; charset=utf-8",
        ".mjs": "application/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".html": "text/html; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".svg": "image/svg+xml",
    }

    def log_message(self, format: str, *args: Any) -> None:
        pass


_IN_PAGE_PROBE_JS = """async () => {
    const c = [...document.querySelectorAll('canvas')].sort((a,b)=>
        b.clientWidth*b.clientHeight-a.clientWidth*a.clientHeight)[0];
    const gl = c?.getContext('webgl2') || c?.getContext('webgl');
    const renderer = window.__renderer || window.__app?.renderer;
    const initialFrames = renderer?.info?.render?.frame;
    const frames = await new Promise(r => {
        let n = 0, prev = null;
        const costs = [];
        const t0 = performance.now();
        const step = () => {
            const now = performance.now();
            if (prev !== null) costs.push(now-prev);
            prev = now;
            n++;
            const dt = now - t0;
            if ((dt >= 700 && n >= 3) || n >= 90 || dt > 4000) r({ n, dt, costs });
            else requestAnimationFrame(step);
        };
        requestAnimationFrame(step);
    });

    const appState = (window.__app && typeof window.__app.getState === 'function')
        ? window.__app.getState()
        : null;

    const cam = window.__camera || (window.__app && window.__app.camera) || null;
    const THREE = window.__THREE || window.THREE || null;
    const scene = window.__scene || (window.__app && window.__app.scene) || null;
    const rendered = renderer?.info?.render;
    const durations = frames.costs.sort((a,b) => a-b);
    const quantile = p => durations.length ? +durations[Math.ceil(durations.length*p)-1].toFixed(1) : null;
    const frameCount = rendered && Number.isFinite(initialFrames) ? rendered.frame-initialFrames : null;
    const glStatus = { available: !!gl, lost: gl?.isContextLost() ?? false, error: gl?.getError() ?? null };

    const roundArr = (arr) => arr.map(v => Math.round(Number(v) * 100) / 100);
    let camInfo = null;
    if (cam && cam.position) {
        camInfo = { position: roundArr([cam.position.x, cam.position.y, cam.position.z]), fov:cam.fov };
        if (Array.isArray(appState?.target)) camInfo.target = roundArr(appState.target);
    }

    let totalMeshes = 0;
    let totalTriangles = 0;
    const countGeo = (obj) => {
        let meshes = 0, tris = 0;
        obj.traverse((node) => {
            if (node.isMesh || node.isInstancedMesh) {
                const mult = node.isInstancedMesh ? (node.count || 1) : 1;
                meshes += mult;
                const g = node.geometry;
                if (g) {
                    if (g.index) tris += Math.floor(g.index.count / 3) * mult;
                    else if (g.attributes && g.attributes.position) {
                        tris += Math.floor(g.attributes.position.count / 3) * mult;
                    }
                }
            }
        });
        return { meshes, tris };
    };

    if (scene && typeof scene.traverse === 'function') {
        const totals = countGeo(scene);
        totalMeshes = totals.meshes;
        totalTriangles = totals.tris;
    }

    const landmarksReport = {};
    const projected = {};
    const lmMap = window.__landmarks || (window.__app && window.__app.landmarks) || null;
    if (lmMap && THREE && typeof THREE.Box3 === 'function') {
        if (scene && scene.updateMatrixWorld) scene.updateMatrixWorld(true);
        if (cam && cam.updateMatrixWorld) cam.updateMatrixWorld(true);
        for (const [name, obj] of Object.entries(lmMap)) {
            if (!obj || typeof obj.traverse !== 'function') continue;
            const stats = countGeo(obj);
            const box = new THREE.Box3().setFromObject(obj);
            if (box.isEmpty()) {
                landmarksReport[name] = { mesh_count: stats.meshes, triangle_count: stats.tris, empty_bbox: true };
                continue;
            }
            const size = new THREE.Vector3();
            const center = new THREE.Vector3();
            box.getSize(size);
            box.getCenter(center);

            let visiblePts = 0;
            const totalPts = 9;
            if (cam && typeof THREE.Vector3 === 'function') {
                const pts = [
                    center.clone(),
                    new THREE.Vector3(box.min.x, box.min.y, box.min.z),
                    new THREE.Vector3(box.min.x, box.min.y, box.max.z),
                    new THREE.Vector3(box.min.x, box.max.y, box.min.z),
                    new THREE.Vector3(box.min.x, box.max.y, box.max.z),
                    new THREE.Vector3(box.max.x, box.min.y, box.min.z),
                    new THREE.Vector3(box.max.x, box.min.y, box.max.z),
                    new THREE.Vector3(box.max.x, box.max.y, box.min.z),
                    new THREE.Vector3(box.max.x, box.max.y, box.max.z),
                ];
                for (const pt of pts) {
                    const p = pt.project(cam);
                    if (p.x >= -1.05 && p.x <= 1.05 && p.y >= -1.05 && p.y <= 1.05 && p.z >= -1.0 && p.z <= 1.0) {
                        visiblePts++;
                    }
                }
            }
            let lowestPart = null;
            obj.traverse((node) => {
                if (node.isMesh || node.isInstancedMesh) {
                    const nb = new THREE.Box3().setFromObject(node);
                    if (!nb.isEmpty() && (!lowestPart || nb.min.y < lowestPart.min_y)) {
                        const nc = new THREE.Vector3();
                        nb.getCenter(nc);
                        lowestPart = {
                            name: node.name || (node.parent && node.parent.name) || 'unnamed_mesh',
                            min_y: Math.round(nb.min.y * 100) / 100,
                            center: roundArr([nc.x, nc.y, nc.z]),
                        };
                    }
                }
            });
            landmarksReport[name] = {
                mesh_count: stats.meshes,
                triangle_count: stats.tris,
                size: roundArr([size.x, size.y, size.z]),
                center: roundArr([center.x, center.y, center.z]),
                ground_gap: Math.round(box.min.y * 100) / 100,
                lowest_part: lowestPart,
                visible: obj.visible,
                in_frustum_ratio: Math.round((visiblePts / totalPts) * 100) / 100,
            };
            // Named roots permit per-building checks even when the district bounds
            // span several screens. Project the actual transformed mesh vertices.
            const heroes = ['taihe_hall','taihe_gate','golden_bridges','china_zun','cctv_hq','cwt_a','cwt_b',
                             'birds_nest','water_cube','olympic_tower'];
            for (const id of heroes) {
                const root = obj.getObjectByName(id);
                if (!root || !cam?.isPerspectiveCamera) continue;
                // A child can be marked visible inside an inactive district.
                // Only the assembled, rendered scene counts for framing.
                let parent = root;
                while (parent && parent.visible && parent !== scene) parent = parent.parent;
                if (parent !== scene) continue;
                const bounds = new THREE.Box3(), screen = new THREE.Box3();
                const point = new THREE.Vector3(), world = new THREE.Matrix4(), instance = new THREE.Matrix4();
                const vp = new THREE.Matrix4().multiplyMatrices(cam.projectionMatrix,cam.matrixWorldInverse);
                let invalid=0, count=0, inside=0;
                root.traverseVisible(node=>{
                    const pos = node.geometry?.attributes?.position;
                    if (!node.isMesh || !pos || node.material?.visible === false) return;
                    for(let j=0; j<(node.isInstancedMesh?node.count:1); j++){
                        world.copy(node.matrixWorld);
                        if(node.isInstancedMesh){ node.getMatrixAt(j,instance); world.multiply(instance); }
                        for(let i=0;i<pos.count;i++){
                            point.fromBufferAttribute(pos,i).applyMatrix4(world);
                            if(!Number.isFinite(point.x+point.y+point.z)){invalid++; continue;}
                            bounds.expandByPoint(point);
                            point.applyMatrix4(vp);
                            count++;
                            if(Math.abs(point.z)>1) continue;
                            if(Math.abs(point.x)<=1 && Math.abs(point.y)<=1) inside++;
                            screen.expandByPoint(point.set(.5+.5*point.x,.5-.5*point.y,point.z));
                        }
                    }
                });
                if(!bounds.isEmpty()) projected[id]={
                    center:roundArr(bounds.getCenter(new THREE.Vector3()).toArray()),
                    size:roundArr(bounds.getSize(new THREE.Vector3()).toArray()),
                    rect:screen.isEmpty()?null:roundArr([screen.min.x,screen.min.y,screen.max.x,screen.max.y]),
                    inFrame:+(inside/count).toFixed(3),invalid
                };
            }
        }
    }

    return {
        hasCanvas: !!c,
        canvasSize: c ? [c.width, c.height] : [0, 0],
        viewport: [innerWidth, innerHeight],
        sceneReady: Boolean(window.__sceneReady),
        webgl: glStatus,
        fps: +((frameCount ?? frames.n) * 1000 / Math.max(frames.dt, 1)).toFixed(2),
        performance: {
            sampledMs: Math.round(frames.dt), renderedFrames: frameCount,
            animationFrames: frames.n, p50Ms: quantile(.50), p95Ms: quantile(.95),
            drawCalls: rendered?.calls, triangles: rendered?.triangles, textures: renderer?.info?.memory?.textures
        },
        camera: camInfo,
        appState: appState,
        totalMeshes,
        totalTriangles,
        landmarks: landmarksReport,
        projected,
    };
}"""


def _analyze_image(path: Path) -> tuple[dict[str, float], list[tuple[int, int, int]] | None]:
    """Compute pixel-level visual diagnostics via Pillow (graceful fallback if missing)."""
    try:
        from PIL import Image, ImageStat
    except ImportError:
        return {}, None

    with Image.open(path) as img:
        rgb = img.convert("RGB")
        thumb = rgb.resize((160, 90))
        gray = thumb.convert("L")
        g_stat = ImageStat.Stat(gray)
        hsv = thumb.convert("HSV")
        s_stat = ImageStat.Stat(hsv.split()[1])

        get_px = getattr(gray, "get_flattened_data", gray.getdata)
        gray_px = list(get_px())
        non_dark = sum(1 for v in gray_px if v > 18) / max(len(gray_px), 1)
        w, h = thumb.size
        edge_sum = 0.0
        edge_cnt = 0
        for y in range(h):
            row = y * w
            for x in range(w - 1):
                edge_sum += abs(gray_px[row + x + 1] - gray_px[row + x])
                edge_cnt += 1
        edge_energy = edge_sum / max(edge_cnt, 1)
        stats = {
            "mean_luma": round(float(g_stat.mean[0]), 2),
            "std_luma": round(float(g_stat.stddev[0]), 2),
            "mean_saturation": round(float(s_stat.mean[0]), 2),
            "non_dark_ratio": round(float(non_dark), 3),
            "edge_energy": round(float(edge_energy), 2),
        }
        get_rgb = getattr(thumb, "get_flattened_data", thumb.getdata)
        return stats, list(get_rgb())


def _safe_tag(raw: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", raw).strip("_") or "view"


def inspect_web_page(
    product_dir: Path,
    shots_dir: Path,
    entry: str = "index.html",
    positions: list[float] | None = None,
    views: list[str] | None = None,
    mode: str | None = None,
    timeout_ms: int = 50000,
    wait_ready_ms: int = 30000,
    portrait: bool = False,
    measurement: str | None = None,
) -> dict[str, Any]:
    """Serve product_dir over localhost and run Three.js geometric + visual checks via Playwright."""
    gallery = entry == "sdk_gallery.html"
    target = product_dir.parent / "tasks" / entry if gallery else (product_dir / entry).resolve()
    if not gallery and not target.is_relative_to(product_dir.resolve()):
        return {"ok": False, "engine": "precheck", "error": "Entry must be inside product/"}
    if not target.is_file():
        return {"ok": False, "engine": "precheck", "error": f"Entry file not found: {entry}"}

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return {
            "ok": False,
            "engine": "unavailable",
            "error": (
                "playwright is not installed in current Python env; "
                "run harness with /home/group2/venvs/harness/bin/python or install playwright."
            ),
        }

    targets: list[tuple[str, str]] = []
    mode_q = f"&mode={mode}" if mode else ""
    if positions is None and not views:
        positions = [0.0, 0.5, 1.0]
    if positions:
        for pos in positions:
            targets.append((f"p{int(round(float(pos) * 100)):03d}", f"?p={pos}{mode_q}"))
    if views:
        for v in views:
            targets.append((f"view_{_safe_tag(v)}", f"?view={v}{mode_q}"))

    shots_dir.mkdir(parents=True, exist_ok=True)
    handler = functools.partial(_QuietHandler, directory=str(product_dir))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    console_errors: list[str] = []
    page_errors: list[str] = []
    http_errors: list[str] = []
    screenshots: list[str] = []
    fps_samples: dict[str, float] = {}
    view_reports: dict[str, dict[str, Any]] = {}
    thumb_vectors: list[tuple[str, list[tuple[int, int, int]]]] = []
    has_canvas = False
    latest_landmarks: dict[str, Any] = {}
    total_meshes = 0
    total_triangles = 0

    try:
        with sync_playwright() as p:
            try:
                browser = p.chromium.launch(
                    headless=True,
                    args=[
                        "--use-gl=angle",
                        "--use-angle=swiftshader",
                        "--enable-webgl",
                        "--ignore-gpu-blocklist",
                        "--enable-unsafe-swiftshader",
                    ],
                )
            except Exception:
                browser = p.firefox.launch(headless=True, executable_path="/usr/bin/firefox")
            try:
                phone = portrait and not gallery
                viewport = {"width": 390, "height": 844} if phone else {"width": 1280, "height": 720}
                page = browser.new_page(viewport=viewport, has_touch=phone, service_workers="block")
                origin = f"http://127.0.0.1:{srv.server_port}/"
                def local_only(route):
                    url = route.request.url
                    if gallery and url.partition("?")[0] == origin + entry:
                        route.fulfill(path=target, content_type="text/html; charset=utf-8")
                    elif url.startswith((origin, "data:", "blob:")):
                        route.continue_()
                    else:
                        route.abort("blockedbyclient")
                page.route("**/*", local_only)
                page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
                page.on("pageerror", lambda e: page_errors.append(str(e)))
                page.on(
                    "response",
                    lambda r: http_errors.append(f"{r.status} {r.url}")
                    if r.status >= 400 and not r.url.endswith("/favicon.ico")
                    else None,
                )
                page.on(
                    "requestfailed",
                    lambda req: http_errors.append(f"FAILED {req.url}: {req.failure}")
                    if not req.url.endswith("/favicon.ico")
                    else None,
                )

                for tag, query in targets:
                    url = f"http://127.0.0.1:{srv.server_port}/{entry}{query}"
                    page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
                    try:
                        page.wait_for_function("() => window.__sceneReady === true", timeout=wait_ready_ms)
                    except Exception as exc:
                        page_errors.append(f"{tag}: scene readiness failed: {str(exc)[:200]}")
                        page.wait_for_timeout(400)
                    page.wait_for_timeout(250)

                    info = page.evaluate(_IN_PAGE_PROBE_JS)
                    gpu = info.get("webgl", {})
                    if not gpu.get("available") or gpu.get("lost") or gpu.get("error"):
                        page_errors.append(f"{tag}: WebGL context failure {gpu}")
                    has_canvas = has_canvas or bool(info.get("hasCanvas"))
                    fps_samples[tag] = float(info.get("fps", 0.0))
                    total_meshes = max(total_meshes, int(info.get("totalMeshes") or 0))
                    total_triangles = max(total_triangles, int(info.get("totalTriangles") or 0))
                    if info.get("landmarks"):
                        latest_landmarks = info["landmarks"]

                    suffix = f"_{_safe_tag(mode)}" if mode else ""
                    if phone:
                        suffix += "_portrait"
                    shot_path = shots_dir / f"shot_{tag}{suffix}.png"
                    # A software WebGL frame can remain queued behind outstanding
                    # draws on a shared Spark. This changes only the capture deadline.
                    page.screenshot(path=str(shot_path), timeout=90000)
                    screenshots.append(str(shot_path))

                    vis_stats, thumb_vec = _analyze_image(shot_path)
                    if thumb_vec is not None:
                        thumb_vectors.append((tag, thumb_vec))

                    view_reports[tag] = {
                        "query": query,
                        "viewport": info.get("viewport"),
                        "canvas": info.get("canvasSize"),
                        "scene_ready": info.get("sceneReady"),
                        "fps": info.get("fps"),
                        "webgl": gpu,
                        "performance": info.get("performance"),
                        "camera": info.get("camera"),
                        "app_state": info.get("appState"),
                        "projected": info.get("projected"),
                        "visible_landmarks": [k for k,v in info.get("landmarks", {}).items() if v.get("visible")],
                        "visual": vis_stats,
                        "landmarks_in_frustum": {
                            k: v.get("in_frustum_ratio")
                            for k, v in (info.get("landmarks") or {}).items()
                            if "in_frustum_ratio" in v
                        },
                        "screenshot": str(shot_path),
                    }
                    # Only trusted, read-only verifiers can supply an additional
                    # geometric measurement. It is absent from the model tools.
                    if measurement:
                        view_reports[tag]["measurement"] = page.evaluate(measurement)
            finally:
                browser.close()
    finally:
        srv.shutdown()
        srv.server_close()

    inter_view_diffs: list[float] = []
    if len(thumb_vectors) >= 2:
        for i in range(len(thumb_vectors) - 1):
            a, b = thumb_vectors[i][1], thumb_vectors[i + 1][1]
            diff = sum(abs(p1[0] - p2[0]) + abs(p1[1] - p2[1]) + abs(p1[2] - p2[2]) for p1, p2 in zip(a, b))
            inter_view_diffs.append(round(diff / (len(a) * 3.0), 2))
    mean_view_diff = round(sum(inter_view_diffs) / len(inter_view_diffs), 2) if inter_view_diffs else None

    warnings: list[str] = []
    if not has_canvas:
        warnings.append("No <canvas> element rendered.")
    for tag, vr in view_reports.items():
        vis = vr.get("visual") or {}
        if vis and (vis.get("mean_luma", 99) < 8.0 or vis.get("std_luma", 99) < 4.0):
            warnings.append(f"View '{tag}' looks blank/monochrome (mean_luma={vis.get('mean_luma')}, std_luma={vis.get('std_luma')}).")
    if mean_view_diff is not None and mean_view_diff < 2.0:
        warnings.append(f"Views look nearly identical (mean_inter_view_diff={mean_view_diff}); camera/scroll may not be updating.")
    for lm_name, lm in latest_landmarks.items():
        if lm.get("mesh_count", 0) == 0:
            warnings.append(f"Landmark '{lm_name}' has 0 meshes.")
        gap = lm.get("ground_gap")
        if gap is not None and abs(float(gap)) > 2.5:
            warnings.append(f"Landmark '{lm_name}' ground_gap={gap} (floating or sunken away from y=0).")

    ok = len(console_errors) == 0 and len(page_errors) == 0 and len(http_errors) == 0 and has_canvas and bool(targets) and all(v["scene_ready"] for v in view_reports.values())
    return {
        "ok": ok,
        "engine": "playwright",
        "has_canvas": has_canvas,
        "total_meshes": total_meshes,
        "total_triangles": total_triangles,
        "fps": fps_samples,
        "mean_inter_view_diff": mean_view_diff,
        "landmarks": latest_landmarks,
        "views": view_reports,
        "screenshots": screenshots,
        "warnings": warnings,
        "console_errors": console_errors,
        "page_errors": page_errors,
        "http_errors": http_errors,
    }
