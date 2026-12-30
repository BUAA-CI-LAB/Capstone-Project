"""Unit & headless WebGL tests for 3D domain harness upgrades."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.browser_tool import inspect_web_page
from harness.llm_client import OpenAIStreamClient
from harness.prompts_3d import BUILDER_3D_SYSTEM_PROMPT
from harness.sandbox import SandboxError, WorkspaceSandbox
from harness.tracer import TraceLogger
from harness.tools import ToolRegistry
from harness.vlm_critic import VLMVisualCritic, _parse_critique_json


class _MockVLMHandler(BaseHTTPRequestHandler):
    saw_image_url = False

    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        if self.path == "/metrics":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"vllm:prefix_cache_hits_total 0\nvllm:prefix_cache_queries_total 10\n")

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8")
        payload = json.loads(body)
        for msg in payload.get("messages", []):
            content = msg.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        _MockVLMHandler.saw_image_url = True
        critique = json.dumps({
            "passed": True,
            "score": 9,
            "summary": "Clean golden landmark silhouette with clear lighting.",
            "defects": [],
            "fixes": [],
        })
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for chunk in (
            {"id": "chatcmpl-vlm-1", "choices": [{"delta": {"content": critique}}]},
            {"id": "chatcmpl-vlm-1", "choices": [], "usage": {"prompt_tokens": 520, "completion_tokens": 42}},
        ):
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")


class ThreeDHarnessTest(unittest.TestCase):
    def test_visual_review_preserves_fractional_score_and_verdict(self):
        for score, verdict in ((6.5, False), (8.75, True), (9, False)):
            item = {"passed": verdict, "score": score, "summary": "review",
                    "defects": ["occluded podium"], "fixes": ["raise the camera"]}
            self.assertEqual(_parse_critique_json(json.dumps(item)), item)
        for score in (True, "9", None, 0, -1.2, float("nan"), 11):
            self.assertFalse(_parse_critique_json(json.dumps({"passed": True, "score": score}))["passed"])

    def test_failed_geometry_still_gets_visual_feedback_but_cannot_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            sandbox = WorkspaceSandbox(tmp, allow_sdk=True, sdk_part="roof")
            critic = Mock()
            critic.review.return_value = {"ok": True, "passed": True}
            registry = ToolRegistry(sandbox, vlm_critic=critic, auto_vlm_review=True)
            rendered = {"ok": True, "total_triangles": 300,
                        "screenshots": ["render.png"],
                        "views": {"gallery": {"app_state": {"errors": ["open seam"]}}}}
            with patch("harness.tools.inspect_web_page", return_value=rendered):
                report, rc, _, _ = registry.execute("inspect_page", {})
                self.assertEqual(rc, 1)
                self.assertEqual(json.loads(report)["geometry_errors"], ["open seam"])
                self.assertEqual(next(iter(json.loads(report))), "geometry_errors")
                self.assertFalse(registry.reviewed)
                self.assertEqual(critic.review.call_args.kwargs["geo_summary"]["geometry_errors"], ["open seam"])
                rendered["total_triangles"] = 0
                registry.execute("inspect_page", {})
                self.assertEqual(critic.review.call_count, 1)
                rendered["total_triangles"] = 300
                rendered["views"]["gallery"]["app_state"]["errors"].clear()
                self.assertEqual(registry.execute("inspect_page", {})[1], 0)
                self.assertTrue(registry.reviewed)

    def test_vendor_dir_is_read_only_in_sandbox(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            sb = WorkspaceSandbox(ws)
            with self.assertRaises(SandboxError):
                sb.resolve_write_path("product/vendor/three.module.min.js")
            ok_path = sb.resolve_write_path("product/js/main.js")
            self.assertTrue(ok_path.is_relative_to(ws / "product"))

    def test_3d_prompt_contains_hierarchy_and_rules(self):
        self.assertIn("L0 Site", BUILDER_3D_SYSTEM_PROMPT)
        self.assertIn("inspect_page", BUILDER_3D_SYSTEM_PROMPT)
        self.assertIn("product/vendor/", BUILDER_3D_SYSTEM_PROMPT)

    def test_headless_webgl_inspector_geometric_and_visual_checks(self):
        vendor_three = ROOT / "product/vendor/three.module.min.js"
        if not vendor_three.is_file():
            self.skipTest("Local Three.js vendor file not present")
        with tempfile.TemporaryDirectory() as tmp:
            prod = Path(tmp) / "product"
            (prod / "vendor").mkdir(parents=True)
            shutil.copy2(vendor_three, prod / "vendor/three.module.min.js")
            (prod / "index.html").write_text(
                """<!doctype html><html><body style="margin:0;overflow:hidden">
<script type="importmap">{"imports":{"three":"./vendor/three.module.min.js"}}</script>
<script type="module">
import * as THREE from 'three';
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x162440);
const camera = new THREE.PerspectiveCamera(50, 1280/720, 0.1, 500);
const p = parseFloat(new URLSearchParams(location.search).get('p') || '0');
camera.position.set(p * 12, 8, 22 - p * 6);
camera.lookAt(0, 4, 0);
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(1280, 720);
document.body.appendChild(renderer.domElement);
scene.add(new THREE.AmbientLight(0xffffff, 1.0));
const grp = new THREE.Group();
const mesh = new THREE.Mesh(new THREE.BoxGeometry(6, 8, 6), new THREE.MeshStandardMaterial({ color: 0xe0a830 }));
mesh.name = 'taihe_hall';
mesh.position.y = 4;
grp.add(mesh);
scene.add(grp);
window.__THREE = THREE;
window.__renderer = renderer;
window.__scene = scene;
window.__camera = camera;
window.__landmarks = { demo_tower: grp };
window.__app = { getState: () => ({ progress: p, chapter: p < 0.5 ? 'start' : 'end', target: [0, 4, 0] }) };
renderer.render(scene, camera);
window.__sceneReady = true;
</script></body></html>""",
                encoding="utf-8",
            )
            res = inspect_web_page(prod, Path(tmp) / "shots", positions=[0.0, 1.0])
            self.assertTrue(res["ok"], res)
            self.assertTrue(res["has_canvas"])
            self.assertIn("demo_tower", res["landmarks"])
            first = res["views"]["p000"]
            self.assertEqual(first["viewport"], [1280, 720])
            self.assertEqual(first["canvas"], [1280, 720])
            self.assertEqual(first["webgl"], {"available": True, "lost": False, "error": 0})
            self.assertEqual(first["performance"]["drawCalls"], 1)
            self.assertEqual(first["performance"]["renderedFrames"], 0)
            self.assertEqual(first["fps"], 0)
            self.assertGreater(first["performance"]["animationFrames"], 0)
            probe = first["projected"]["taihe_hall"]
            self.assertEqual(probe["size"], [6, 8, 6])
            self.assertEqual(probe["inFrame"], 1)
            self.assertEqual(probe["invalid"], 0)
            self.assertLess(probe["rect"][0], .5)
            self.assertGreater(probe["rect"][2], .5)
            lm = res["landmarks"]["demo_tower"]
            self.assertEqual(lm["mesh_count"], 1)
            self.assertAlmostEqual(lm["ground_gap"], 0.0, places=1)
            self.assertGreater(lm["in_frustum_ratio"], 0.5)
            self.assertGreater(res["mean_inter_view_diff"], 1.0)
            phone = inspect_web_page(prod, Path(tmp) / "shots", positions=[0.0], portrait=True)
            self.assertTrue(phone["ok"], phone)
            frame = phone["views"]["p000"]
            self.assertEqual(frame["viewport"], [390, 844])
            self.assertTrue(frame["screenshot"].endswith("_portrait.png"))
            # The static test fixture intentionally has a fixed-size renderer.
            self.assertNotEqual(frame["canvas"], frame["viewport"])

    def test_vlm_visual_critic_sends_image_url_and_logs_trace(self):
        from PIL import Image

        _MockVLMHandler.saw_image_url = False
        srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockVLMHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                shot = Path(tmp) / "shot_overview.png"
                Image.new("RGB", (640, 360), (40, 90, 160)).save(shot)
                base_url = f"http://127.0.0.1:{srv.server_port}/v1"
                client = OpenAIStreamClient(base_url=base_url, model="qwen3.8-27b")
                tracer = TraceLogger(Path(tmp) / "traces", run_id="vlm-test", module="m1-foundation", base_url=base_url)
                critic = VLMVisualCritic(client, tracer=tracer)
                res = critic.review([shot], step=3, focus="Check opening", geo_summary={"views": {
                    "p100": {"query": "?p=1", "screenshot": str(shot),
                             "app_state": {"progress": .02, "mode": "dusk"}},
                    "p050": {"query": "?p=.5", "screenshot": "other.png", "app_state": {"progress": .5}}}})
                request = json.loads(next(tracer.msgs_dir.glob("*.json")).read_text(encoding="utf-8"))
                intro = request["messages"][-1]["content"][0]["text"]
                self.assertIn("empty plots", intro)
                self.assertIn("?p=1", intro)
                self.assertIn('"progress": 0.02', intro)
                self.assertNotIn("other.png", intro)
                self.assertTrue(res["ok"], res)
                self.assertTrue(_MockVLMHandler.saw_image_url)
                self.assertTrue(res["passed"])
                self.assertEqual(res["score"], 9)
                self.assertEqual(res["request_id"], "chatcmpl-vlm-1")
                events = [json.loads(l) for l in tracer.trace_path.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(events[0]["type"], "vlm_review")
                self.assertEqual(events[0]["request_id"], "chatcmpl-vlm-1")
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
