"""Zero-GPU unit tests for sandbox, tracer, llm_client, and context."""

from __future__ import annotations

import json, os, sys, tempfile, threading, time, unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.context import compact_messages, truncate_text
from harness.llm_client import OpenAIStreamClient
from harness.loop import RunConfig, output_budget
from harness.sandbox import SandboxError, WorkspaceSandbox
from harness.tracer import TraceLogger


class TestOutputBudget(unittest.TestCase):
    def test_dense_tool_arguments_fit_server_window(self):
        config = RunConfig()
        # The long palace turn was estimated at 22,206 tokens but actually
        # crossed 24,576 before reserving the old fixed 8,192-token response.
        history = [{"role": "tool", "content": "x" * 64360}]
        allowance = output_budget(config, history, 24500)
        self.assertGreaterEqual(allowance, 3000)
        self.assertLess(allowance + 25000, config.model_max_len)
        self.assertLess(output_budget(config, [], 28400), 3500)
        self.assertEqual(output_budget(config, [], 0), config.max_output_tokens)
        self.assertEqual(output_budget(RunConfig(max_output_tokens=256), history, 0), 256)


class _MockHandler(BaseHTTPRequestHandler):
    hits = 0
    queries = 0

    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        if self.path == "/metrics":
            body = f"vllm:prefix_cache_hits_total {_MockHandler.hits}\nvllm:prefix_cache_queries_total {_MockHandler.queries}\n".encode()
            self.send_response(200); self.end_headers(); self.wfile.write(body)

    def do_POST(self):
        _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        _MockHandler.hits += 8
        _MockHandler.queries += 10
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        chunks = [
            {"id": "chatcmpl-test1", "choices": [{"delta": {"content": "Plan "}}]},
            {"id": "chatcmpl-test1", "choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "read_", "arguments": "{\"path\":"}}]}}]},
            {"id": "chatcmpl-test1", "choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "file", "arguments": "\"tasks/m1.md\"}"}}]}}]},
            {"id": "chatcmpl-test1", "choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 20}},
        ]
        for c in chunks:
            self.wfile.write(f"data: {json.dumps(c)}\n\n".encode())
            self.wfile.flush(); time.sleep(0.01)
        self.wfile.write(b"data: [DONE]\n\n")


class FoundationTest(unittest.TestCase):
    def test_sandbox_isolation_and_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "tasks").mkdir()
            (ws / "tasks/spec.md").write_text("read-only", encoding="utf-8")
            sb = WorkspaceSandbox(ws, cmd_timeout=1)
            self.assertEqual(sb.resolve_read_path("tasks/spec.md").read_text(), "read-only")
            with self.assertRaises(SandboxError):
                sb.resolve_write_path("tasks/spec.md")
            with self.assertRaises(SandboxError):
                sb.resolve_write_path("../escape.txt")
            before = sb.snapshot_files()
            p = sb.resolve_write_path("product/index.html")
            p.write_text("<h1>ok</h1>", encoding="utf-8")
            self.assertEqual(sb.diff_snapshots(before, sb.snapshot_files()), ["product/index.html"])
            res = sb.run_shell("sleep 5", timeout=1)
            self.assertTrue(res.timed_out)
            self.assertEqual(res.returncode, -1)

    def test_stream_client_tracer_and_context(self):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        old_proxy = os.environ.get("HTTP_PROXY")
        os.environ["HTTP_PROXY"] = "http://127.0.0.1:1"
        try:
            with tempfile.TemporaryDirectory() as tmp:
                base = f"http://127.0.0.1:{srv.server_port}/v1"
                tracer = TraceLogger(Path(tmp) / "traces", "run-test-1", module="m1", base_url=base)
                client = OpenAIStreamClient(base_url=base, model="qwen3.8-27b")
                resp = client.chat([{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}])
                self.assertEqual(resp.request_id, "chatcmpl-test1")
                self.assertEqual(resp.tool_calls[0]["function"]["name"], "read_file")
                self.assertIsNotNone(resp.ttft_ms)
                tracer.log_llm(step=1, request_id=resp.request_id, start=resp.start_iso, end=resp.end_iso,
                               messages=[{"role": "user", "content": "hi"}], tools=None, output=resp.message,
                               usage=resp.usage, ttft_ms=resp.ttft_ms, tpot_ms=resp.tpot_ms, e2e_ms=resp.e2e_ms)
                tracer.log_tool(step=1, tool="write_file", args={"path": "product/a.js"}, result="ok",
                                exit_code=0, duration_ms=5, files_changed=["product/a.js"])
                svc = tracer.log_finish(status="ok", reason="done", steps=1, prompt_tokens=100, completion_tokens=20, duration_ms=50)
                self.assertAlmostEqual(svc["prefix_cache_hit_rate"], 0.8)
                self.assertTrue((Path(tmp) / "traces/run-test-1/msgs/0001.json").exists())
                self.assertEqual(len((Path(tmp) / "traces/run-test-1/trace.jsonl").read_text().splitlines()), 3)
        finally:
            if old_proxy is None:
                os.environ.pop("HTTP_PROXY", None)
            else:
                os.environ["HTTP_PROXY"] = old_proxy
            srv.shutdown(); srv.server_close()
        self.assertIn("truncated", truncate_text("x" * 200, max_chars=50))
        msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}] + [
            {"role": "tool", "content": "A" * 500} for _ in range(8)
        ]
        compacted = compact_messages(msgs, max_tokens=100, keep_recent_tools=2, summarizer=lambda m: "sum")
        self.assertLess(len(compacted), len(msgs))
