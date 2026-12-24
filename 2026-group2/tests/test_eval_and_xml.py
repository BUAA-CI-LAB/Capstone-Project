"""Zero-GPU tests for Qwen3 XML fallback, KeywordChunkMemory, and eval adapters."""

from __future__ import annotations

import json, sys, tempfile, threading, time, unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.appworld_adapter import AppWorldRunner
from eval.memory_rag import KeywordChunkMemory
from eval.odyssey_adapter import OdysseyBenchRunner, sanitize_odyssey_task
from harness.llm_client import OpenAIStreamClient
from harness.tracer import TraceLogger, now_iso, real_monotonic, summarize_vllm_metrics


class _EvalMockHandler(BaseHTTPRequestHandler):
    mode = "odyssey"
    step = 0

    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"vllm:prefix_cache_queries_total 0\n")

    def do_POST(self):
        _EvalMockHandler.payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _EvalMockHandler.step += 1
        s = _EvalMockHandler.step
        if _EvalMockHandler.mode == "xml":
            delta = {"content": "Checking\n<tool_call>\n<function=read_file>\n<parameter=path>\ntasks/m1.md\n</parameter>\n</function>\n</tool_call>"}
        elif _EvalMockHandler.mode == "odyssey":
            if s == 1:
                delta = {"tool_calls": [{"index": 0, "id": "o1", "function": {"name": "search_memory", "arguments": "{\"query\": \"Alice 报告\"}"}}]}
            elif s == 2:
                delta = {"tool_calls": [{"index": 0, "id": "o2", "function": {"name": "office_action", "arguments": "{\"action\": {\"app\": \"email\", \"to\": \"Alice\"}}"}}]}
            else:
                delta = {"content": "Odyssey done."}
        else:
            if s == 1:
                delta = {"tool_calls": [{"index": 0, "id": "a1", "function": {"name": "execute_python", "arguments": "{\"code\": \"apis.supervisor.complete_task(answer='42')\"}"}}]}
            else:
                delta = {"content": "AppWorld done."}
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        self.wfile.write(f"data: {json.dumps({'id': f'chatcmpl-e{s}', 'choices': [{'delta': delta}]})}\n\n".encode())
        self.wfile.write(f"data: {json.dumps({'id': f'chatcmpl-e{s}', 'choices': [], 'usage': {'prompt_tokens': 40, 'completion_tokens': 10}})}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


class EvalAndXmlTest(unittest.TestCase):
    def test_xml_fallback_rag_and_eval_runners(self):
        mem = KeywordChunkMemory([{"day": 1, "msg": "给 Alice 发送 project_summary.docx"}, {"day": 2, "msg": "天气晴朗"}])
        self.assertIn("Alice", mem.search("Alice 报告"))
        clean = sanitize_odyssey_task({"query_sentence": "do it", "username": "Bob", "ground_truth_memory": "secret", "evaluation": {}})
        self.assertEqual(set(clean.keys()), {"query_sentence", "username"})

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _EvalMockHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            base = f"http://127.0.0.1:{srv.server_port}/v1"
            client = OpenAIStreamClient(base_url=base, model="qwen3.8-27b")
            _EvalMockHandler.mode, _EvalMockHandler.step = "xml", 0
            resp = client.chat([{"role": "user", "content": "hi"}])
            self.assertEqual(resp.tool_calls[0]["function"]["name"], "read_file")
            self.assertEqual(json.loads(resp.tool_calls[0]["function"]["arguments"]), {"path": "tasks/m1.md"})

            with tempfile.TemporaryDirectory() as tmp:
                class _FakeEnv:
                    def step(self, action): return {"ok": True, "done": True, "action": action}
                _EvalMockHandler.mode, _EvalMockHandler.step = "odyssey", 0
                res_o = OdysseyBenchRunner(client, TraceLogger(tmp, "ody-1", "ody", base)).run(
                    {"query_sentence": "send to Alice", "ground_truth_memory": "hidden"}, [{"msg": "Alice 报告"}], _FakeEnv(),
                )
                self.assertEqual(res_o["status"], "completed")

                class _FakeWorld:
                    class task:
                        instruction = "Return 42"
                        supervisor = {"name": "Bob"}
                    done = False
                    def execute(self, code): self.done = True; return "submitted 42"
                    def task_completed(self): return self.done
                _EvalMockHandler.mode, _EvalMockHandler.step = "appworld", 0
                res_a = AppWorldRunner(client, TraceLogger(tmp, "app-1", "app", base), max_tokens=3072).run(_FakeWorld())
                self.assertEqual(_EvalMockHandler.payload["max_tokens"], 3072)
                self.assertEqual(res_a["status"], "completed")
                self.assertTrue((Path(tmp) / "app-1/trace.jsonl").exists())

                class _ErrWorld:
                    class task:
                        instruction = "Fail once then finish"
                        supervisor = {"name": "Bob"}
                    calls = 0
                    def execute(self, code):
                        self.calls += 1
                        if self.calls == 1:
                            return "Execution failed. Traceback: " + ("x" * 200)
                        return "ok"
                    def task_completed(self): return self.calls >= 2
                _EvalMockHandler.mode, _EvalMockHandler.step = "appworld", 0
                res_e = AppWorldRunner(client, TraceLogger(tmp, "app-err", "app", base), max_tool_chars=80).run(_ErrWorld())
                self.assertEqual(_EvalMockHandler.payload["max_tokens"], 4096)
                self.assertEqual(res_e["status"], "completed")
                tool_ev = [json.loads(l) for l in (Path(tmp) / "app-err/trace.jsonl").read_text().splitlines() if '"tool"' in l][0]
                self.assertEqual(tool_ev["exit_code"], 1)
                self.assertIn("truncated", tool_ev["result"])
        finally:
            srv.shutdown(); srv.server_close()

    def test_real_clock_and_vllm_metrics_summary(self):
        with patch.object(time, "perf_counter", return_value=0.0):
            t0 = real_monotonic()
            time.sleep(0.02)
            self.assertGreater(real_monotonic() - t0, 0.01)
            self.assertTrue(now_iso().startswith("2026-"))
        summary = summarize_vllm_metrics(
            {"vllm:prefix_cache_hits_total": 100.0, "vllm:prefix_cache_queries_total": 200.0},
            {
                "vllm:prefix_cache_hits_total": 300.0, "vllm:prefix_cache_queries_total": 450.0,
                "vllm:request_success_total": 10.0, "vllm:time_to_first_token_seconds_sum": 5.0,
                "vllm:time_to_first_token_seconds_count": 10.0, "vllm:request_time_per_output_token_seconds_sum": 1.0,
                "vllm:request_time_per_output_token_seconds_count": 10.0, "vllm:e2e_request_latency_seconds_sum": 20.0,
                "vllm:e2e_request_latency_seconds_count": 10.0, "vllm:generation_tokens_total": 200.0,
            },
        )
        self.assertAlmostEqual(summary["prefix_cache_hit_rate"], 0.8)
        self.assertEqual(summary["mean_ttft_ms"], 500.0)
        self.assertEqual(summary["mean_tpot_ms"], 100.0)
        self.assertEqual(summary["output_throughput_tok_per_s"], 10.0)
