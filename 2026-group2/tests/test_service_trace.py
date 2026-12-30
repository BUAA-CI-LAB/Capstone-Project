"""Service accounting checks using synthetic Prometheus exports and process IDs."""

from __future__ import annotations

import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harness.tracer import TraceLogger, _gpu_mib, scrape_vllm_metrics, summarize_vllm_metrics


class ServiceTraceTest(unittest.TestCase):
    def test_signed_exponents_and_truncated_samples(self):
        samples = (
            b'vllm:latency_sum{engine="0"} 9.343959391117096e-05\n'
            b'vllm:tokens_total 1.01E+06 123456\n'
            b'vllm:delta -.25e2\nvllm:broken 2e\nvllm:broken 3.14abc\n'
            b'vllm:unavailable +Inf\nvllm:unavailable NaN\n'
        )
        with patch("harness.tracer.build_opener") as opener:
            opener.return_value.open.return_value = io.BytesIO(samples)
            totals = scrape_vllm_metrics("http://127.0.0.1:8102/v1")
        self.assertEqual(totals, {"vllm:latency_sum": 9.343959391117096e-05,
                                  "vllm:tokens_total": 1010000, "vllm:delta": -25.0})

    def test_request_linkage_raw_snapshots_and_isolated_memory(self):
        before = (
            b'# HELP sample untouched\n'
            b'vllm:prefix_cache_queries_total{model="a"} 30\n'
            b'vllm:prefix_cache_hits_total{model="a"} 20\n'
            b'vllm:request_success_total{finished_reason="stop"} 8\n'
        )
        after = (
            b'vllm:prefix_cache_queries_total{model="a"} 40\n'
            b'vllm:prefix_cache_hits_total{model="a"} 27\n'
            b'vllm:request_success_total{finished_reason="stop"} 9\n'
            b'vllm:request_success_total{finished_reason="tool_calls"} 1\n'
            b'vllm:time_to_first_token_seconds_bucket{le="+Inf"} 10\n'
            b'vllm:generation_tokens_total 23\nvllm:e2e_request_latency_seconds_sum 2\n'
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, HARNESS_SERVER_PID="123"),
            patch("harness.tracer.build_opener") as opener,
            patch("harness.tracer._engine_rss", return_value={123: 1024, 456: 512}),
            patch("harness.tracer._system_used_mib", return_value=2048),
            patch("harness.tracer.subprocess.run") as runner,
        ):
            opener.return_value.open.side_effect = [io.BytesIO(before), io.BytesIO(after)]
            runner.return_value.stdout = "987, 22000\n456, 100\n123, 50\n"
            tracer = TraceLogger(tmp, "run", "m1", "http://127.0.0.1:8102/v1")
            common = dict(step=1, start="start", end="end", usage={"completion_tokens": 10},
                          tpot_ms=100, e2e_ms=1000, output="private")
            tracer.log_llm(**common, request_id="chatcmpl-a", messages=[], tools=None, ttft_ms=1)
            tracer.log_vlm(**common, request_id="chatcmpl-b", screenshots=[], focus="", critique={}, ttft_ms=10)
            summary = tracer.log_finish(status="completed", reason="ok", steps=1, prompt_tokens=0,
                                        completion_tokens=20, duration_ms=2200)
            self.assertEqual((tracer.run_dir / "metrics_before.prom").read_bytes(), before)
            self.assertEqual((tracer.run_dir / "metrics_after.prom").read_bytes(), after)
            self.assertNotIn("vllm:time_to_first_token_seconds_bucket", summary["after"])
            self.assertTrue(summary["request_count_matches"])
            self.assertEqual(summary["prefix_cache_hit_rate"], 0.7)
            self.assertEqual(summary["output_throughput_tok_per_s"], 11.5)
            self.assertEqual(summary["client"]["output_throughput_tok_per_s"], 10)
            self.assertEqual(summary["client"]["ttft_ms_p50"], 1)
            self.assertEqual(summary["client"]["ttft_ms_p95"], 10)
            self.assertEqual(summary["peak_engine_gpu_mib"], 150)
            self.assertEqual(summary["peak_engine_rss_mib"], 1.5)
            self.assertEqual(summary["peak_system_used_mib"], 2048)
            samples = (tracer.run_dir / "memory.jsonl").read_text().splitlines()
            self.assertEqual(len(samples), summary["memory_samples"])
            self.assertEqual(json.loads(samples[0])["pids"], [123, 456])
            raw = (tracer.run_dir / "service.jsonl").read_text()
            self.assertNotIn("private", raw)
            records = list(map(json.loads, raw.splitlines()))
            self.assertEqual([r.get("request_id") for r in records], ["chatcmpl-a", "chatcmpl-b", None])
            self.assertEqual(records[-1]["type"], "run")

    def test_missing_and_reset_observations_do_not_fabricate_rates(self):
        counters = {"vllm:prefix_cache_queries_total": 100, "vllm:prefix_cache_hits_total": 20}
        for before, after, reason in [
            ({}, counters, "missing_snapshot"), (counters, {}, "missing_snapshot"),
            (counters, {**counters, "vllm:prefix_cache_hits_total": 1}, "counter_reset"),
        ]:
            summary = summarize_vllm_metrics(before, after)
            self.assertEqual(summary["metrics_status"], reason)
            self.assertIsNone(summary["prefix_cache_hit_rate"])
            self.assertIsNone(summary["requests"])
        with patch("harness.tracer.subprocess.run") as run:
            run.return_value.stdout = "123, [N/A]\n"
            self.assertIsNone(_gpu_mib({123}))
            run.side_effect = subprocess.TimeoutExpired("nvidia-smi", 2)
            self.assertIsNone(_gpu_mib({123}))

    @patch.dict(os.environ, HARNESS_SERVER_PID="")
    def test_empty_dir_allowed_but_existing_trace_never_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "empty").mkdir()
            trace = TraceLogger(tmp, "empty")
            trace.log_finish(status="failed", reason="timeout", steps=0, prompt_tokens=0,
                             completion_tokens=0, duration_ms=5)
            previous = trace.trace_path.read_bytes()
            with self.assertRaises(FileExistsError):
                TraceLogger(tmp, "empty")
            self.assertEqual(trace.trace_path.read_bytes(), previous)
            with self.assertRaises(ValueError):
                TraceLogger(tmp, "../another")
