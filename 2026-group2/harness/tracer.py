"""Two-layer JSONL trace logger linking Agent calls and vLLM service metrics."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
_METRIC_LINE_RE = re.compile(
    r"^(vllm:[a-zA-Z0-9_]+)(?:\{[^}]*\})?\s+"
    r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)(?=\s|$)"
)


def real_monotonic() -> float:
    """Monotonic clock immune to freezegun patching time.perf_counter."""
    if hasattr(time, "clock_gettime") and hasattr(time, "CLOCK_MONOTONIC"):
        return time.clock_gettime(time.CLOCK_MONOTONIC)
    return time.perf_counter()


def now_iso() -> str:
    """Wall-clock ISO timestamp immune to freezegun patching datetime.now."""
    if hasattr(time, "clock_gettime") and hasattr(time, "CLOCK_REALTIME"):
        ts = time.clock_gettime(time.CLOCK_REALTIME)
        return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")
    return datetime.now().astimezone().isoformat(timespec="seconds")


def build_opener(url: str) -> urllib.request.OpenerDirector:
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    if host in _LOCAL_HOSTS:
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


def scrape_vllm_metrics(
    base_url: str, timeout: float = 2.0, *, raw_path: Path | None = None,
) -> dict[str, float]:
    """Save exact /metrics bytes before aggregating counters across labels."""
    if not base_url:
        return {}
    parsed = urllib.parse.urlsplit(base_url)
    if not parsed.scheme or not parsed.netloc:
        return {}
    metrics_url = f"{parsed.scheme}://{parsed.netloc}/metrics"
    totals: dict[str, float] = {}
    try:
        opener = build_opener(metrics_url)
        with opener.open(urllib.request.Request(metrics_url), timeout=timeout) as resp:
            raw = resp.read()
    except (OSError, ValueError):
        return {}
    if raw_path is not None:
        with raw_path.open("xb") as f:
            f.write(raw)
    for line in raw.decode("utf-8", errors="replace").splitlines():
        m = _METRIC_LINE_RE.match(line)
        if m and not m.group(1).endswith(("_bucket", "_created")):
            name, val = m.group(1), float(m.group(2))
            if math.isfinite(val):
                totals[name] = totals.get(name, 0.0) + val
    return totals


def summarize_vllm_metrics(before: dict[str, float], after: dict[str, float]) -> dict[str, Any]:
    """Compute clean vLLM metric deltas, prefix-cache hit rate, and mean latencies."""
    # A failed initial scrape must not turn the server's entire uptime into a run.
    delta = {k: round(after[k] - before.get(k, 0.0), 6) for k in after} if before else {}
    counters_reset = any(v < 0 for k, v in delta.items() if k.endswith(("_total", "_count")))
    if not delta or counters_reset:
        return {
            "metrics_status": "counter_reset" if counters_reset else "missing_snapshot",
            "prefix_cache_hit_rate": None, "prefix_cache_hits": None, "prefix_cache_queries": None,
            "prefill_kv_computed_tokens": None, "requests": None, "mean_ttft_ms": None,
            "mean_tpot_ms": None, "mean_e2e_ms": None, "output_throughput_tok_per_s": None,
            "delta": delta,
        }
    hits = delta.get("vllm:prefix_cache_hits_total", delta.get("vllm:prefix_cache_hits", 0.0))
    queries = delta.get("vllm:prefix_cache_queries_total", delta.get("vllm:prefix_cache_queries", 0.0))
    reqs = delta.get("vllm:request_success_total", 0.0)
    ttft_sum = delta.get("vllm:time_to_first_token_seconds_sum", 0.0)
    ttft_cnt = delta.get("vllm:time_to_first_token_seconds_count", 0.0)
    tpot_sum = delta.get("vllm:request_time_per_output_token_seconds_sum", 0.0)
    tpot_cnt = delta.get("vllm:request_time_per_output_token_seconds_count", 0.0)
    e2e_sum = delta.get("vllm:e2e_request_latency_seconds_sum", 0.0)
    e2e_cnt = delta.get("vllm:e2e_request_latency_seconds_count", 0.0)
    gen_toks = delta.get("vllm:generation_tokens_total", 0.0)
    return {
        "metrics_status": "ok",
        "prefix_cache_hit_rate": round(hits / queries, 4) if queries > 0 else None,
        "prefix_cache_hits": round(hits, 1),
        "prefix_cache_queries": round(queries, 1),
        "prefill_kv_computed_tokens": round(delta.get("vllm:request_prefill_kv_computed_tokens_sum", 0.0), 1),
        "requests": int(reqs),
        "mean_ttft_ms": round(ttft_sum / ttft_cnt * 1000, 2) if ttft_cnt > 0 else None,
        "mean_tpot_ms": round(tpot_sum / tpot_cnt * 1000, 2) if tpot_cnt > 0 else None,
        "mean_e2e_ms": round(e2e_sum / e2e_cnt * 1000, 2) if e2e_cnt > 0 else None,
        "output_throughput_tok_per_s": round(gen_toks / e2e_sum, 2) if e2e_sum > 0 else None,
        "delta": delta,
    }


def _engine_rss(server_pid: int) -> dict[int, int]:
    """Traverse only the configured user's service process tree. Values are KiB."""
    pending = [server_pid]
    rss = {}
    while pending:
        pid = pending.pop()
        proc = Path("/proc") / str(pid)
        try:
            if pid in rss or proc.stat().st_uid != os.getuid():
                continue
            fields = (proc / "status").read_text().splitlines()
            rss[pid] = next(int(s.split()[1]) for s in fields if s.startswith("VmRSS:"))
            # A worker may have been launched from a non-main thread.
            for path in (proc / "task").glob("*/children"):
                try:
                    pending.extend(map(int, path.read_text().split()))
                except OSError:
                    continue  # Thread exited during sampling.
        except (OSError, StopIteration, ValueError):
            continue
    return rss


def _gpu_mib(pids: set[int]) -> int | None:
    """Use per-process NVML data, never another group's GPU or the device total."""
    if not pids:
        return None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2, check=True,
        )
        sizes = []
        for line in result.stdout.splitlines():
            pid, _, value = line.partition(",")
            if pid.strip().isdigit() and int(pid) in pids:
                sizes.append(int(value))
        return sum(sizes) if sizes else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _system_used_mib() -> float | None:
    try:
        lines = Path("/proc/meminfo").read_text().splitlines()
        kib = {s.split(":")[0]: int(s.split()[1]) for s in lines if s.startswith(("MemTotal:", "MemAvailable:"))}
        return round((kib["MemTotal"] - kib["MemAvailable"]) / 1024, 2)
    except (OSError, KeyError, ValueError):
        return None


class _MemorySampler:
    """Measure simultaneous tree sums. GB10 shares CPU/GPU memory, so don't add the columns."""

    def __init__(self, run_dir: Path) -> None:
        value = os.environ.get("HARNESS_SERVER_PID", "")
        self.pid = int(value) if value.isdecimal() else None
        self.path = run_dir / "memory.jsonl"
        self.peaks = dict.fromkeys(("engine_gpu_mib", "engine_rss_mib", "system_used_mib"))
        self.samples = 0
        self.stop = threading.Event()
        self.worker = threading.Thread(target=self._run, daemon=True)
        if self.pid:
            self.worker.start()

    def _run(self) -> None:
        while True:
            rss = _engine_rss(self.pid)
            values = {
                "engine_gpu_mib": _gpu_mib(set(rss)),
                "engine_rss_mib": round(sum(rss.values()) / 1024, 2) if rss else None,
                "system_used_mib": _system_used_mib(),
            }
            sample = {"run_id": self.path.parent.name, "time": now_iso(), "pids": sorted(rss), **values}
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(sample) + "\n")
            for k, value in values.items():
                if value is not None:
                    self.peaks[k] = max(self.peaks[k] or 0, value)
            self.samples += 1
            if self.stop.wait(1.0):
                break

    def finish(self) -> dict[str, Any]:
        self.stop.set()
        if self.pid:
            self.worker.join()
        return {
            "server_pid": self.pid, "memory_samples": self.samples,
            **{"peak_" + k: value for k, value in self.peaks.items()},
        }


def _client_stats(requests: list[dict]) -> dict[str, Any]:
    """Nearest-rank quantiles of valid streaming samples, separate from server means."""
    result = {"attempts": len(requests)}
    for key in ("ttft_ms", "tpot_ms"):
        values = sorted(r[key] for r in requests if r.get(key) is not None and r[key] > 0)
        result[key + "_samples"] = len(values)
        for q in (50, 95):
            result[f"{key}_p{q}"] = values[math.ceil(len(values) * q / 100) - 1] if values else None
    measured = [r for r in requests if r.get("e2e_ms") and r.get("usage", {}).get("completion_tokens")]
    ms = sum(r["e2e_ms"] for r in measured)
    tokens = sum(r["usage"]["completion_tokens"] for r in measured)
    result["output_throughput_tok_per_s"] = round(1000 * tokens / ms, 2) if ms else None
    return result


class TraceLogger:
    """Writes per-step JSONL trace records and snapshots long message payloads."""

    def __init__(self, traces_root: str | Path, run_id: str, module: str = "default", base_url: str = "") -> None:
        self.run_id = run_id
        self.module = module
        self.base_url = base_url
        if not run_id or run_id in {".", ".."} or Path(run_id).name != run_id:
            raise ValueError("Run ID must be a single directory name")
        self.run_dir = Path(traces_root).resolve() / run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if self.run_dir.is_symlink() or any(self.run_dir.iterdir()):
            raise FileExistsError(f"Refusing to overwrite trace directory {self.run_dir}")
        self.msgs_dir = self.run_dir / "msgs"
        self.msgs_dir.mkdir()
        self.trace_path = self.run_dir / "trace.jsonl"
        self.service_path = self.run_dir / "service.jsonl"
        self.requests: list[dict] = []
        self.start = now_iso()
        self.metrics_before = scrape_vllm_metrics(base_url, raw_path=self.run_dir / "metrics_before.prom")
        self.memory = _MemorySampler(self.run_dir)

    def _append(self, record: dict[str, Any]) -> None:
        with self.trace_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        if "request_id" in record:
            keys = ("type", "step", "request_id", "start", "end", "ttft_ms", "tpot_ms", "e2e_ms", "usage")
            request = {k: record.get(k) for k in keys}
            request["error"] = bool(record.get("error"))
            self.requests.append(request)
            self._service_event(request)

    def _service_event(self, data: dict) -> None:
        with self.service_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"run_id": self.run_id, "module": self.module, **data}, ensure_ascii=False) + "\n")

    def log_llm(
        self, *, step: int, request_id: str, start: str, end: str, messages: list[dict],
        tools: list[dict] | None, output: Any, usage: dict, ttft_ms: float | None,
        tpot_ms: float | None = None, e2e_ms: float | None = None, error: str | None = None,
    ) -> None:
        msg_file = self.msgs_dir / f"{step:04d}.json"
        if msg_file.exists():
            msg_file = self.msgs_dir / f"{step:04d}-{time.time_ns()}.json"
        msg_file.write_text(json.dumps({"messages": messages, "tools": tools}, ensure_ascii=False, indent=2), encoding="utf-8")
        self._append({
            "type": "llm", "run_id": self.run_id, "module": self.module, "step": step,
            "request_id": request_id, "start": start, "end": end,
            "messages": f"traces/{self.run_id}/msgs/{msg_file.name}", "output": output,
            "usage": usage, "ttft_ms": ttft_ms, "tpot_ms": tpot_ms, "e2e_ms": e2e_ms, "error": error,
        })

    def log_tool(
        self, *, step: int, tool: str, args: dict, result: str,
        exit_code: int, duration_ms: int, files_changed: list[str],
    ) -> None:
        self._append({
            "type": "tool", "run_id": self.run_id, "module": self.module, "step": step,
            "tool": tool, "args": args, "result": result, "exit_code": exit_code,
            "duration_ms": duration_ms, "files_changed": files_changed,
        })

    def log_vlm(
        self, *, step: int, request_id: str, start: str, end: str,
        screenshots: list[str], focus: str, output: str, critique: dict[str, Any] | None,
        usage: dict, ttft_ms: float | None, tpot_ms: float | None = None,
        e2e_ms: float | None = None, error: str | None = None,
    ) -> None:
        self._append({
            "messages": getattr(self, "vlm_input_path", None),
            "type": "vlm_review", "run_id": self.run_id, "module": self.module, "step": step,
            "request_id": request_id, "start": start, "end": end,
            "screenshots": screenshots, "focus": focus, "output": output,
            "critique": critique, "usage": usage,
            "ttft_ms": ttft_ms, "tpot_ms": tpot_ms, "e2e_ms": e2e_ms, "error": error,
        })

    def log_finish(
        self, *, status: str, reason: str, steps: int,
        prompt_tokens: int, completion_tokens: int, duration_ms: int,
    ) -> dict[str, Any]:
        after = scrape_vllm_metrics(self.base_url, raw_path=self.run_dir / "metrics_after.prom")
        summary = summarize_vllm_metrics(self.metrics_before, after)
        hit_rate = summary["prefix_cache_hit_rate"]
        client = _client_stats(self.requests)
        count = summary["delta"].get("vllm:request_success_total")
        linked = {
            "start": self.start, "end": now_iso(), "client": client, **self.memory.finish(),
            "request_count_matches": count == len(self.requests) if count is not None else None,
        }
        service_data = {
            "run_id": self.run_id, "module": self.module, **linked,
            "before": self.metrics_before, "after": after, **summary,
        }
        with (self.run_dir / "service_metrics.json").open("x", encoding="utf-8") as f:
            json.dump(service_data, f, ensure_ascii=False, indent=2)
        self._service_event({
            "type": "run", **linked, "metrics_file": "service_metrics.json",
            **{k: v for k, v in summary.items() if k != "delta"},
        })
        self._append({
            "type": "finish", "run_id": self.run_id, "module": self.module, "status": status,
            "reason": reason, "steps": steps, "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens, "duration_ms": duration_ms, "prefix_cache_hit_rate": hit_rate,
        })
        return service_data
