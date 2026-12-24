"""End-to-end zero-GPU tests for tools, loop repair, git auto-commit, and CLI."""

from __future__ import annotations

import json, subprocess, sys, tempfile, threading, unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.cli import main as cli_main
from harness.llm_client import LLMResponse
from harness.loop import CodingAgentLoop, RunConfig
from harness.sandbox import WorkspaceSandbox
from harness.tools import ToolRegistry
from harness.tracer import TraceLogger
from unittest.mock import Mock


class _LoopMockHandler(BaseHTTPRequestHandler):
    turn = 0

    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        if self.path == "/metrics":
            body = f"vllm:prefix_cache_hits_total {max(0, _LoopMockHandler.turn - 1) * 10}\nvllm:prefix_cache_queries_total {_LoopMockHandler.turn * 10}\n".encode()
            self.send_response(200); self.end_headers(); self.wfile.write(body)

    def _tc(self, idx: int, call_id: str, name: str, args: dict) -> dict:
        return {"index": idx, "id": call_id, "function": {"name": name, "arguments": json.dumps(args)}}

    def do_POST(self):
        _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        _LoopMockHandler.turn += 1
        t = _LoopMockHandler.turn
        if t == 1:
            delta = {"tool_calls": [
                self._tc(0, "c1", "todo_write", {"items": [{"id": "1", "text": "build scene", "status": "in_progress"}]}),
                self._tc(1, "c2", "write_file", {"path": "tasks/verify.py", "content": "hack"}),
                self._tc(2, "c3", "write_file", {"path": "product/index.html", "content": "<canvas></canvas>\n<!-- placeholder -->"}),
            ]}
        elif t == 2:
            delta = {"content": "Initial draft complete."}
        elif t == 3:
            delta = {"tool_calls": [
                self._tc(0, "c4", "edit_file", {
                    "path": "product/index.html",
                    "search": "<!-- placeholder -->",
                    "replace": "<script>/* THREE ?p= */</script>",
                }),
            ]}
        else:
            delta = {"content": "Fixed and verified."}

        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        for c in (
            {"id": f"chatcmpl-t{t}", "choices": [{"delta": delta}]},
            {"id": f"chatcmpl-t{t}", "choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 15}},
        ):
            self.wfile.write(f"data: {json.dumps(c)}\n\n".encode()); self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")


class AgentLoopTest(unittest.TestCase):
    def test_noop_and_indent_mismatch_do_not_claim_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            tool = ToolRegistry(WorkspaceSandbox(tmp))
            target = "product/sample"
            original = "first\n  second\n"
            self.assertEqual(tool.execute("write_file", dict(path=target,content=original))[1], 0)
            tool.reviewed = True
            for search, replacement, hint in [
                    ("second", "second", "No change"),
                    ("", "text", "non-empty"),
                    ("    second", "third", "line 2")]:
                out, status, changed, _ = tool.execute(
                    "edit_file", dict(path=target,search=search,replace=replacement))
                self.assertNotEqual(status, 0)
                self.assertIn(hint, out)
                self.assertEqual(changed, [])
                self.assertTrue(tool.reviewed)
                self.assertEqual((Path(tmp)/target).read_text(), original)
            self.assertEqual(tool.execute(
                "edit_file", dict(path=target,search="  second",replace="  third"))[1], 0)
            self.assertFalse(tool.reviewed)

    def test_capture_stall_records_every_result_before_closing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tracer = TraceLogger(Path(tmp)/"traces", run_id="slow", module="test", base_url="")
            registry, client = Mock(), Mock()
            registry.schemas = []
            registry.reviewed = False
            registry.execute.return_value = ("Page.screenshot: Timeout", 1, [], 120)
            replies = []
            for i in range(4):
                calls = [{"id": str(i), "type": "function", "function": {
                    "name": "inspect_page", "arguments": "{}"}}]
                replies.append(LLMResponse(f"chatcmpl-{i}",
                    {"role": "assistant", "content": "", "tool_calls": calls}, "", "", calls,
                    {"prompt_tokens": 70, "completion_tokens": 10}, 1, 1, 10,
                    "2026-12-15T00:00:00Z", "2026-12-15T00:00:01Z"))
            client.chat.side_effect = replies
            result = CodingAgentLoop(client=client, sandbox=WorkspaceSandbox(tmp), tracer=tracer,
                                     config=RunConfig(max_steps=8, auto_commit=False), tools=registry).run("view")
            self.assertEqual(result["reason"], "repair_cycle_limit")
            records = [json.loads(line) for line in tracer.trace_path.read_text().splitlines()]
            self.assertEqual([e["type"] for e in records], ["llm", "tool"] * 4 + ["finish"])
            self.assertEqual(records[-1]["status"], "failed")

    def test_desktop_observations_are_user_inputs_and_never_override_the_verifier(self):
        with tempfile.TemporaryDirectory() as tmp:
            notes = Path(tmp) / "notes"
            notes.mkdir()
            (notes / "0001.txt").write_text("Stairs extend below frame.", encoding="utf-8")
            (notes / "0002.txt").write_text("Crown is clear.", encoding="utf-8")
            sandbox = WorkspaceSandbox(tmp)
            sandbox.run_verifier = Mock(side_effect=[
                Mock(output="Checks still failing", returncode=1, duration_ms=20)
                for _ in range(4)])
            client = Mock()
            client.chat.side_effect = [
                LLMResponse(f"chatcmpl-{i}", {"role":"assistant", "content":"check"}, "check", "", [],
                            {"prompt_tokens": 70, "completion_tokens": 10}, 1, 1, 10,
                            "2026-12-15T00:00:00Z", "2026-12-15T00:00:01Z")
                for i in range(4)]
            tracer = TraceLogger(Path(tmp)/"traces", run_id="frames", module="test", base_url="")
            cfg = RunConfig(max_steps=4, verify_cmd="test", auto_commit=False, observation_dir=notes)
            result = CodingAgentLoop(client=client, sandbox=sandbox, tracer=tracer, config=cfg).run("Review")
            self.assertEqual(result["status"], "failed")
            self.assertEqual(sandbox.run_verifier.call_count, 4)
            requests = [json.loads(p.read_bytes())["messages"] for p in sorted(tracer.msgs_dir.glob("*.json"))]
            self.assertEqual(requests[0][-1]["content"], "Review")
            for i in (1, 2):
                self.assertEqual(requests[i][-1], {
                    "role": "user",
                    "content": f"[Desktop QA observation {i}]\n" + (notes / f"{i:04d}.txt").read_text()
                })
            self.assertIn("Checks still failing", requests[3][-1]["content"])
            self.assertEqual(sum(m["content"].startswith("[Desktop QA") for m in requests[3]), 2)

    def test_failed_measurement_survives_visual_review_until_successful_edit(self):
        with tempfile.TemporaryDirectory() as tmp:
            sandbox = WorkspaceSandbox(tmp)
            sandbox.run_verifier = Mock(side_effect=[
                Mock(output="Landing blocked at Z=74.54", returncode=1, duration_ms=20),
                Mock(output="Passed", returncode=0, duration_ms=20)])
            client, registry = Mock(), Mock()
            registry.schemas = []
            registry.reviewed = True
            registry.execute.side_effect = [
                ("Screenshot", 0, [], 2),
                ("No match", 1, [], 1),
                ("Updated", 0, ["product/example"], 1),
                ("Screenshot", 0, [], 2),
            ]

            def reply(i, name):
                calls = [] if not name else [{"id": str(i), "type": "function", "function": {
                    "name": name, "arguments": "{}"}}]
                return LLMResponse(f"chatcmpl-{i}", {"role": "assistant", "content": "", "tool_calls": calls},
                                   "", "", calls, {"prompt_tokens": 70, "completion_tokens": 10},
                                   1, 1, 10, "2026-12-15T00:00:00Z", "2026-12-15T00:00:01Z")
            client.chat.side_effect = [reply(i, action) for i, action in enumerate(
                ["", "inspect_page", "edit_file", "edit_file", "inspect_page", ""], 1)]
            tracer = TraceLogger(Path(tmp)/"traces", run_id="measure", module="test", base_url="")
            outcome = CodingAgentLoop(client=client, sandbox=sandbox, tracer=tracer, tools=registry,
                                      config=RunConfig(max_steps=6, verify_cmd="test", auto_commit=False)).run("repair")
            self.assertEqual(outcome["status"], "completed")
            events = [json.loads(row) for row in tracer.trace_path.read_text().splitlines()]
            shots = [e["result"] for e in events if e.get("tool") == "inspect_page"]
            self.assertEqual(shots, ["Screenshot"] * 2)
            snapshots = [json.loads((tracer.msgs_dir / Path(e["messages"]).name).read_text())["messages"]
                         for e in events if e["type"] == "llm"]
            self.assertEqual(["Z=74.54" in msgs[-1]["content"] for msgs in snapshots[2:]],
                             [True, True, False, False])

    def test_long_read_sequence_offers_one_action_turn_and_restores_lookup(self):
        with tempfile.TemporaryDirectory() as tmp:
            sandbox = WorkspaceSandbox(tmp)
            tracer = TraceLogger(Path(tmp)/"traces", run_id="focus", module="test", base_url="")
            client = Mock()
            def reply(i, name):
                calls = [{"id": str(i), "type": "function", "function": {
                    "name": name, "arguments": json.dumps({"path": f"product/part-{i}"})}}]
                return LLMResponse(f"chatcmpl-{i}", {"role": "assistant", "content": "", "tool_calls": calls},
                                   "", "", calls, {"prompt_tokens": 20, "completion_tokens": 5},
                                   1, 1, 10, "2026-12-16T00:00:00Z", "2026-12-16T00:00:01Z")
            client.chat.side_effect = [reply(i, "edit_file" if i == 11 else "read_file") for i in range(1,13)]
            notes = Path(tmp) / "notes"
            notes.mkdir()
            for n in range(1, 11):
                (notes / f"{n:04d}.txt").write_text(f"View at {n}.")
            cfg = RunConfig(max_steps=12, auto_commit=False, enable_vlm_review=True, observation_dir=notes)
            CodingAgentLoop(client=client, sandbox=sandbox, tracer=tracer, config=cfg).run("Study")
            records = [json.loads(row) for row in tracer.trace_path.read_text().splitlines()]
            snapshots = [json.loads((tracer.msgs_dir/Path(e["messages"]).name).read_text())
                         for e in records if e["type"] == "llm"]
            self.assertEqual(len(snapshots), 12)
            self.assertEqual(snapshots[10]["messages"][-1]["content"],
                             "[Desktop QA observation 10]\nView at 10.")
            self.assertIn("[Harness]", snapshots[10]["messages"][-2]["content"])
            for i, snapshot in enumerate(snapshots, 1):
                names = {s["function"]["name"] for s in snapshot["tools"]}
                self.assertEqual("read_file" in names, i != 11)
                self.assertTrue({"write_file", "edit_file", "inspect_page"} <= names)
                self.assertEqual(snapshot["tools"], client.chat.call_args_list[i-1].kwargs["tools"])
            self.assertFalse(list((Path(tmp)/"product").iterdir()))

    def test_sdk_moves_to_patch_schema_only_after_successful_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            sandbox = WorkspaceSandbox(tmp, allow_sdk=True, sdk_part="bridge")
            tracer = TraceLogger(Path(tmp)/"traces", run_id="patch", module="test", base_url="")
            client = Mock()
            path = "product/vendor/arch/bridge.js"
            def reply(i, name, args):
                calls = [] if not name else [{"id": str(i), "type": "function", "function": {
                    "name": name, "arguments": json.dumps(args)}}]
                return LLMResponse(f"chatcmpl-{i}", {"role": "assistant", "content": "", "tool_calls": calls},
                                   "", "", calls, {"prompt_tokens": 50, "completion_tokens": 10},
                                   1, 1, 10, "2026-12-15T00:00:00Z", "2026-12-15T00:00:01Z")
            client.chat.side_effect = [
                reply(1,"write_file",{"path":"product/vendor/arch/other.js","content":"x"}),
                reply(2,"write_file",{"path":path,"content":"abc"}),
                reply(3,"edit_file",{"path":path,"search":"bc","replace":"yz"}),
                reply(4,None,{})]
            CodingAgentLoop(client=client,sandbox=sandbox,tracer=tracer,
                            config=RunConfig(max_steps=4,auto_commit=False)).run("build")
            turns = [json.loads(row) for row in tracer.trace_path.read_text().splitlines()]
            tools = [{t["function"]["name"] for t in json.loads(
                (tracer.msgs_dir/Path(e["messages"]).name).read_text())["tools"]}
                for e in turns if e["type"]=="llm"]
            self.assertEqual(["write_file" in names for names in tools], [True, True, False, False])
            self.assertTrue(all({"edit_file","inspect_page","read_file","run_shell"} <= names for names in tools))
            self.assertEqual((Path(tmp)/path).read_text(), "ayz")

    def test_repeating_a_successful_edit_flags_a_cycle_without_altering_tool_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            edits = [("a", "b"), ("b", "a")] * 2
            sandbox = WorkspaceSandbox(tmp)
            (Path(tmp) / "product" / "sample").write_text("a")
            tracer = TraceLogger(Path(tmp) / "traces", run_id="cycle", module="test", base_url="")
            client = Mock()
            def turn(i, args=None):
                calls = [] if args is None else [{"id": str(i), "type": "function", "function": {
                    "name": "edit_file", "arguments": json.dumps(args)}}]
                return LLMResponse(f"chatcmpl-{i}", {"role": "assistant", "content": "", "tool_calls": calls},
                                   "", "", calls, {"prompt_tokens": 60, "completion_tokens": 15},
                                   1, 1, 10, "2026-12-15T00:00:00Z", "2026-12-15T00:00:01Z")
            client.chat.side_effect = [
                turn(i, {"path": "product/sample", "search": a, "replace": b})
                for i, (a,b) in enumerate(edits, 1)
            ] + [turn(5)]
            CodingAgentLoop(client=client, sandbox=sandbox, tracer=tracer,
                            config=RunConfig(max_steps=5, auto_commit=False)).run("edit")
            events = [json.loads(row) for row in tracer.trace_path.read_text().splitlines()]
            records = [row["result"] for row in events if row["type"] == "tool"]
            self.assertEqual(records, ["Updated product/sample (replaced 1 block)"] * 4)
            turns = [event for event in events if event["type"] == "llm"]
            def snapshot(event):
                return json.loads((tracer.msgs_dir / Path(event["messages"]).name).read_text())["messages"]
            self.assertIn("already succeeded in step 1", snapshot(turns[-2])[-1]["content"])
            reset = snapshot(turns[-1])
            self.assertEqual(len(reset), 3)
            self.assertEqual(reset[:2], snapshot(turns[0]))
            self.assertIn("Replanning", reset[-1]["content"])
            self.assertIn("product/sample", reset[-1]["content"])
            self.assertEqual((Path(tmp) / "product" / "sample").read_text(), "a")

    def test_repeated_reads_after_failed_inspection_keep_the_actual_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            client, registry = Mock(), Mock()
            registry.schemas = []
            registry.reviewed = False
            registry.execute.side_effect = [
                ("Wrote", 0, ["product/example"], 1),
                ("roof: eave corners fail the contact probe", 1, [], 6),
                *(("listing", 0, [], 1) for _ in range(8)),
            ]

            def turn(i, name):
                calls = [] if not name else [{"id": str(i), "type": "function", "function": {
                    "name": name, "arguments": "{}"}}]
                return LLMResponse(f"chatcmpl-{i}", {"role": "assistant", "content": "", "tool_calls": calls},
                                   "", "", calls, {"prompt_tokens": 50, "completion_tokens": 10},
                                   1, 1, 10, "2026-12-15T00:00:00Z", "2026-12-15T00:00:01Z")

            client.chat.side_effect = [turn(i, name) for i, name in enumerate(
                ["write_file", "inspect_page"] + ["read_file", "list_dir", "run_shell", "read_file"] * 2 + [None])]
            tracer = TraceLogger(Path(tmp) / "traces", run_id="stall", module="test", base_url="")
            CodingAgentLoop(client=client, sandbox=WorkspaceSandbox(tmp), tracer=tracer, tools=registry,
                            config=RunConfig(max_steps=11, auto_commit=False)).run("build")
            events = [json.loads(row) for row in tracer.trace_path.read_text().splitlines()]
            last = [event for event in events if event["type"] == "llm"][-1]
            snapshot = json.loads((tracer.msgs_dir / Path(last["messages"]).name).read_text())
            reminder = snapshot["messages"][-1]
            self.assertEqual(len(snapshot["messages"]), 3)
            self.assertIn("Resume repair", reminder["content"])
            self.assertIn("product/example", reminder["content"])
            self.assertEqual(len([e for e in events if e["type"] == "tool"]), 10)
            self.assertEqual(reminder["role"], "user")
            self.assertIn("edit_file", reminder["content"])
            self.assertIn("roof: eave corners fail the contact probe", reminder["content"])

    def test_cutoff_recovery_keeps_raw_evidence_and_sibling_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = Mock()
            calls = [
                {"id": "list1", "type": "function", "function": {"name": "list_dir", "arguments": "{}"}},
                {"id": "incomplete", "type": "function", "function": {
                    "name": "write_file", "arguments": '{"path":"product/a","content":"unfinished'}},
            ]
            def reply(items, tokens):
                return LLMResponse(f"chatcmpl-{tokens}", {"role": "assistant", "content": "", "tool_calls": items},
                                   "", "", items, {"prompt_tokens": 50, "completion_tokens": tokens},
                                   1, 1, 10, "2026-12-15T00:00:00Z", "2026-12-15T00:00:01Z")
            client.chat.side_effect = [reply(calls, 1200), reply([], 10)]
            tracer = TraceLogger(Path(tmp) / "traces", run_id="cutoff", module="test", base_url="")
            CodingAgentLoop(client=client, sandbox=WorkspaceSandbox(tmp), tracer=tracer,
                            config=RunConfig(max_output_tokens=1200, max_steps=2, auto_commit=False)).run("build")
            events = [json.loads(row) for row in tracer.trace_path.read_text().splitlines()]
            self.assertEqual(events[0]["output"]["tool_calls"], calls)
            self.assertEqual(events[2]["args"]["raw"], calls[1]["function"]["arguments"])
            self.assertNotEqual(events[2]["exit_code"], 0)
            self.assertFalse((Path(tmp) / "product/a").exists())
            snapshot = json.loads((tracer.msgs_dir / Path(events[3]["messages"]).name).read_text())
            history = snapshot["messages"]
            self.assertEqual(history[2]["tool_calls"][0], calls[0])
            self.assertEqual(history[2]["tool_calls"][1]["function"]["arguments"], "{}")
            self.assertEqual(history[3]["tool_call_id"], "list1")
            self.assertIn("1200 tokens", history[4]["content"])

    def test_plan_sandbox_repair_verify_and_autocommit(self):
        _LoopMockHandler.turn = 0
        srv = ThreadingHTTPServer(("127.0.0.1", 0), _LoopMockHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                ws = Path(tmp)
                subprocess.run(["git", "init"], cwd=ws, check=True, capture_output=True)
                (ws / "tasks").mkdir()
                (ws / "tasks/m1.md").write_text("Build 3D scene supporting ?p=", encoding="utf-8")
                (ws / "tasks/verify.py").write_text(
                    "from pathlib import Path\nt = Path('product/index.html').read_text()\nassert 'THREE' in t and '?p=' in t\n",
                    encoding="utf-8",
                )
                rc = cli_main([
                    "--workspace", str(ws), "--module", "m1", "--task-file", "tasks/m1.md",
                    "--verify-cmd", "python3 tasks/verify.py", "--run-id", "run-m1-test",
                    "--base-url", f"http://127.0.0.1:{srv.server_port}/v1", "--max-steps", "8",
                ])
                self.assertEqual(rc, 0)
                self.assertIn("THREE", (ws / "product/index.html").read_text())
                log = subprocess.run(["git", "log", "-1", "--pretty=%s"], cwd=ws, capture_output=True, text=True).stdout.strip()
                self.assertIn("feat(m1): generated by harness [run=run-m1-test]", log)
                events = [json.loads(line) for line in (ws / "traces/run-m1-test/trace.jsonl").read_text().splitlines()]
                self.assertEqual(events[-1]["status"], "completed")
                self.assertTrue(any(e.get("tool") == "verify_cmd" and e.get("exit_code") == 1 for e in events))
                self.assertTrue(any(e.get("tool") == "write_file" and e.get("exit_code") == 1 for e in events))

                _LoopMockHandler.turn = 0
                rc_limit = cli_main([
                    "--workspace", str(ws), "--module", "m1-cap", "--task", "cap test",
                    "--run-id", "run-cap", "--base-url", f"http://127.0.0.1:{srv.server_port}/v1",
                    "--max-steps", "1", "--no-commit",
                ])
                self.assertEqual(rc_limit, 1)
                cap_events = [json.loads(line) for line in (ws / "traces/run-cap/trace.jsonl").read_text().splitlines()]
                self.assertEqual(cap_events[-1]["reason"], "max_steps_exceeded")
        finally:
            srv.shutdown()
            srv.server_close()
