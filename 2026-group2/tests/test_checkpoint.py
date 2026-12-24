"""A timed-out model run may resume only with its exact local model outputs."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import audit_trace


class CheckpointTest(unittest.TestCase):
    def test_input_length_rejection_must_be_terminal_and_empty(self):
        def trace(param="input_tokens", **changes):
            error = "HTTP 400 Bad Request: " + json.dumps({"error": {
                "type": "BadRequestError", "param": param, "code": 400,
                "message": "This model's maximum context length is 32768 tokens."}})
            row = dict(type="llm", step=14, request_id="", error=error, output=None, usage={})
            return [{**row, **changes}, dict(steps=14, reason="llm_error: " + error)]

        self.assertTrue(audit_trace.rejected_context(trace()))
        for rows in [trace("model"), trace(output={}), trace(step=13),
                     trace(usage={"completion_tokens": 7}), trace(request_id="chatcmpl-1")]:
            self.assertFalse(audit_trace.rejected_context(rows))

    def test_replay_only_reads_and_fails_on_foreign_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = "product/sample.txt"
            target = root / name
            target.parent.mkdir()
            target.write_bytes(b"first\nlast")
            writes = [
                (dict(run_id="a", step=3, tool="write_file", files_changed=[name],
                      args=dict(path=name, content="first\nnext")), "sample-1"),
                (dict(run_id="b", step=2, tool="edit_file", files_changed=[name],
                      args=dict(path=name, search="next", replace="last")), "sample-2"),
            ]
            with patch.object(audit_trace, "git", return_value=b""):
                def replay():
                    return audit_trace.replay(root, "base", None, writes)
                self.assertEqual(replay()[name], audit_trace.digest(b"first\nlast"))
                self.assertEqual(target.read_bytes(), b"first\nlast")
                target.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "bytes differ"):
                    replay()
                self.assertEqual(target.read_bytes(), b"changed")
                (target.parent / "new.txt").write_bytes(b"other")
                with self.assertRaisesRegex(ValueError, "paths"):
                    replay()

    def test_incomplete_and_successful_runs_cannot_be_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            for finish in [
                dict(type="llm"),
                dict(type="finish", status="completed", reason="verified_and_done"),
                dict(type="finish", status="failed", reason="git_error"),
            ]:
                event = dict(run_id=folder.name, module="m1-test", **finish)
                (folder/"trace.jsonl").write_text(json.dumps(event))
                with self.assertRaisesRegex(ValueError, "Missing final|closed, unsuccessful"):
                    audit_trace.collect_attempt(folder, folder, "m1-test", "base", final=False, seen=set())


if __name__ == "__main__":
    unittest.main()
