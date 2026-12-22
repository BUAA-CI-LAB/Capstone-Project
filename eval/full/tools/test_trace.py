"""Synthetic trace only, kept under TemporaryDirectory."""

import asyncio, json, tempfile, unittest
from pathlib import Path
from run_module_css import Trace
from test_policy import Model
from replay import replay
import office


class TraceTests(unittest.TestCase):
    def test_replay_review_and_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            case = base / "workspace" / "fixture"
            (case / "testbed").mkdir(parents=True)
            (case / "task.json").write_text(
                json.dumps(
                    dict(user="Test", date="2021-06-01", intent="record a sample")
                )
            )
            (case / "chat_history.json").write_text("[]")
            t = Trace(base / "traces" / "fixture", "fixture/test")

            class Fake(Model):
                async def generate(self, messages):
                    r = await super().generate(messages)
                    rid = str(t.step)
                    name = rid + ".sse"
                    event = dict(id=rid, choices=[dict(delta=dict(content=r.content))])
                    (t.directory / name).write_text(
                        "data: " + json.dumps(event) + "\n\ndata: [DONE]\n"
                    )
                    t.record(
                        "agent",
                        type="llm",
                        input=dict(messages=messages),
                        request_id=rid,
                        complete=True,
                        usage=dict(total_tokens=1),
                        output_sse=name,
                    )
                    t.record("serving", type="client_stream", request_id=rid)
                    r.message = lambda: dict(content=r.content)
                    return r

            action = 'write_word("out.docx","sample")'
            model = Fake(
                'search_history("example")', action, action, "finish()", "finish()"
            )
            result = asyncio.run(office.run(case, t, model))
            t.record("agent", type="run_end", status=result)
            self.assertEqual(result, "finished")
            self.assertEqual(
                replay(t.directory)["tools"],
                {"search_history": 1, "write_word": 1, "finish": 1},
            )
            log = t.directory / "agent.jsonl"
            rows = list(map(json.loads, log.read_text().splitlines()))
            next(x for x in rows if x.get("tool") == "write_word")["args"][
                "positional"
            ][0] = "unrelated.docx"
            log.write_text("\n".join(map(json.dumps, rows)))
            with self.assertRaises(AssertionError):
                replay(t.directory)
