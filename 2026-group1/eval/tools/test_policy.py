import asyncio, json, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from actions import Actions
from agent import Agent
from office import Office, run
from unittest.mock import Mock


class Trace:
    def __init__(self):
        self.events = []

    def record(self, layer, **fields):
        self.events.append(fields)


class Model:
    def __init__(self, *steps):
        self.steps = iter(steps)

    async def generate(self, messages):
        item = next(self.steps)
        code = json.dumps(
            item
            if isinstance(item, dict)
            else dict(tool="compute", args=dict(code=item))
        )
        return SimpleNamespace(content=code, message=lambda: code, finish_reason="stop")


class Checks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.case = Path(tmp.name)
        self.root = self.case / "testbed"
        self.root.mkdir()
        self.trace = Trace()
        self.office = Office(self.root, "Example", self.trace)
        (self.case / "task.json").write_text(
            json.dumps(
                dict(
                    user="Example",
                    date="today",
                    intent="send, modify or update sample.docx",
                )
            )
        )
        (self.case / "chat_history.json").write_text("[]")

    def test_no_implicit_writes(self):
        state = asyncio.run(run(self.case, self.trace, Model(*(["print(1)"] * 4))))
        self.assertEqual(state, "repetition_limit")
        self.assertEqual(list(self.root.iterdir()), [])

    def test_model_decides(self):
        state = asyncio.run(
            run(
                self.case,
                self.trace,
                Model(
                    "bad_call()",
                    'write_word("alternate.docx","test")\nfinish()\nemail("X","Y","Z")',
                    "finish()",
                ),
            )
        )
        self.assertEqual(state, "finished")
        self.assertEqual(self.office.read("alternate.docx"), "test")
        self.assertFalse((self.root / "emails").exists())
        self.assertEqual(
            [r["tool"] for r in self.trace.events if r["type"] == "tool"],
            ["list_files", "preview", "retrieve", "write_word", "finish"],
        )

    def test_json_tool_arguments(self):
        model = Model(
            dict(tool="write_sheet", args=dict(file="sample.xlsx", rows=[[7, 1]])),
            dict(tool="finish"),
            dict(tool="finish"),
        )
        self.assertEqual(asyncio.run(run(self.case, self.trace, model)), "finished")
        self.assertEqual(self.office.read("sample.xlsx"), [[7, 1]])
        self.assertFalse((self.root / "emails").exists())

    def test_no_submit_on_errors(self):
        a = Agent.__new__(Agent)
        a.methods = {}
        a.apps = {}
        a.goal = "example"
        a.b = Mock()
        a.b.now = "2020-01-01"
        a.t = self.trace
        a.client = Model(*(dict(tool=str(i)) for i in range(4)))
        self.assertEqual(asyncio.run(a.solve()), "error_limit")
        a.b.api.assert_not_called()

    def test_path(self):
        (self.root / "out").symlink_to(self.case)
        for p in ["../task.json", "/etc/passwd", "out/task.json"]:
            with self.assertRaises(ValueError):
                self.office.read(p)

    def test_reject(self):
        for code in [
            "import os",
            'open("x")',
            'eval("x")',
            "print((0).__class__)",
            "while True: pass",
        ]:
            with self.assertRaises(ValueError):
                Actions(self.trace, {}).run(code)

    def test_unseen_app(self):
        a = Agent.__new__(Agent)
        a.methods = {"example.find": "Search"}
        a.apps = {"example": "Example"}
        a.b = Mock()
        a.b.doc.return_value = []
        a.b.api.return_value = []
        a.goal = "search"
        a.t = self.trace
        a.b.now = "2020-01-01"
        a.client = Model(dict(tool="example.find", args={}), "finish()", "finish()")
        self.assertEqual(asyncio.run(a.solve()), "finished")
        self.assertEqual(
            [x.args[0] for x in a.b.api.call_args_list],
            ["example.find", "supervisor.complete_task"],
        )

    def test_reject_completion_bypass(self):
        a = Agent.__new__(Agent)
        a.methods = {}
        a.b = Mock()
        with self.assertRaises(ValueError):
            a.api("supervisor.complete_task")
        a.b.api.assert_not_called()

    def test_no_task_literals(self):
        ids = json.loads(Path("official-task-ids.json").read_text())
        for name in ["actions", "office", "bridge", "agent", "loop"]:
            src = Path(name + ".py").read_text().lower()
            for x in (
                ids["odysseybench"]
                + ids["appworld"]
                + [
                    "ground_truth",
                    "judge.py",
                    "judge.json",
                    "venmo",
                    "simple_note",
                    "spotify",
                    "splitwise",
                    "show_transactions",
                    "move_file",
                    "delete_text_message",
                ]
            ):
                self.assertNotIn(x, src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
