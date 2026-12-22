import asyncio, json, unittest
from unittest.mock import Mock
from types import SimpleNamespace
from test_policy import Model, Trace
from actions import Actions
from bridge import Bridge
from loop import drive


class General(unittest.TestCase):
    def setUp(self):
        self.t = Trace()
        self.commit = Mock(return_value="done")
        self.write = Mock(return_value="saved")
        self.tools = {"finish": self.commit, "store": self.write}

    def session(self, *steps, client=None):
        self.client = client or Model(*steps)
        return asyncio.run(
            drive(self.t, self.client, self.tools, {"goal": "test"}, "", "test")
        )

    def test_arithmetic(self):
        vm = Actions(self.t, {})
        self.assertEqual(
            vm.run("a=[13,8,2]; a.sort(); print(a, 13%5,13//5,1<2<3, list(range(3)))"),
            "[2, 8, 13] 3 2 True [0, 1, 2]",
        )
        self.assertEqual(vm.run('print(f"{1/8:.3f}")'), "0.125")

    def test_bounds(self):
        for source in [
            "range(99999999)",
            "a=[];a.append(a)",
            '"%9000000s" % 1',
            "(1).__class__",
            "import os",
            'exec("x")',
        ]:
            with self.assertRaises((ValueError, TypeError)):
                Actions(self.t, {}).run(source)

    def test_pagination(self):
        b = Bridge.__new__(Bridge)
        b.api = Mock(side_effect=[[1, 2], [3]])
        self.assertEqual(b.pages("demo.items", page_index=3, page_limit=2), [1, 2, 3])
        self.assertEqual([c.kwargs["page_index"] for c in b.api.call_args_list], [3, 4])
        for bad in [0, 21, -1]:
            with self.assertRaises(ValueError):
                b.pages("demo.items", page_limit=bad)

    def test_revise(self):
        self.assertEqual(
            self.session(
                'finish(answer="draft")',
                'store("item")',
                'finish(answer="new")',
                'finish(answer="new")',
            ),
            "finished",
        )
        self.commit.assert_called_once_with(answer="new")
        self.write.assert_called_once()

    def test_duplicate(self):
        self.session("store(a=1,b=2)", "store( b=2, a=1 )", "finish()", "finish()")
        self.write.assert_called_once()

    def test_partial_failure(self):
        code = 'store("X");print(missing)'
        self.session(code, code, "finish()", "finish()")
        self.write.assert_called_once()

    def test_mixed_finish(self):
        self.session(
            'store("X");finish()', 'store("X");finish()', "finish()", "finish()"
        )
        self.write.assert_called_once()
        self.commit.assert_called_once()

    def test_budget(self):
        steps = ["print(" + str(i) + ")" for i in range(17)]
        self.assertEqual(self.session(*steps, "finish()", "finish()"), "finished")
        self.assertEqual(self.t.step, 19)

    def test_context(self):
        class Capture(Model):
            async def count(self, msg):
                return 25000 if len(msg[-1]["content"]) > 3100 else 3100

            async def generate(self, msg):
                if len(msg) > 2:
                    self.queries.append(msg[-1]["content"])
                return await super().generate(msg)

        self.tools["fetch"] = lambda: "x" * 8000 + "tail"
        client = Capture("fetch()", "print(v1[-4:])", "finish()", "finish()")
        client.queries = []
        self.session(client=client)
        self.assertLess(len(client.queries[0]), 3100)
        self.assertIn("v1", client.queries[0])
        self.assertIn("tail", client.queries[1])

    def test_truncated(self):
        class Cut(Model):
            async def generate(self, msg):
                r = await super().generate(msg)
                if len(msg) == 2:
                    r.finish_reason = "length"
                return r

        self.session(client=Cut('store("x")', "finish()", "finish()"))
        self.write.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
