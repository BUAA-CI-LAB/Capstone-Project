import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from harness.coding_tools import CodingTools
from harness.check_two_windows import overlap
from harness.run_d01 import request_messages
from harness.trace import Trace


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.trace = Trace(self.root / 'traces')
        self.tools = CodingTools(self.root / 'product', self.trace)

    def test_history_pruning_keeps_actual_write_facts_and_error(self):
        self.tools.call('write_file', {'path': 'fixture.txt', 'content': 'first'}, 1)
        self.tools.call('write_file', {'path': 'fixture.txt', 'content': 'updated'}, 1)
        self.tools.call('read_file', {'path': 'missing.txt', 'start_line': 1}, 1)
        rounds = [[{'role': 'user', 'content': 'x' * 20000}]]
        messages = request_messages('task', 'plan', self.tools, rounds, self.trace)
        self.assertNotIn('x' * 20000, json.dumps(messages))
        state = json.loads(messages[2]['content'].split('：', 1)[1])
        file = state['file_progress']['files'][0]
        self.assertEqual(file['writes_this_run'], 2)
        self.assertEqual(file['sha256'], self.tools.hashes()['fixture.txt'])
        self.assertEqual(state['file_progress']['recent_actions'][-1]['status'], 'error')
        self.assertFalse(state['latest_check_still_valid'])
        self.assertEqual(self.trace.events[-1]['omitted_rounds'], 1)

    def test_existing_files_not_claimed_written_or_accepted(self):
        (self.tools.root / 'fixture.txt').write_text('inherited', encoding='utf-8')
        state = self.tools.progress()
        self.assertEqual(state['files'][0]['writes_this_run'], 0)
        self.assertEqual(state['recent_actions'], [])
        self.assertFalse(self.tools.accepted())

    def test_stage_selects_fixed_checker_and_rejects_arbitrary_module(self):
        with self.assertRaises(ValueError):
            CodingTools(self.root / 'other', self.trace, stage='os')
        tools = CodingTools(self.tools.root, self.trace, stage='two-windows')
        def fake_check(args, **kwargs):
            self.assertEqual(args[2], 'harness.check_two_windows')
            output = Path(args[args.index('--output') + 1])
            output.mkdir()
            (output / 'result.json').write_text('{"passed":false,"error":"fixture"}')
            return SimpleNamespace(returncode=1, stdout='', stderr='')
        with patch('harness.coding_tools.run_acceptance', side_effect=fake_check):
            self.assertFalse(tools.execute('run_check', {})['passed'])
        self.assertFalse(tools.accepted())

    def test_overlap_rejects_nonoverlap_and_too_small_overlap(self):
        first = {'x': 0, 'y': 0, 'width': 100, 'height': 100}
        for x in (150, 90):
            with self.assertRaises(AssertionError):
                overlap(first, {**first, 'x': x})
        self.assertEqual(overlap(first, {**first, 'x': 50}), {'x': 75, 'y': 50})

    def test_two_windows_run_uses_task_and_keeps_initial_provenance(self):
        from contextlib import redirect_stdout
        from harness import run_d01
        from harness.client import ModelError
        repo = self.root / 'repo'
        for folder in ('harness', 'tasks', 'docs', 'product'):
            (repo / folder).mkdir(parents=True)
        (repo / 'tasks/D01-two-windows.md').write_text('two-window-task', encoding='utf-8')
        (repo / 'product/fixture.txt').write_text('inherited', encoding='utf-8')
        tools = []
        def make_tools(*args, **kwargs):
            result = CodingTools(*args, **kwargs)
            tools.append(result)
            return result
        class FakeClient:
            def __init__(self, *args): self.calls = 0
            def snapshot_metrics(self, phase): pass
            def total_tokens(self): return None
            def chat(self, messages, **kwargs):
                self.calls += 1
                assert messages[-1]['content'] == 'two-window-task'
                raise ModelError('fixture timeout')
        args = SimpleNamespace(stage='two-windows', base_url='http://localhost:8103/v1',
                               model='fake', max_seconds=10, request_timeout=600,
                               max_calls=2, max_tools=3, max_output_tokens=1536)
        with patch.object(run_d01, 'REPO', repo), patch.object(run_d01, 'prepare_git', return_value='fixture'), \
             patch.object(run_d01, 'ModelClient', FakeClient), patch.object(run_d01, 'CodingTools', make_tools), \
             redirect_stdout(io.StringIO()):
            self.assertEqual(run_d01.run(args, self.trace), 1)
        summary = json.loads((self.trace.root / 'summary.json').read_text(encoding='utf-8'))
        self.assertEqual(summary['task'], 'D01-two-windows')
        self.assertEqual(tools[0].checker, 'harness.check_two_windows')
        hashes = json.loads((self.trace.root / 'initial-product-hashes.json').read_text())
        self.assertEqual(hashes, CodingTools(repo / 'product', self.trace).hashes())
        self.assertEqual((repo / 'product/fixture.txt').read_text(), 'inherited')


if __name__ == '__main__':
    unittest.main()
