import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from harness.trace import Trace
from harness.coding_tools import CodingTools
from harness.check_d01 import check


class CodingToolsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.parent = Path(self.tmp.name)
        self.trace = Trace(self.parent / 'traces')
        self.tools = CodingTools(self.parent / 'product', self.trace)

    def test_reject_escaping_paths_and_executable_product(self):
        for name in ['../outside.txt', '/etc/passwd', '.git/config', 'a/../../outside.txt', 'C:\\outside.txt']:
            with self.assertRaises(ValueError, msg=name):
                self.tools.path(name)
        with self.assertRaises(ValueError):
            self.tools.execute('write_file', {'path': 'bad.py', 'content': 'fixture'})

    def test_atomic_write_and_real_read(self):
        self.tools.execute('write_file', {'path': 'assets/test.txt', 'content': 'first\nsecond'})
        read = self.tools.execute('read_file', {'path': 'assets/test.txt', 'start_line': 2})
        self.assertEqual(read['content'], 'second')
        self.tools.execute('write_file', {'path': 'assets/test.txt', 'content': 'replacement'})
        self.assertEqual((self.tools.root / 'assets/test.txt').read_text(), 'replacement')

    def test_pass_invalidated_by_subsequent_change(self):
        self.assertFalse(self.tools.accepted())
        self.tools.last_check = {'passed': True}
        self.tools.last_check_hashes = self.tools.hashes()
        self.assertTrue(self.tools.accepted())
        self.tools.execute('write_file', {'path': 'test.txt', 'content': 'fixture'})
        self.assertFalse(self.tools.accepted())

    def test_unknown_tool_logged_without_execution(self):
        result = self.tools.call('arbitrary_shell', {'command': 'anything'}, 1)
        self.assertIn('error', result)
        self.assertEqual(self.trace.events[-1]['status'], 'error')
        self.assertEqual(self.trace.events[-1]['files_changed'], [])

    def test_shell_tool_only_accepts_read_only_utility_syntax(self):
        for command in ('rm test.txt','cat ../private.txt','ls ../','wc /etc/passwd','pwd; touch x',
                        'head test.txt | cat','grep needle ../private.txt','ls -R'):
            with self.subTest(command=command):
                result=self.tools.call('run_shell',{'command':command},2)
                self.assertIn('error',result)
                self.assertEqual(self.trace.events[-1]['files_changed'],[])

    def test_shell_tool_native_output_and_trace(self):
        import os
        if os.name!='posix':
            self.skipTest('Native DGX utilities are tested on Linux')
        self.tools.execute('write_file',{'path':'sample.txt','content':'alpha\nbeta\n'})
        result=self.tools.call('run_shell',{'command':'grep -n beta sample.txt'},3)
        self.assertEqual(result['exit_code'],0)
        self.assertIn('2:beta',result['stdout'])
        self.assertEqual(self.trace.events[-1]['exit_code'],0)
        self.assertEqual(self.trace.events[-1]['files_changed'],[])

    def test_shell_grep_line_number_option_is_normalized(self):
        import sys
        from types import SimpleNamespace
        self.tools.execute('write_file',{'path':'sample.txt','content':'alpha\nbeta\n'})
        def execute(argv, **kwargs):
            self.assertEqual(argv[1:7],['-F','-n','-m','50','--','beta'])
            kwargs['stdout'].write(b'2:beta\n')
            return SimpleNamespace(returncode=0)
        with patch('harness.shell_tools.shutil.which',return_value=sys.executable), patch('harness.shell_tools.subprocess.run',side_effect=execute):
            result=self.tools.call('run_shell',{'command':'grep -n beta sample.txt'},3)
        self.assertEqual(result['exit_code'],0)
        self.assertEqual(result['stdout'],'2:beta\n')

    def test_nonzero_checker_cannot_pass(self):
        def fake_process(args, **kwargs):
            import json
            from types import SimpleNamespace
            output = Path(args[args.index('--output') + 1]);output.mkdir()
            (output / 'result.json').write_text(json.dumps({'passed': True}))
            return SimpleNamespace(returncode=1, stdout='', stderr='failure')
        with patch('harness.coding_tools.run_acceptance', side_effect=fake_process):
            result = self.tools.execute('run_check', {})
        self.assertFalse(result['passed'])
        self.assertFalse(self.tools.accepted())

    def test_missing_product_is_a_saved_failure(self):
        result = check(self.tools.root, self.trace.root / 'missing-entry-check')
        self.assertFalse(result['passed'])
        self.assertTrue((self.trace.root / 'missing-entry-check/result.json').is_file())

    def test_model_self_claim_cannot_publish_or_pass(self):
        import io
        import json
        from contextlib import redirect_stdout
        from types import SimpleNamespace
        from harness import run_d01
        repo = self.parent / 'fake-repo'
        for folder in ('harness', 'tasks', 'docs'):
            (repo / folder).mkdir(parents=True)
        (repo / 'tasks/D01-smoke.md').write_text('test task', encoding='utf-8')
        requests = []

        class FakeClient:
            def __init__(self, *args, **kwargs): self.calls = 0
            def snapshot_metrics(self, phase): pass
            def total_tokens(self): return 30 * self.calls
            def chat(self, *args, **kwargs):
                self.calls += 1
                requests.append((self.timeout, kwargs['max_tokens']))
                return {'choices': [{'finish_reason': 'stop', 'message': {'role': 'assistant',
                        'content': 'plan' if self.calls == 1 else 'Everything passed'}}]}

        args = SimpleNamespace(base_url='http://localhost:8103/v1', model='fake',
                               max_seconds=1000, max_calls=2, max_tools=3,
                               request_timeout=600, max_output_tokens=1536)
        with patch.object(run_d01, 'REPO', repo), patch.object(run_d01, 'prepare_git', return_value='fixture-commit'), \
             patch.object(run_d01, 'ModelClient', FakeClient), redirect_stdout(io.StringIO()):
            code = run_d01.run(args, self.trace)
        summary = json.loads((self.trace.root / 'summary.json').read_text(encoding='utf-8'))
        self.assertEqual(code, 1)
        self.assertFalse(summary['acceptance_passed'])
        self.assertEqual(summary['status'], 'budget_exhausted')
        self.assertEqual(list((repo / 'product').iterdir()), [])
        self.assertEqual(requests, [(600, 256), (600, 1536)])

    def test_request_wait_is_bounded_by_remaining_run_budget(self):
        import io
        from contextlib import redirect_stdout
        from types import SimpleNamespace
        from harness import run_d01
        from harness.client import ModelError
        repo = self.parent / 'bounded-repo'
        for folder in ('harness', 'tasks', 'docs'):
            (repo / folder).mkdir(parents=True)
        (repo / 'tasks/D01-smoke.md').write_text('test task', encoding='utf-8')
        observed = []

        class FakeClient:
            def __init__(self, *args): self.calls = 0
            def snapshot_metrics(self, phase): pass
            def total_tokens(self): return None
            def chat(self, *args, **kwargs):
                self.calls += 1
                observed.append(self.timeout)
                raise ModelError('timed out')

        args = SimpleNamespace(base_url='http://localhost:8103/v1', model='fake',
                               max_seconds=10, max_calls=2, max_tools=3,
                               request_timeout=600, max_output_tokens=1536)
        with patch.object(run_d01, 'REPO', repo), patch.object(run_d01, 'prepare_git', return_value='fixture'), \
             patch.object(run_d01, 'ModelClient', FakeClient), redirect_stdout(io.StringIO()):
            code = run_d01.run(args, self.trace)
        self.assertEqual(code, 1)
        self.assertEqual(len(observed), 1)
        self.assertGreater(observed[0], 0)
        self.assertLessEqual(observed[0], 10)

    def test_acceptance_subprocess_exit_and_output(self):
        import sys
        from harness.coding_tools import run_acceptance
        result = run_acceptance([sys.executable, '-c', "print('fixture-output'); raise SystemExit(7)"], timeout=10)
        self.assertEqual(result.returncode, 7)
        self.assertIn('fixture-output', result.stdout)

    def test_acceptance_timeout_stops_own_process(self):
        import subprocess
        import sys
        from harness.coding_tools import run_acceptance
        with self.assertRaises(subprocess.TimeoutExpired):
            run_acceptance([sys.executable, '-c', 'import time; time.sleep(10)'], timeout=0.2)


if __name__ == '__main__':
    unittest.main()
