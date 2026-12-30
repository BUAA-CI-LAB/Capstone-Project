import hashlib
import io
import json
from pathlib import Path
import tempfile
from contextlib import redirect_stdout
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from harness import finalize_d01, run_d01
from harness.coding_tools import CodingTools
from harness.trace import Trace


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


class FinalizeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name)
        self.trace = Trace(self.repo / 'traces/d01-finalize')
        self.run_id = '20261217T103608955118Z-7641d646'
        self.origin = self.repo / 'traces/d01-two-windows' / self.run_id
        for folder in ('product', 'harness', 'tasks', 'docs'):
            (self.repo / folder).mkdir()
        self.work = self.origin / 'workspace/product'
        self.work.mkdir(parents=True)
        (self.repo / 'product/fixture.txt').write_text('old')
        (self.work / 'fixture.txt').write_text('new')
        (self.origin / 'initial-product-hashes.json').write_text(json.dumps({'fixture.txt': digest('old')}))
        self.original = {'run_id': self.run_id, 'task': 'D01-two-windows', 'status': 'budget_exhausted'}
        (self.origin / 'summary.json').write_text(json.dumps(self.original))
        (self.origin / 'manifest.json').write_text('{"stage":"two-windows"}')
        event = {'kind': 'tool', 'name': 'write_file', 'status': 'ok',
                 'arguments': {'path': 'fixture.txt', 'content': 'new'}, 'result': {'sha256': digest('new')}}
        (self.origin / 'events.jsonl').write_text(json.dumps(event) + '\n')

    def fake_check(self, passed):
        def call(args, **kwargs):
            self.assertEqual(args[2], 'harness.check_two_windows')
            output = Path(args[args.index('--output') + 1])
            output.mkdir()
            (output / 'result.json').write_text(json.dumps({'passed': passed, 'checks': ['fixture']}))
            return SimpleNamespace(returncode=0 if passed else 1, stdout='', stderr='')
        return call

    def summary(self):
        return json.loads((self.trace.root / 'summary.json').read_text(encoding='utf-8'))

    def test_recheck_and_publish_keeps_original_failure_and_backup(self):
        fake_git = SimpleNamespace(returncode=0, stdout='fixture-commit\n')
        with patch.object(finalize_d01, 'prepare_git', return_value='prepared'), \
             patch.object(finalize_d01, 'git', return_value=fake_git), \
             patch('harness.coding_tools.run_acceptance', side_effect=self.fake_check(True)), \
             redirect_stdout(io.StringIO()):
            self.assertEqual(finalize_d01.run(self.repo, self.run_id, self.trace), 0)
        self.assertEqual((self.repo / 'product/fixture.txt').read_text(), 'new')
        self.assertEqual((self.trace.root / 'previous-product/fixture.txt').read_text(), 'old')
        self.assertEqual(json.loads((self.origin / 'summary.json').read_text()), self.original)
        self.assertEqual(self.summary()['llm_calls'], 0)
        self.assertTrue(self.summary()['published'])
        event = next(e for e in self.trace.events if e['kind'] == 'tool')
        self.assertEqual(event['origin'], 'harness')

    def test_failed_check_cannot_publish(self):
        with patch.object(finalize_d01, 'prepare_git', return_value='prepared'), \
             patch('harness.coding_tools.run_acceptance', side_effect=self.fake_check(False)), \
             redirect_stdout(io.StringIO()):
            self.assertEqual(finalize_d01.run(self.repo, self.run_id, self.trace), 1)
        self.assertEqual((self.repo / 'product/fixture.txt').read_text(), 'old')
        self.assertEqual(self.summary()['status'], 'acceptance_failed')

    def test_source_changed_after_record_is_rejected(self):
        (self.work / 'fixture.txt').write_text('unrecorded edit')
        with self.assertRaisesRegex(ValueError, '工作区与原始写入记录不符'):
            finalize_d01.source_workspace(self.repo, self.run_id, self.trace)

    def test_newer_formal_product_is_not_overwritten(self):
        (self.repo / 'product/fixture.txt').write_text('later work')
        with patch.object(finalize_d01, 'prepare_git') as prepare, redirect_stdout(io.StringIO()):
            self.assertEqual(finalize_d01.run(self.repo, self.run_id, self.trace), 1)
        prepare.assert_not_called()
        self.assertEqual((self.repo / 'product/fixture.txt').read_text(), 'later work')

    def test_source_run_cannot_be_path(self):
        with self.assertRaises(ValueError):
            finalize_d01.source_workspace(self.repo, '../../other', self.trace)

    def test_controls_source_is_stage_bound(self):
        import shutil
        destination = self.repo / 'traces/d01-window-controls' / self.run_id
        shutil.copytree(self.origin, destination)
        summary = {**self.original, 'task': 'D01-window-controls'}
        (destination / 'summary.json').write_text(json.dumps(summary))
        (destination / 'manifest.json').write_text('{"stage":"window-controls"}')
        origin, _, _, _ = finalize_d01.source_workspace(self.repo, self.run_id, self.trace, stage='window-controls')
        self.assertEqual(origin, destination)
        (destination / 'manifest.json').write_text('{"stage":"two-windows"}')
        with self.assertRaisesRegex(ValueError, '所选阶段不符'):
            finalize_d01.source_workspace(self.repo, self.run_id, self.trace, stage='window-controls')

    def test_budget_end_triggers_real_checkpoint_with_harness_origin(self):
        (self.repo / 'tasks/D01-smoke.md').write_text('fixture task')
        class FakeClient:
            def __init__(self, *args): self.calls = 0
            def snapshot_metrics(self, phase): pass
            def total_tokens(self): return self.calls * 10
            def chat(self, *args, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    return {'choices': [{'finish_reason': 'stop', 'message': {'content': 'plan'}}]}
                return {'choices': [{'finish_reason': 'tool_calls', 'message': {'role': 'assistant', 'tool_calls': [
                    {'id': 'fixture-call', 'type': 'function', 'function': {'name': 'write_file',
                     'arguments': '{"path":"fixture.txt","content":"new"}'}}]}}]}
        args = SimpleNamespace(base_url='http://localhost:8103/v1', model='fixture', max_seconds=10,
                               max_calls=2, max_tools=3, request_timeout=600, max_output_tokens=1536)
        with patch.object(run_d01, 'REPO', self.repo), patch.object(run_d01, 'prepare_git', return_value='prepared'), \
             patch.object(run_d01, 'ModelClient', FakeClient), \
             patch.object(run_d01, 'git', return_value=SimpleNamespace(returncode=0, stdout='fixture-commit\n')), \
             patch('harness.coding_tools.run_acceptance', side_effect=self.fake_check(True)), \
             redirect_stdout(io.StringIO()):
            # Use smoke's fixed module for this fixture; fake_check checks two-windows, so route explicitly.
            args.stage = 'two-windows'
            (self.repo / 'tasks/D01-two-windows.md').write_text('fixture task')
            self.assertEqual(run_d01.run(args, self.trace), 0)
        self.assertEqual(self.summary()['harness_checkpoints'], 1)
        self.assertEqual(self.summary()['model_tool_calls'], 1)
        self.assertEqual(self.summary()['tool_calls'], 2)
        self.assertTrue(self.summary()['acceptance_passed'])
        request_events = [e for e in self.trace.events if e['kind'] == 'tool']
        self.assertEqual([e['origin'] for e in request_events], ['model', 'harness'])

    def test_checkpoint_policy_waits_for_write_and_then_two_rounds(self):
        policy = run_d01.CheckpointPolicy()
        def call(name): return [{'function': {'name': name}}]
        policy.observe(call('read_file'), [{}])
        self.assertFalse(policy.due())
        policy.observe(call('write_file'), [{'error': 'failed'}])
        self.assertFalse(policy.pending_write)
        policy.observe(call('write_file'), [{'path': 'fixture'}])
        policy.observe(call('read_file'), [{}])
        self.assertFalse(policy.due())
        policy.observe(call('read_file'), [{}])
        self.assertTrue(policy.due())
        policy.checked()
        self.assertFalse(policy.pending_write)

    def test_resumed_source_chain_cycle_is_rejected(self):
        (self.origin / 'manifest.json').write_text(json.dumps({'stage': 'two-windows', 'resume_source_run': self.run_id}))
        with self.assertRaisesRegex(ValueError, '来源链存在循环'):
            finalize_d01.source_workspace(self.repo, self.run_id, self.trace)

    def test_resume_repairs_inherited_workspace_and_keeps_provenance(self):
        (self.repo / 'tasks/D01-two-windows.md').write_text('fixture repair task')
        trace = Trace(self.repo / 'traces/d01-two-windows')
        seen = []
        class FakeClient:
            def __init__(self, *args): self.calls = 0
            def snapshot_metrics(self, phase): pass
            def total_tokens(self): return self.calls * 10
            def chat(self, messages, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    return {'choices': [{'finish_reason': 'stop', 'message': {'content': 'repair plan'}}]}
                seen.append({t['function']['name'] for t in kwargs['tools']})
                if self.calls == 2:
                    state = json.loads(messages[2]['content'].split('：', 1)[1])
                    assert state['source_memory'][0]['ranges'][0]['content'] == 'new'
                    assert state['latest_check']['current_step'] == 'fixture:minimize'
                    function = {'name': 'replace_text', 'arguments': json.dumps({'path': 'fixture.txt',
                        'expected_sha256': state['source_memory'][0]['sha256'], 'old': 'new', 'new': 'repaired'})}
                else:
                    function = {'name': 'run_check', 'arguments': '{}'}
                return {'choices': [{'finish_reason': 'tool_calls', 'message': {'role': 'assistant',
                    'tool_calls': [{'id': str(self.calls), 'type': 'function', 'function': function}]}}]}
        checks = []
        def fake_browser(args, **kwargs):
            output = Path(args[args.index('--output') + 1]); output.mkdir()
            passed = bool(checks)
            checks.append(passed)
            result = {'passed': passed, 'current_step': 'completed' if passed else 'fixture:minimize',
                      'error': None if passed else 'fixture button not bound'}
            (output / 'result.json').write_text(json.dumps(result))
            return SimpleNamespace(returncode=0 if passed else 1, stdout='', stderr='')
        args = SimpleNamespace(stage='two-windows', base_url='http://localhost:8103/v1', model='fixture',
                               max_seconds=10, max_calls=3, max_tools=10, request_timeout=600,
                               max_output_tokens=1536, resume_run=self.run_id, repair_note='fixture event binding')
        with patch.object(run_d01, 'REPO', self.repo), patch.object(run_d01, 'prepare_git', return_value='prepared'), \
             patch.object(run_d01, 'ModelClient', FakeClient), \
             patch.object(run_d01, 'git', return_value=SimpleNamespace(returncode=0, stdout='fixture-commit\n')), \
             patch('harness.coding_tools.run_acceptance', side_effect=fake_browser), redirect_stdout(io.StringIO()):
            self.assertEqual(run_d01.run(args, trace), 0)
        summary = json.loads((trace.root / 'summary.json').read_text(encoding='utf-8'))
        self.assertEqual(seen[0], {'write_file', 'replace_text', 'run_shell'})
        self.assertIn('run_check', seen[1])
        self.assertEqual(summary['harness_read_calls'], 1)
        self.assertEqual(summary['harness_checkpoints'], 1)
        self.assertEqual(summary['model_tool_calls'], 2)
        self.assertEqual(summary['tool_calls'], 4)
        self.assertEqual((self.repo / 'product/fixture.txt').read_text(), 'repaired')
        self.assertEqual((self.work / 'fixture.txt').read_text(), 'new')
        self.assertEqual(json.loads((self.origin / 'summary.json').read_text()), self.original)
        self.assertEqual(json.loads((trace.root / 'workspace-initial-hashes.json').read_text()), {'fixture.txt': digest('new')})
        _, initial, actual, _ = finalize_d01.source_workspace(self.repo, trace.run_id, trace, stage='two-windows')
        self.assertEqual(initial, {'fixture.txt': digest('old')})
        self.assertEqual(actual, {'fixture.txt': digest('repaired')})


if __name__ == '__main__':
    unittest.main()
