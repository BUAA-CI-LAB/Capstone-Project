import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from contextlib import redirect_stdout

from harness.check_filesystem import api, check, entries
from harness.coding_tools import CodingTools
from harness.finalize_d01 import source_workspace
from harness.stages import STAGES, stage_spec
from harness.trace import Trace
from harness import run_d01


class FilesystemStageTests(unittest.TestCase):
    def test_listing_rejects_duplicates_wrong_type_and_grandchildren(self):
        good = {'name': '会议.txt', 'path': '/笔记/会议.txt', 'type': 'file'}
        self.assertEqual(entries([good], '/笔记'), {'会议.txt': good})
        for bad in ([good, good], [{**good, 'path': '/笔记/sub/会议.txt'}],
                    [{**good, 'type': 'text'}], [{**good, 'name': '../会议.txt'}],
                    {'entries': [good]}, [None]):
            with self.subTest(bad=bad), self.assertRaises(AssertionError):
                entries(bad, '/笔记')
        self.assertEqual(entries([{'name': '笔记', 'path': '/笔记', 'type': 'directory'}], '/')['笔记']['type'], 'directory')

    def test_api_error_is_recorded_before_assertion(self):
        page = Mock()
        page.evaluate.return_value = {'ok': False, 'error': 'not found', 'name': 'Error'}
        result = {'api_calls': []}
        with self.assertRaisesRegex(AssertionError, 'not found'):
            api(page, result, 'readFile', '/missing.txt')
        self.assertEqual(result['api_calls'][0]['response']['error'], 'not found')
        self.assertEqual(result['api_calls'][0]['arguments'], ['/missing.txt'])
        self.assertGreaterEqual(result['api_calls'][0]['latency_ms'], 0)

    def test_expected_error_cannot_pass_with_success_or_empty_message(self):
        page = Mock()
        for response in ({'ok': True, 'value': None}, {'ok': False, 'error': ''}):
            page.evaluate.return_value = response
            with self.assertRaises(AssertionError):
                api(page, {'api_calls': []}, 'remove', '/', error=True)
        page.evaluate.return_value = {'ok': False, 'error': 'root protected', 'name': 'Error'}
        self.assertIsNone(api(page, {'api_calls': []}, 'remove', '/', error=True))

    def test_d01_regression_failure_prevents_d02_success(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch('harness.check_filesystem.check_snap', return_value={'passed': False, 'error': 'drag broken'}):
                result = check(root / 'product', root / 'check')
            self.assertFalse(result['passed'])
            self.assertFalse(result['regression_passed'])
            self.assertEqual(result['api_calls'], [])
            self.assertIn('drag broken', result['error'])
            self.assertEqual(result['current_step'], 'd01_full_regression')
            self.assertEqual(json.loads((root / 'check/result.json').read_text(encoding='utf-8'))['task'], 'D02-filesystem')

    def test_fixed_stage_mapping_does_not_change_old_trace_paths(self):
        self.assertEqual(stage_spec('filesystem').trace_dir, 'd02-filesystem')
        self.assertEqual(stage_spec('filesystem').task_id, 'D02-filesystem')
        for name in ('smoke', 'two-windows', 'window-controls', 'window-snap'):
            self.assertEqual(STAGES[name].trace_dir, 'd01-' + name)
        with self.assertRaises(ValueError):
            stage_spec('../arbitrary-command')

    def test_data_stage_runs_only_the_fixed_checker(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tools = CodingTools(root / 'product', Trace(root / 'traces'), stage='filesystem')
            def fake_process(args, **kwargs):
                self.assertEqual(args[2], 'harness.check_filesystem')
                output = Path(args[args.index('--output') + 1])
                output.mkdir()
                (output / 'result.json').write_text('{"passed":false,"error":"missing API"}')
                return SimpleNamespace(returncode=1, stdout='', stderr='')
            with patch('harness.coding_tools.run_acceptance', side_effect=fake_process):
                result = tools.call('run_check', {}, 60)
            self.assertFalse(result['passed'])
            self.assertFalse(tools.accepted())

    def test_filesystem_resume_validates_d02_namespace_and_original_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp)
            run_id = '20261218T062420626140Z-12345678'
            origin = repo / 'traces/d02-filesystem' / run_id
            work = origin / 'workspace/product'
            work.mkdir(parents=True)
            (work / 'fixture.txt').write_bytes(b'after')
            snapshot = origin / 'initial-workspace'
            snapshot.mkdir()
            (snapshot / 'fixture.txt').write_bytes(b'before')
            digest = lambda data: hashlib.sha256(data).hexdigest()
            initial = {'fixture.txt': digest(b'before')}
            for name, data in [('summary.json', {'task': 'D02-filesystem', 'run_id': run_id}),
                               ('manifest.json', {'stage': 'filesystem'}),
                               ('initial-product-hashes.json', initial), ('workspace-initial-hashes.json', initial)]:
                (origin / name).write_text(json.dumps(data), encoding='utf-8')
            event = {'kind': 'tool', 'name': 'write_file', 'status': 'ok', 'arguments': {'path': 'fixture.txt', 'content': 'after'},
                     'result': {'path': 'fixture.txt', 'sha256': digest(b'after')}}
            (origin / 'events.jsonl').write_text(json.dumps(event) + '\n', encoding='utf-8')
            trace = Trace(repo / 'review')
            _, recorded_initial, actual, _ = source_workspace(repo, run_id, trace, stage='filesystem')
            self.assertEqual(recorded_initial, initial)
            self.assertEqual(actual, {'fixture.txt': digest(b'after')})
            (work / 'fixture.txt').write_bytes(b'externally changed')
            with self.assertRaises(ValueError):
                source_workspace(repo, run_id, trace, stage='filesystem')

    def test_new_data_stage_preloads_real_source_and_publishes_only_after_check(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for folder in ('harness', 'tasks', 'docs', 'product'):
                (root / folder).mkdir()
            (root / 'tasks/D02-filesystem.md').write_text('fixture data task', encoding='utf-8')
            (root / 'product/fixture.txt').write_bytes(b'before')
            trace = Trace(root / 'traces/d02-filesystem')
            seen = []
            class FakeClient:
                def __init__(self, *args): self.calls = 0
                def snapshot_metrics(self, phase): pass
                def total_tokens(self): return 30
                def chat(self, messages, **kwargs):
                    self.calls += 1
                    if self.calls == 1:
                        return {'choices': [{'finish_reason': 'stop', 'message': {'content': 'fixture plan'}}]}
                    state = json.loads(messages[2]['content'].split('：', 1)[1])
                    seen.append(state)
                    function = ({'name': 'write_file', 'arguments': json.dumps({'path': 'fixture.txt', 'content': 'after'})}
                                if self.calls == 2 else {'name': 'run_check', 'arguments': '{}'})
                    return {'choices': [{'finish_reason': 'tool_calls', 'message': {'role': 'assistant',
                        'tool_calls': [{'id': str(self.calls), 'type': 'function', 'function': function}]}}]}
            checks = []
            def fake_browser(args, **kwargs):
                self.assertEqual(args[2], 'harness.check_filesystem')
                output = Path(args[args.index('--output') + 1]); output.mkdir()
                passed = bool(checks); checks.append(passed)
                (output / 'result.json').write_text(json.dumps({'passed': passed, 'error': None if passed else 'missing API'}))
                return SimpleNamespace(returncode=0 if passed else 1, stdout='', stderr='')
            args = SimpleNamespace(stage='filesystem', base_url='http://localhost:8103/v1', model='fixture',
                                   max_seconds=10, max_calls=3, max_tools=10, request_timeout=600,
                                   max_output_tokens=1536, resume_run=None, repair_note='')
            with patch.object(run_d01, 'REPO', root), patch.object(run_d01, 'prepare_git', return_value='prepared'), \
                 patch.object(run_d01, 'ModelClient', FakeClient), \
                 patch.object(run_d01, 'git', return_value=SimpleNamespace(returncode=0, stdout='fixture-commit\n')), \
                 patch('harness.coding_tools.run_acceptance', side_effect=fake_browser), redirect_stdout(io.StringIO()):
                self.assertEqual(run_d01.run(args, trace), 0)
            summary = json.loads((trace.root / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(summary['task'], 'D02-filesystem')
            self.assertTrue(summary['acceptance_passed'])
            self.assertEqual(summary['harness_read_calls'], 1)
            self.assertEqual(summary['harness_checkpoints'], 1)
            self.assertEqual(summary['model_tool_calls'], 2)
            self.assertEqual(seen[0]['source_memory'][0]['ranges'][0]['content'], 'before')
            self.assertEqual(seen[0]['latest_check']['error'], 'missing API')
            self.assertEqual((root / 'product/fixture.txt').read_bytes(), b'after')
            self.assertEqual((trace.root / 'initial-workspace/fixture.txt').read_bytes(), b'before')
            source_workspace(root, trace.run_id, trace, stage='filesystem')


if __name__ == '__main__':
    unittest.main()
