import ast
import inspect
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from harness import check_files_notes
from harness.check_files_notes import InteractionLog, check
from harness.coding_tools import CodingTools, TOOLS
from harness.context_smoke import inspect_product
from harness.source_policy import source_selection, STABLE_DEPENDENCIES
from harness.stages import stage_spec
from harness.trace import Trace


class FilesNotesStageTests(unittest.TestCase):
    def test_new_stage_selects_integration_sources_and_keeps_new_modules(self):
        paths = ['index.html', 'styles.css', 'notes-ui.js', 'files-ui.js', *STABLE_DEPENDENCIES]
        selection = source_selection('files-notes', dict.fromkeys(paths, 'fixture'))
        self.assertEqual(set(selection['selected_paths']), {'index.html', 'styles.css', 'notes-ui.js', 'files-ui.js'})
        self.assertEqual(set(selection['not_preloaded_paths']), STABLE_DEPENDENCIES)
        self.assertEqual(stage_spec('files-notes').task_id, 'D03-files-notes')
        self.assertEqual(stage_spec('files-notes').trace_dir, 'd03-files-notes')

    def test_previous_stages_still_preload_all_actual_files(self):
        for stage in ('filesystem', 'window-snap'):
            self.assertEqual(source_selection(stage, {'fs.js': 'a', 'app.js': 'b'})['selected_paths'], ['app.js', 'fs.js'])

    def test_application_stage_keeps_current_file_facts_without_redundant_listing_tool(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tools = CodingTools(root / 'product', Trace(root / 'traces'), stage='files-notes')
            (tools.root / 'fixture.txt').write_text('existing source', encoding='utf-8')
            names = {t['function']['name'] for t in tools.available_tools()}
            self.assertNotIn('list_files', names)
            self.assertIn('read_file', names)
            facts = tools.progress()['files']
            self.assertEqual([f['path'] for f in facts], ['fixture.txt'])
            self.assertEqual(facts[0]['sha256'], tools.hashes()['fixture.txt'])
            old_stage = CodingTools(root / 'other', Trace(root / 'old-traces'), stage='filesystem')
            self.assertIn('list_files', {t['function']['name'] for t in old_stage.available_tools()})

    def test_not_preloaded_dependency_remains_readable_and_is_not_claimed_observed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            product = root / 'product'; product.mkdir()
            for name in ('index.html', 'styles.css', 'fs.js'):
                (product / name).write_text('fixture ' + name, encoding='utf-8')
            trace = Trace(root / 'traces')
            tools = inspect_product(product, trace, 'files-notes')
            self.assertEqual({s['path'] for s in tools.sources()}, {'index.html', 'styles.css'})
            self.assertIn('fs.js', tools.hashes())
            self.assertIn('read_file', {t['function']['name'] for t in tools.available_tools()})
            self.assertEqual(tools.call('read_file', {'path': 'fs.js', 'start_line': 1}, 1)['content'], 'fixture fs.js')
            self.assertEqual({s['path'] for s in tools.sources()}, {'index.html', 'styles.css', 'fs.js'})
            self.assertEqual((product / 'fs.js').read_text(), 'fixture fs.js')

    def test_read_schema_excludes_complete_files_without_mutating_global_schema(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tools = CodingTools(root / 'product', Trace(root / 'traces'), stage='files-notes')
            for name in ('a.txt', 'b.txt'):
                (tools.root / name).write_text('fixture source', encoding='utf-8')
            tools.call('read_file', {'path': 'a.txt', 'start_line': 1}, 1)
            declaration = next(t for t in tools.available_tools() if t['function']['name'] == 'read_file')
            self.assertEqual(declaration['function']['parameters']['properties']['path']['enum'], ['b.txt'])
            original = next(t for t in TOOLS if t['function']['name'] == 'read_file')
            self.assertNotIn('enum', original['function']['parameters']['properties']['path'])

    def test_complete_model_reread_is_rejected_but_real_new_version_can_be_read(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tools = CodingTools(root / 'product', Trace(root / 'traces'), stage='files-notes')
            (tools.root / 'fixture.txt').write_text('original', encoding='utf-8')
            tools.call('read_file', {'path': 'fixture.txt', 'start_line': 1}, 1)
            reread = tools.call('read_file', {'path': 'fixture.txt', 'start_line': 1}, 1)
            self.assertIn('source_already_in_memory', reread['error'])
            self.assertEqual(tools.trace.events[-1]['status'], 'error')
            (tools.root / 'fixture.txt').write_text('new version', encoding='utf-8')
            declaration = next(t for t in tools.available_tools() if t['function']['name'] == 'read_file')
            self.assertEqual(declaration['function']['parameters']['properties']['path']['enum'], ['fixture.txt'])
            self.assertEqual(tools.call('read_file', {'path': 'fixture.txt', 'start_line': 1}, 1)['content'], 'new version')

    def test_partial_file_pages_remain_readable_and_harness_reads_are_recorded_honestly(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tools = CodingTools(root / 'product', Trace(root / 'traces'), stage='files-notes')
            (tools.root / 'fixture.txt').write_text('fixture\n' * 95, encoding='utf-8')
            first = tools.call('read_file', {'path': 'fixture.txt', 'start_line': 1}, 1)
            self.assertEqual(first['next_start_line'], 81)
            self.assertIn('read_file', {t['function']['name'] for t in tools.available_tools()})
            tools.call('read_file', {'path': 'fixture.txt', 'start_line': 81}, 1)
            self.assertNotIn('read_file', {t['function']['name'] for t in tools.available_tools()})
            observed = tools.call('read_file', {'path': 'fixture.txt', 'start_line': 1}, 1, origin='harness')
            self.assertNotIn('error', observed)
            self.assertEqual(tools.trace.events[-1]['origin'], 'harness')

    def test_ui_log_preserves_action_arguments_and_actual_success(self):
        result = {'ui_actions': []}
        answer = InteractionLog(result).do('fill', lambda value: len(value), '中文\ntext')
        self.assertEqual(answer, 7)
        self.assertEqual(result['ui_actions'][0]['arguments'], ['中文\ntext'])
        self.assertEqual(result['ui_actions'][0]['status'], 'ok')
        self.assertGreaterEqual(result['ui_actions'][0]['latency_ms'], 0)

    def test_ui_error_stays_recorded_and_does_not_become_success(self):
        result = {'ui_actions': []}
        def fail():
            raise RuntimeError('fixture click failure')
        with self.assertRaisesRegex(RuntimeError, 'click failure'):
            InteractionLog(result).do('delete', fail)
        self.assertEqual(result['current_step'], 'delete')
        self.assertEqual(result['ui_actions'][0]['status'], 'error')
        self.assertIn('click failure', result['ui_actions'][0]['error'])

    def test_failed_fs_regression_blocks_ui_stage_success(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch('harness.check_files_notes.check_fs', return_value={'passed': False, 'error': 'persistence broken'}):
                result = check(root / 'product', root / 'check')
            self.assertFalse(result['passed'])
            self.assertEqual(result['ui_actions'], [])
            self.assertIn('persistence broken', result['error'])
            self.assertEqual(json.loads((root / 'check/result.json').read_text(encoding='utf-8'))['task'], 'D03-files-notes')

    def test_ui_stage_routes_only_to_its_fixed_checker(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tools = CodingTools(root / 'product', Trace(root / 'traces'), stage='files-notes')
            def fake_process(args, **kwargs):
                self.assertEqual(args[2], 'harness.check_files_notes')
                output = Path(args[args.index('--output') + 1]); output.mkdir()
                (output / 'result.json').write_text('{"passed":false,"error":"fixture UI missing"}')
                return SimpleNamespace(returncode=1, stdout='', stderr='')
            with patch('harness.coding_tools.run_acceptance', side_effect=fake_process):
                self.assertFalse(tools.call('run_check', {}, 60)['passed'])
            self.assertFalse(tools.accepted())

    def test_ui_exercise_never_uses_fs_mutations_as_a_substitute_for_user_actions(self):
        tree = ast.parse(inspect.getsource(check_files_notes.exercise))
        methods = [node.args[2].value for node in ast.walk(tree)
                   if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'api']
        self.assertTrue(methods)
        self.assertEqual(set(methods), {'readFile'})


if __name__ == '__main__':
    unittest.main()
