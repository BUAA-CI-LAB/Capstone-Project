import ast
import inspect
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from harness import check_terminal_calculator
from harness.check_terminal_calculator import numeric_result, contains_entry, check
from harness.coding_tools import CodingTools
from harness.source_policy import source_selection, STABLE_DEPENDENCIES
from harness.stages import stage_spec
from harness.trace import Trace


class TerminalCalculatorTests(unittest.TestCase):
    def test_numeric_oracle_allows_float_rounding_and_negative_values(self):
        self.assertEqual(numeric_result(' 3.75 ', 3.75), 3.75)
        self.assertEqual(numeric_result('-3', -3), -3)
        numeric_result('0.30000000000000004', 0.3)

    def test_numeric_oracle_rejects_nan_infinity_wrong_values_and_labels(self):
        for bad in ('NaN', 'Infinity', '-inf', '结果：12', '', None, '11'):
            with self.subTest(bad=bad), self.assertRaises(AssertionError):
                numeric_result(bad, 12)

    def test_ls_oracle_matches_whole_entries_and_optional_directory_suffix(self):
        contains_entry('任务.txt\n笔记/\n', '任务.txt')
        contains_entry('任务.txt\n笔记/\n', '笔记')
        with self.assertRaises(AssertionError):
            contains_entry('old-任务.txt\n', '任务.txt')

    def test_stage_preloads_new_modules_and_does_not_claim_old_app_sources(self):
        paths = ['index.html', 'styles.css', 'terminal.js', 'calculator.js', 'notes.js', 'files.js', *STABLE_DEPENDENCIES]
        selection = source_selection('terminal-calculator', dict.fromkeys(paths, 'fixture'))
        self.assertEqual(set(selection['selected_paths']), {'index.html', 'styles.css', 'terminal.js', 'calculator.js'})
        self.assertEqual(set(selection['not_preloaded_paths']), STABLE_DEPENDENCIES | {'notes.js', 'files.js'})
        self.assertEqual(stage_spec('terminal-calculator').task_id, 'D03-terminal-calculator')
        self.assertEqual(stage_spec('terminal-calculator').trace_dir, 'd03-terminal-calculator')

    def test_new_stage_reuses_versioned_read_guards(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tools = CodingTools(root / 'product', Trace(root / 'traces'), stage='terminal-calculator')
            (tools.root / 'fixture.txt').write_text('fixture', encoding='utf-8')
            self.assertNotIn('list_files', {t['function']['name'] for t in tools.available_tools()})
            tools.call('read_file', {'path': 'fixture.txt', 'start_line': 1}, 1)
            self.assertIn('source_already_in_memory', tools.call('read_file', {'path': 'fixture.txt', 'start_line': 1}, 1)['error'])

    def test_old_app_regression_failure_prevents_new_stage_success(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch('harness.check_terminal_calculator.check_apps', return_value={'passed': False, 'error': 'duplicate protection broken'}):
                result = check(root / 'product', root / 'check')
            self.assertFalse(result['passed'])
            self.assertEqual(result['ui_actions'], [])
            self.assertEqual(result['terminal_commands'], [])
            self.assertIn('duplicate protection broken', result['error'])
            self.assertEqual(json.loads((root / 'check/result.json').read_text(encoding='utf-8'))['task'], 'D03-terminal-calculator')

    def test_new_stage_routes_only_to_fixed_checker(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tools = CodingTools(root / 'product', Trace(root / 'traces'), stage='terminal-calculator')
            def fake_process(args, **kwargs):
                self.assertEqual(args[2], 'harness.check_terminal_calculator')
                output = Path(args[args.index('--output') + 1]); output.mkdir()
                (output / 'result.json').write_text('{"passed":false}')
                return SimpleNamespace(returncode=1, stdout='', stderr='')
            with patch('harness.coding_tools.run_acceptance', side_effect=fake_process):
                self.assertFalse(tools.call('run_check', {}, 60)['passed'])
            self.assertFalse(tools.accepted())

    def test_new_ui_scenario_uses_only_read_only_fs_oracle(self):
        tree = ast.parse(inspect.getsource(check_terminal_calculator.exercise))
        methods = [node.args[2].value for node in ast.walk(tree)
                   if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'api']
        self.assertTrue(methods)
        self.assertEqual(set(methods), {'readFile'})


if __name__ == '__main__':
    unittest.main()
