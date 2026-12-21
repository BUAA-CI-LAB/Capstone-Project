import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from harness import check_ui_shell, check_ui_apps
from harness.coding_tools import CodingTools
from harness.run_d01 import ArgumentRecovery
from harness.trace import Trace
from harness.source_policy import APP_STAGES, source_selection
from harness.stages import stage_spec, acceptance_timeout


def keypad(rows, columns):
    return [{'x': c * 42, 'y': r * 32, 'width': 40, 'height': 30}
            for r in range(rows) for c in range(columns)]


class StudyOSUITests(unittest.TestCase):
    def test_both_stages_registered_with_fixed_acceptance_and_bounded_sources(self):
        files = dict.fromkeys(('index.html', 'styles.css', 'theme.css', 'ui-menu.js',
                               'ui-apps.css', 'fs.js', 'notes.js'), 'hash')
        for stage, module in (('ui-shell', 'harness.check_ui_shell'), ('ui-apps', 'harness.check_ui_apps')):
            with self.subTest(stage=stage):
                spec = stage_spec(stage)
                self.assertEqual(spec.checker, module)
                self.assertTrue((Path(__file__).resolve().parents[1] / 'tasks' / spec.task_file).is_file())
                self.assertIn(stage, APP_STAGES)
                self.assertEqual(acceptance_timeout(stage), 120)
                selected = source_selection(stage, files)
                self.assertEqual(set(selected['selected_paths']),
                                 {'index.html', 'styles.css', 'theme.css', 'ui-menu.js', 'ui-apps.css'})
                self.assertEqual(set(selected['not_preloaded_paths']), {'fs.js', 'notes.js'})
        self.assertEqual(acceptance_timeout('desktop-settings'), 60)

    def test_existing_regression_failure_blocks_s02(self):
        with tempfile.TemporaryDirectory() as tmp:
            for app_exercise in (None, check_ui_apps.exercise):
                output = Path(tmp) / ('apps' if app_exercise else 'shell')
                with patch.object(check_ui_shell, 'check_previous',
                                  return_value={'passed': False, 'error': 'fixture regression failed'}):
                    result = check_ui_shell.check(Path(tmp) / 'product', output, app_exercise)
                self.assertFalse(result['passed'])
                self.assertIn('fixture regression failed', result['error'])
                self.assertEqual(result['viewports'], {})
                self.assertEqual(json.loads((output / 'result.json').read_text(encoding='utf-8')), result)

    def test_keypad_real_grid_and_rejects_horizontal_row_tiny_or_overlapping_keys(self):
        self.assertEqual(check_ui_apps.keypad_geometry(keypad(5, 4)[:17]), [4, 4, 4, 4, 1])
        for boxes in (keypad(1, 17), [{**b, 'height': 12} for b in keypad(5, 4)],
                      keypad(5, 4) + [keypad(5, 4)[0]], [None]):
            with self.assertRaises(AssertionError):
                check_ui_apps.keypad_geometry(boxes)

    def test_contrast_math_and_transparent_background(self):
        black, white = check_ui_apps.rgba('rgb(0, 0, 0)'), check_ui_apps.rgba('rgb(255, 255, 255)')
        self.assertAlmostEqual(check_ui_apps.contrast_ratio(black, white), 21)
        self.assertAlmostEqual(check_ui_apps.contrast_ratio(white, white), 1)
        bg = check_ui_apps.composite(check_ui_apps.rgba('rgba(0, 0, 0, 0)'), white)
        self.assertEqual(bg, white)
        self.assertLess(check_ui_apps.contrast_ratio(check_ui_apps.rgba('rgb(180, 180, 180)'), white), 4.5)

    def test_ui_repeated_shell_listing_is_remembered_and_disabled_until_product_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = CodingTools(root / 'product', Trace(root / 'traces'), stage='ui-shell')
            (tools.root / 'index.html').write_text('fixture', encoding='utf-8')
            with patch('harness.coding_tools.shell_command', return_value={
                'exit_code': 0, 'stdout': 'index.html\n', 'stderr': ''
            }) as shell:
                for command in ('ls', 'ls -la'):
                    self.assertEqual(tools.call('run_shell', {'command': command}, 5)['exit_code'], 0)
                self.assertNotIn('run_shell', {t['function']['name'] for t in tools.available_tools()})
                self.assertIn('write_file', {t['function']['name'] for t in tools.available_tools()})
                self.assertEqual(tools.progress()['latest_shell_observation']['stdout'], 'index.html\n')
                self.assertIn('shell_loop_guard', tools.call('run_shell', {'command': 'ls'}, 5)['error'])
                self.assertEqual(shell.call_count, 2)
                tools.call('write_file', {'path': 'index.html', 'content': 'modified'}, 5)
                self.assertIn('run_shell', {t['function']['name'] for t in tools.available_tools()})
                self.assertNotIn('latest_shell_observation', tools.progress())
                self.assertEqual(tools.call('run_shell', {'command':'ls'}, 5)['exit_code'], 0)
                self.assertEqual(shell.call_count, 3)
            self.assertTrue(any(event['kind'] == 'shell_loop_guard' for event in tools.trace.events))

    def test_shell_guard_does_not_change_non_ui_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = CodingTools(root / 'product', Trace(root / 'traces'), stage='smoke')
            with patch('harness.coding_tools.shell_command', return_value={'exit_code': 0, 'stdout': ''}) as shell:
                for _ in range(3):
                    tools.call('run_shell', {'command': 'ls'}, 5)
                self.assertEqual(shell.call_count, 3)
                self.assertIn('run_shell', {t['function']['name'] for t in tools.available_tools()})

    def test_wrong_write_fields_report_exact_difference_and_named_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = CodingTools(root / 'product', Trace(root / 'traces'), stage='ui-apps')
            rejected = tools.call('write_file', {'file_path': 'ui-apps.css', 'content': 'fixture'}, 5)
            self.assertEqual(rejected['error_code'], 'tool_argument_schema_mismatch')
            self.assertEqual(rejected['missing_fields'], ['path'])
            self.assertEqual(rejected['unexpected_fields'], ['file_path'])
            self.assertEqual(tools.hashes(), {})
            calls = [{'function': {'name': 'write_file'}}]
            recovery = ArgumentRecovery()
            recovery.observe(calls, [rejected])
            messages, available, choice = recovery.request([], tools.available_tools(), tools.trace)
            self.assertEqual(choice, {'type': 'function', 'function': {'name': 'write_file'}})
            self.assertEqual([t['function']['name'] for t in available], ['write_file'])
            # A truncated or text-only retry skips observe() in the main loop.
            self.assertEqual(recovery.request([], tools.available_tools(), tools.trace)[2], 'auto')
            self.assertIn('file_path', messages[-1]['content'])
            self.assertIn('content, path', messages[-1]['content'])
            recovery.observe(calls, [rejected])
            with self.assertRaisesRegex(ValueError, 'repeated_tool_argument_error'):
                recovery.observe(calls, [rejected])
            accepted = tools.call('write_file', {'path': 'ui-apps.css', 'content': 'fixture'}, 5)
            self.assertTrue(accepted['changed'])
            recovery.observe(calls, [accepted])
            self.assertEqual(recovery.request([], tools.available_tools(), tools.trace)[2], 'auto')


if __name__ == '__main__':
    unittest.main()
