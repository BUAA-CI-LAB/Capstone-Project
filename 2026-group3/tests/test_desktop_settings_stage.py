import ast
import inspect
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from harness import check_desktop_settings
from harness.check_desktop_settings import check, theme_changed, wallpaper_changed
from harness.coding_tools import CodingTools
from harness.source_policy import source_selection, STABLE_DEPENDENCIES
from harness.stages import stage_spec
from harness.trace import Trace


class DesktopSettingsTests(unittest.TestCase):
    def setUp(self):
        self.light = {'theme': 'light', 'wallpaper': 'blue', 'window_background': 'rgb(255,255,255)',
                      'body_background': 'rgba(0,0,0,0)', 'body_color': 'rgb(51,51,51)',
                      'desktop_background': 'rgb(0,0,255)', 'desktop_image': 'none'}

    def test_theme_checks_actual_surface_and_text_changes(self):
        dark = {**self.light, 'window_background': 'rgb(20,20,20)', 'body_color': 'rgb(240,240,240)'}
        theme_changed(self.light, dark)
        theme_changed(self.light, {**self.light, 'body_background': 'rgb(20,20,20)', 'body_color': 'rgb(240,240,240)'})

    def test_theme_attributes_or_only_one_visual_property_cannot_pass(self):
        for after in ({**self.light, 'theme': 'dark'},
                      {**self.light, 'body_color': 'white'},
                      {**self.light, 'window_background': 'black'}):
            with self.assertRaises(AssertionError):
                theme_changed(self.light, after)

    def test_wallpaper_checks_real_background_instead_of_only_metadata(self):
        wallpaper_changed(self.light, {**self.light, 'desktop_background': 'rgb(200,80,50)'})
        wallpaper_changed(self.light, {**self.light, 'desktop_image': 'linear-gradient(red,orange)'})
        with self.assertRaises(AssertionError):
            wallpaper_changed(self.light, {**self.light, 'wallpaper': 'sunset'})

    def test_unloaded_url_background_cannot_masquerade_as_a_css_wallpaper(self):
        with self.assertRaisesRegex(AssertionError, 'URL'):
            wallpaper_changed(self.light, {**self.light, 'desktop_image': 'url("https://example.invalid/image.png")'})

    def test_settings_stage_preloads_only_new_integration_sources(self):
        deps = STABLE_DEPENDENCIES | {'files.js', 'notes.js', 'terminal.js', 'calculator.js'}
        paths = {'index.html', 'styles.css', 'settings.js', 'theme.css'} | deps
        chosen = source_selection('desktop-settings', dict.fromkeys(paths, 'fixture'))
        self.assertEqual(set(chosen['selected_paths']), {'index.html', 'styles.css', 'settings.js', 'theme.css'})
        self.assertEqual(set(chosen['not_preloaded_paths']), deps)
        self.assertEqual(stage_spec('desktop-settings').trace_dir, 'd04-desktop-settings')

    def test_previous_desktop_regression_failure_blocks_new_success(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch('harness.check_desktop_settings.check_previous', return_value={'passed': False, 'error': 'terminal regression failed'}):
                result = check(root / 'product', root / 'check')
            self.assertFalse(result['passed'])
            self.assertEqual(result['dock_states'], [])
            self.assertEqual(result['ui_actions'], [])
            self.assertIn('terminal regression failed', result['error'])
            self.assertEqual(json.loads((root / 'check/result.json').read_text(encoding='utf-8'))['task'], 'D04-desktop-settings')

    def test_fixed_settings_checker_and_existing_read_guard_are_used(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tools = CodingTools(root / 'product', Trace(root / 'traces'), stage='desktop-settings')
            (tools.root / 'fixture.txt').write_text('fixture', encoding='utf-8')
            self.assertNotIn('list_files', {t['function']['name'] for t in tools.available_tools()})
            tools.call('read_file', {'path': 'fixture.txt', 'start_line': 1}, 1)
            self.assertIn('source_already_in_memory', tools.call('read_file', {'path': 'fixture.txt', 'start_line': 1}, 1)['error'])
            def fake_process(args, **kwargs):
                self.assertEqual(args[2], 'harness.check_desktop_settings')
                output = Path(args[args.index('--output') + 1]); output.mkdir()
                (output / 'result.json').write_text('{"passed":false}')
                return SimpleNamespace(returncode=1, stdout='', stderr='')
            with patch('harness.coding_tools.run_acceptance', side_effect=fake_process):
                self.assertFalse(tools.call('run_check', {}, 60)['passed'])
            self.assertFalse(tools.accepted())

    def test_settings_ui_scenario_never_writes_files_through_oracle(self):
        tree = ast.parse(inspect.getsource(check_desktop_settings.exercise))
        methods = [node.args[2].value for node in ast.walk(tree)
                   if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'api']
        self.assertTrue(methods)
        self.assertEqual(set(methods), {'readFile'})


if __name__ == '__main__':
    unittest.main()
