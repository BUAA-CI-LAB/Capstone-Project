import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from harness import check_ui_shell, check_ui_apps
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


if __name__ == '__main__':
    unittest.main()
