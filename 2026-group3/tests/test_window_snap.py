import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from harness.check_window_snap import usable_area, snapped_box, within, check
from harness.coding_tools import CodingTools
from harness.trace import Trace


class SnapTests(unittest.TestCase):
    def test_area_uses_actual_taskbar_and_supports_nonzero_origin(self):
        area = usable_area({'x': 10, 'y': 20, 'width': 1280, 'height': 800},
                           {'x': 10, 'y': 772, 'width': 1280, 'height': 48})
        self.assertEqual(area, {'x': 10, 'y': 20, 'width': 1280, 'height': 752})
        left, right = snapped_box(area, 'left'), snapped_box(area, 'right')
        self.assertEqual(left['x'], 10)
        self.assertEqual(right['x'], 650)
        self.assertEqual(left['width'] + right['width'], area['width'])
        self.assertTrue(within(left, area))
        self.assertTrue(within(right, area))

    def test_bounds_reject_windows_that_hide_controls_off_screen(self):
        area = {'x': 0, 'y': 0, 'width': 1280, 'height': 752}
        box = {'x': 800, 'y': 452, 'width': 480, 'height': 300}
        self.assertTrue(within(box, area))
        self.assertFalse(within({**box, 'x': 820}, area))
        self.assertFalse(within({**box, 'y': 470}, area))
        self.assertFalse(within({**box, 'x': -50}, area))
        with self.assertRaises(ValueError):
            snapped_box(area, 'unknown')

    def test_bad_workspace_geometry_is_rejected(self):
        with self.assertRaises(AssertionError):
            usable_area({'x': 0, 'y': 0, 'width': 1280, 'height': 800},
                        {'x': 0, 'y': 300, 'width': 1280, 'height': 48})

    def test_old_controls_regression_failure_blocks_snap_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch('harness.check_window_snap.check_controls',
                       return_value={'passed': False, 'error': 'fixture regression failure'}):
                result = check(root / 'product', root / 'result')
            self.assertFalse(result['passed'])
            self.assertFalse(result['regression_passed'])
            self.assertIn('fixture regression failure', result['error'])
            self.assertEqual(json.loads((root / 'result/result.json').read_text(encoding='utf-8'))['task'], 'D01-window-snap')

    def test_stage_selects_fixed_snap_checker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = CodingTools(root / 'product', Trace(root / 'traces'), stage='window-snap')
            def fake_process(args, **kwargs):
                self.assertEqual(args[2], 'harness.check_window_snap')
                output = Path(args[args.index('--output') + 1]); output.mkdir()
                (output / 'result.json').write_text('{"passed":false}')
                return SimpleNamespace(returncode=1, stdout='', stderr='')
            with patch('harness.coding_tools.run_acceptance', side_effect=fake_process):
                result = tools.call('run_check', {}, 60)
            self.assertFalse(result['passed'])
            self.assertFalse(tools.accepted())


if __name__ == '__main__':
    unittest.main()
