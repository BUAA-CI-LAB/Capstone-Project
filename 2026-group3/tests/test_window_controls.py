import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from harness.check_window_controls import same_box, check
from harness.coding_tools import CodingTools
from harness.trace import Trace
from harness import finalize_d01


class ControlsTests(unittest.TestCase):
    def test_restore_geometry_requires_both_position_and_size(self):
        original = {'x': 150, 'y': 120, 'width': 320, 'height': 200}
        self.assertTrue(same_box({**original, 'x': 151.5}, original))
        self.assertFalse(same_box({**original, 'width': 480}, original))
        self.assertFalse(same_box({**original, 'y': 130}, original))
        self.assertFalse(same_box(None, original))

    def test_failed_two_windows_regression_blocks_controls_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch('harness.check_window_controls.check_two_windows',
                       return_value={'passed': False, 'error': 'fixture regression failed'}):
                result = check(root / 'product', root / 'result')
            self.assertFalse(result['passed'])
            self.assertFalse(result['regression_passed'])
            self.assertIn('fixture regression failed', result['error'])
            self.assertTrue((root / 'result/result.json').is_file())

    def test_controls_routes_only_to_fixed_controls_checker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = CodingTools(root / 'product', Trace(root / 'traces'), stage='window-controls')
            def fake_process(args, **kwargs):
                self.assertEqual(args[2], 'harness.check_window_controls')
                output = Path(args[args.index('--output') + 1])
                output.mkdir()
                (output / 'result.json').write_text('{"passed":false,"error":"fixture"}')
                return SimpleNamespace(returncode=1, stdout='', stderr='')
            with patch('harness.coding_tools.run_acceptance', side_effect=fake_process):
                result = tools.call('run_check', {}, 60, origin='harness')
            self.assertFalse(result['passed'])
            self.assertFalse(tools.accepted())

    def test_finalizer_rejects_unknown_stage(self):
        with self.assertRaisesRegex(ValueError, '不支持的收尾阶段'):
            finalize_d01.source_workspace(Path('.'), 'invalid', None, stage='arbitrary')


if __name__ == '__main__':
    unittest.main()
