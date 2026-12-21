from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from harness.context_smoke import inspect_product, inspect_stage
from harness.coding_tools import CodingTools
from harness.trace import Trace


class SourceContextTests(unittest.TestCase):
    def test_readonly_preflight_collects_complete_paginated_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            product = root / 'product'
            product.mkdir()
            original = 'fixture line\n' * 95
            (product / 'fixture.txt').write_text(original, encoding='utf-8')
            trace = Trace(root / 'traces')
            tools = inspect_product(product, trace, 'window-controls')
            self.assertEqual((product / 'fixture.txt').read_text(), original)
            self.assertTrue(tools.sources()[0]['complete'])
            events = [e for e in trace.events if e['kind'] == 'tool']
            self.assertEqual(len(events), 2)
            self.assertTrue(all(e['origin'] == 'harness' and e['name'] == 'read_file' for e in events))
            self.assertEqual({t['function']['name'] for t in tools.available_tools()}, {'write_file', 'replace_text', 'run_check', 'run_shell'})

    def test_missing_product_is_rejected_without_creating_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, 'product不存在'):
                inspect_product(root / 'missing', Trace(root / 'traces'), 'window-controls')
            self.assertFalse((root / 'missing').exists())

    def test_resume_preflight_reads_unpublished_source_instead_of_formal_product(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'product').mkdir()
            (root / 'product/fixture.txt').write_text('formal', encoding='utf-8')
            origin = root / 'source-run'
            work = origin / 'workspace/product'
            work.mkdir(parents=True)
            (work / 'fixture.txt').write_text('inherited', encoding='utf-8')
            (work / 'new.txt').write_text('unpublished source', encoding='utf-8')
            trace = Trace(root / 'traces')
            hashes = CodingTools(work, trace).hashes()
            with patch('harness.finalize_d01.source_workspace', return_value=(origin, {}, hashes, {})) as validate:
                tools = inspect_stage(root, trace, 'filesystem', 'fixture-run')
            validate.assert_called_once_with(root, 'fixture-run', trace, stage='filesystem')
            self.assertEqual(tools.hashes(), hashes)
            self.assertEqual((tools.root / 'fixture.txt').read_text(), 'inherited')
            self.assertEqual((root / 'product/fixture.txt').read_text(), 'formal')
            self.assertEqual((work / 'new.txt').read_text(), 'unpublished source')
            self.assertEqual(trace.events[-1]['resume_source_run'], 'fixture-run')

    def test_invalid_resume_source_does_not_fall_back_to_formal_product(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trace = Trace(root / 'traces')
            with patch('harness.finalize_d01.source_workspace', side_effect=ValueError('source changed')):
                with self.assertRaisesRegex(ValueError, 'source changed'):
                    inspect_stage(root, trace, 'filesystem', 'fixture-run')
            self.assertFalse((trace.root / 'workspace/product').exists())


if __name__ == '__main__':
    unittest.main()
