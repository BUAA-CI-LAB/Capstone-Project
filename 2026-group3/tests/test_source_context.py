from pathlib import Path
import tempfile
import unittest

from harness.context_smoke import inspect_product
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
            self.assertEqual({t['function']['name'] for t in tools.available_tools()}, {'write_file', 'replace_text', 'run_check'})

    def test_missing_product_is_rejected_without_creating_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, 'product不存在'):
                inspect_product(root / 'missing', Trace(root / 'traces'), 'window-controls')
            self.assertFalse((root / 'missing').exists())


if __name__ == '__main__':
    unittest.main()
