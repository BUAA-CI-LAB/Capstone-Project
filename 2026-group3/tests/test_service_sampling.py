import io
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from harness.service_sampling import MetricsSampler


class SamplerTests(unittest.TestCase):
    def test_sampling_uses_metrics_root_and_keeps_key_out_of_artifacts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'metrics'
            entered = threading.Event()
            def opening(request, **kwargs):
                self.assertEqual(request.full_url, 'http://fixture:8103/metrics')
                entered.set()
                return io.BytesIO(b'# HELP fixture\nfixture 2\n')
            sampler = MetricsSampler(SimpleNamespace(base_url='http://fixture:8103/v1', api_key='NOT-FOR-LOGS'), root)
            with patch('harness.service_sampling.urlopen', side_effect=opening):
                sampler.start()
                self.assertTrue(entered.wait(2))
                self.assertTrue(sampler.stop()['stopped'])
            row = json.loads((root / 'index.jsonl').read_text().splitlines()[0])
            self.assertEqual(row['status'], 'ok')
            self.assertIn('utc', row)
            self.assertIn('monotonic_s', row)
            self.assertEqual((root / row['file']).read_bytes(), b'# HELP fixture\nfixture 2\n')
            self.assertTrue(all(b'NOT-FOR-LOGS' not in path.read_bytes() for path in root.iterdir()))

    def test_sampling_errors_are_recorded_without_fake_zero_metrics(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'metrics'
            entered = threading.Event()
            def fail(*args, **kwargs):
                entered.set()
                raise OSError('fixture unavailable')
            sampler = MetricsSampler(SimpleNamespace(base_url='http://fixture/v1', api_key='EMPTY'), root)
            with patch('harness.service_sampling.urlopen', side_effect=fail):
                sampler.start()
                self.assertTrue(entered.wait(2))
                sampler.stop()
            row = json.loads((root / 'index.jsonl').read_text().splitlines()[0])
            self.assertEqual(row['status'], 'error')
            self.assertIn('unavailable', row['error'])
            self.assertNotIn('file', row)


if __name__ == '__main__': unittest.main()
