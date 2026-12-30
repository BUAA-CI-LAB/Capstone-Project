import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation.prepare_odyssey import blob_sha, download


class OfficeSetupTests(unittest.TestCase):
    def test_download_checks_official_blob_and_reuses_only_identical_source(self):
        with tempfile.TemporaryDirectory() as temp:
            body = b'official fixture source\n'
            manifest = {'repository': 'fixture/repo', 'revision': 'abc', 'prefix': 'kit',
                        'files': [{'path': 'README.md', 'size': len(body), 'sha': blob_sha(body)}]}
            root = Path(temp) / 'kit'
            with patch('evaluation.prepare_odyssey.urlopen', return_value=io.BytesIO(body)) as fetch:
                download(root, manifest)
            self.assertEqual((root / 'README.md').read_bytes(), body)
            self.assertIn('/abc/kit/README.md', fetch.call_args.args[0])
            with patch('evaluation.prepare_odyssey.urlopen') as fetching:
                download(root, manifest)
            fetching.assert_not_called()
            (root / 'README.md').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'differs'):
                download(root, manifest)
            self.assertEqual((root / 'README.md').read_bytes(), b'changed')

    def test_wrong_source_hash_never_creates_a_trusted_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'kit'
            manifest = {'repository': 'fixture/repo', 'revision': 'abc', 'prefix': 'kit',
                        'files': [{'path': 'README.md', 'size': 3, 'sha': '0' * 40}]}
            with patch('evaluation.prepare_odyssey.urlopen', return_value=io.BytesIO(b'bad')):
                with self.assertRaises(ValueError): download(root, manifest)
            self.assertFalse((root / 'README.md').exists())

    def test_traversal_in_source_manifest_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'kit'
            manifest = {'files': [{'path': '../outside', 'size': 0, 'sha': 'fixture'}]}
            with self.assertRaises(ValueError): download(root, manifest)
            self.assertFalse((root.parent / 'outside').exists())


if __name__ == '__main__': unittest.main()
