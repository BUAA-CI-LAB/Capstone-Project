import importlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harness import check_studyos_files as checks
from harness.run_studyos_files import ORDER
from harness.source_policy import source_selection, APP_STAGES
from harness.stages import stage_spec, acceptance_timeout


class FileStages(unittest.TestCase):
    def test_registration(self):
        for stage in ORDER:
            spec = stage_spec(stage)
            self.assertTrue(callable(importlib.import_module(spec.checker).main))
            self.assertTrue((Path(__file__).resolve().parents[1]/'tasks'/spec.task_file).is_file())
            self.assertEqual(acceptance_timeout(stage), 180)
            self.assertIn(stage, APP_STAGES)

    def test_sources(self):
        paths = ['fs.js', 'files.js','files-transfer.js','documents.js','index.html','terminal.js']
        for stage in ORDER:
            result = source_selection(stage, dict.fromkeys(paths))
            self.assertEqual(set(result['selected_paths']), set(paths[:4]))

    def test_previous_failure_blocks_all_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            for stage in ORDER:
                with patch.object(checks,'shell_check',return_value={'passed':False,'error':'fixture'}):
                    result = checks.check(Path(tmp),Path(tmp)/stage,stage)
                self.assertFalse(result['passed'])
                self.assertIn('fixture', result['error'])

    def test_pdf_fixture(self):
        pdf = checks.pdf_bytes()
        offset = int(pdf.split(b'startxref\n')[1].splitlines()[0])
        self.assertTrue(pdf[offset:].startswith(b'xref'))
