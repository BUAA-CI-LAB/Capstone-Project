import json
from pathlib import Path
import tempfile
import unittest

from evaluation.compare_odyssey import compare, load_run


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.base, self.opt = self.root / 'before', self.root / 'after'
        self.write(self.base, 'baseline', False)
        self.write(self.opt, 'optimized', True)

    def write(self, root, profile, passed):
        trace = root / 'agent/traces/fixture/run'
        trace.mkdir(parents=True)
        summary = {'source_commit': profile, 'profile': profile, 'tasks_attempted': 1,
            'status_counts': {'model_completed': 1}, 'wall_s': 10, 'llm_calls': 3, 'tool_calls': 4,
            'total_tokens': 100, 'ttft_s': {'mean': .2}, 'tpot_s': {'mean': .1}}
        (root / 'agent/summary.json').write_text(json.dumps(summary))
        record = {'task_id': 'fixture', 'trace': 'traces/fixture/run', 'status': 'model_completed',
                  'latency_s': 10, 'llm_calls': 3, 'tool_calls': 4, 'total_tokens': 100}
        (root / 'agent/tasks.jsonl').write_text(json.dumps(record) + '\n')
        (trace / 'task-input.json').write_text('{"id":"fixture","intent":"Create a note"}')
        (trace / 'manifest.json').write_text(json.dumps({'model': 'same-model', 'base_url': 'http://fixture/v1',
            'limits': {'max_calls': 24}, 'history_sha256': 'same-history', 'initial_file_hashes': {'data/in.txt': 'same-input'}}))
        (root / 'official-results.json').write_text(json.dumps({'passed': int(passed), 'total': 1,
                                                               'results': [{'id': 'fixture', 'passed': passed}]}))

    def test_independent_scores_and_execution_are_compared_with_same_conditions(self):
        result = compare(self.base, self.opt)
        self.assertTrue(result['fixed_conditions_match'])
        self.assertEqual(result['runs']['baseline']['accuracy'], 0)
        self.assertEqual(result['runs']['optimized']['accuracy'], 1)

    def test_changed_input_and_budget_are_explicitly_marked(self):
        path = self.opt / 'agent/traces/fixture/run/manifest.json'
        record = json.loads(path.read_text())
        record['history_sha256'] = 'changed'
        record['limits']['max_calls'] = 100
        path.write_text(json.dumps(record))
        result = compare(self.base, self.opt)
        self.assertFalse(result['fixed_conditions_match'])
        self.assertEqual(len(result['differences']), 2)

    def test_inconsistent_grading_counts_are_rejected(self):
        path = self.opt / 'official-results.json'
        record = json.loads(path.read_text())
        record['passed'] = 0
        path.write_text(json.dumps(record))
        with self.assertRaises(ValueError): load_run(self.opt)

    def test_trace_cannot_escape_into_another_directory(self):
        path = self.opt / 'agent/tasks.jsonl'
        record = json.loads(path.read_text())
        record['trace'] = '../../other/trace'
        path.write_text(json.dumps(record))
        with self.assertRaises(ValueError): load_run(self.opt)


if __name__ == '__main__':
    unittest.main()
