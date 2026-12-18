import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from harness.coding_tools import CodingTools
from harness.finalize_d01 import source_workspace
from harness.run_d01 import CheckpointPolicy, NoChangeGuard, request_messages
from harness.trace import Trace


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


class IncrementalEditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.trace = Trace(self.root / 'traces')
        self.tools = CodingTools(self.root / 'product', self.trace)
        self.tools.call('write_file', {'path': 'fixture.txt', 'content': 'first\nsecond\n'}, 1)

    def test_unique_replace_updates_real_file_and_source_memory(self):
        result = self.tools.call('replace_text', {'path': 'fixture.txt',
            'expected_sha256': digest('first\nsecond\n'), 'old': 'second', 'new': 'updated'}, 1)
        self.assertTrue(result['changed'])
        self.assertEqual((self.tools.root / 'fixture.txt').read_text(), 'first\nupdated\n')
        self.assertEqual(self.tools.sources()[0]['sha256'], digest('first\nupdated\n'))
        self.assertIn('updated', self.tools.sources()[0]['ranges'][0]['content'])

    def test_stale_or_ambiguous_replace_never_modifies_file(self):
        for sha, old in [('bad-version', 'first'), (digest('first\nsecond\n'), 'not-present'),
                         (digest('first\nsecond\n'), '\n')]:
            result = self.tools.call('replace_text', {'path': 'fixture.txt', 'expected_sha256': sha,
                                                     'old': old, 'new': 'replacement'}, 1)
            self.assertIn('error', result)
            self.assertEqual((self.tools.root / 'fixture.txt').read_text(), 'first\nsecond\n')

    def test_identical_write_is_reported_without_replacing_file(self):
        with patch('harness.coding_tools.os.replace') as replace:
            result = self.tools.call('write_file', {'path': 'fixture.txt', 'content': 'first\nsecond\n'}, 1)
        replace.assert_not_called()
        self.assertFalse(result['changed'])
        self.assertEqual(self.trace.events[-1]['files_changed'], [])

    def test_no_change_guard_stops_repeated_identical_writes(self):
        guard = NoChangeGuard()
        calls = [{'function': {'name': 'write_file'}}]
        guard.observe(calls, [{'changed': False}])
        with self.assertRaisesRegex(ValueError, 'same_content_write_without_progress'):
            guard.observe(calls, [{'changed': False}])
        self.assertEqual(guard.observe(calls, [{'changed': True}]), 0)

    def test_checkpoint_after_two_edits_or_noop_following_edit(self):
        policy = CheckpointPolicy()
        call = lambda name: [{'function': {'name': name}}]
        policy.observe(call('write_file'), [{'changed': True}])
        self.assertFalse(policy.due())
        policy.observe(call('replace_text'), [{'changed': True}])
        self.assertTrue(policy.due())
        policy.checked()
        policy.observe(call('replace_text'), [{'changed': True}])
        policy.observe(call('write_file'), [{'changed': False}])
        self.assertTrue(policy.due())

    def test_old_failure_is_marked_stale_after_actual_change(self):
        self.tools.last_check = {'passed': False, 'error': 'old fixture error'}
        self.tools.last_check_hashes = self.tools.hashes()
        self.tools.call('replace_text', {'path': 'fixture.txt', 'expected_sha256': digest('first\nsecond\n'),
                                         'old': 'second', 'new': 'new version'}, 1)
        messages = request_messages('task', 'plan', self.tools, [], self.trace)
        state = json.loads(messages[2]['content'].split('：', 1)[1])
        self.assertTrue(state['current_files_changed_since_check'])
        self.assertIn('优先验收新版本', state['next_action_hint'])

    def test_source_verifier_replays_patch_from_initial_snapshot(self):
        run_id = '20261218T000000000001Z-12345678'
        origin = self.root / 'traces/d01-window-snap' / run_id
        for name in ('workspace/product', 'initial-workspace'):
            (origin / name).mkdir(parents=True)
        (origin / 'initial-workspace/fixture.txt').write_bytes(b'first\nsecond\n')
        (origin / 'workspace/product/fixture.txt').write_bytes(b'first\nupdated\n')
        initial = {'fixture.txt': digest('first\nsecond\n')}
        (origin / 'initial-product-hashes.json').write_text(json.dumps(initial))
        (origin / 'workspace-initial-hashes.json').write_text(json.dumps(initial))
        (origin / 'summary.json').write_text(json.dumps({'run_id': run_id, 'task': 'D01-window-snap', 'status': 'budget_exhausted'}))
        (origin / 'manifest.json').write_text('{"stage":"window-snap"}')
        event = {'kind': 'tool', 'name': 'replace_text', 'status': 'ok',
                 'arguments': {'path': 'fixture.txt', 'expected_sha256': initial['fixture.txt'],
                               'old': 'second', 'new': 'updated'},
                 'result': {'sha256': digest('first\nupdated\n')}}
        (origin / 'events.jsonl').write_text(json.dumps(event) + '\n')
        _, _, actual, _ = source_workspace(self.root, run_id, self.trace, stage='window-snap')
        self.assertEqual(actual, {'fixture.txt': digest('first\nupdated\n')})
        (origin / 'initial-workspace/fixture.txt').write_text('tampered fixture')
        with self.assertRaisesRegex(ValueError, '初始源码快照与记录的哈希不符'):
            source_workspace(self.root, run_id, self.trace, stage='window-snap')


if __name__ == '__main__':
    unittest.main()
