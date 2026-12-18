from email import policy
from email.parser import BytesParser
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from harness.office_history import History
from harness.office_tools import OfficeTools, arithmetic
from harness.trace import Trace


class OfficeToolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.task = self.root / 'task'; (self.task / 'testbed/data').mkdir(parents=True)
        history = [{'conversation': {'session_1_date_time': '2024-01-01', 'session_1': [
            {'speaker': 'user', 'text': 'Project Redwood has a draft.', 'ts': '1'},
            {'speaker': 'AI', 'text': 'A suggestion only.', 'ts': '2'}],
            'session_2_date_time': '2024-01-02', 'session_2': [{'speaker': 'Alice', 'text': 'Redwood deadline changed.', 'ts': '3'}]}}]
        (self.task / 'chat_history.json').write_text(json.dumps(history), encoding='utf-8')
        self.history = History(self.task / 'chat_history.json')
        self.trace = Trace(self.root / 'traces')
        self.tools = OfficeTools(self.task, self.trace, self.history)

    def test_judge_external_and_hidden_paths_are_not_accessible(self):
        forbidden = ('../data/judge.json', '/etc/passwd', '/testbed/../../data/judge.json',
                     'data/../../judge.json', 'C:/secret', 'data/.env', 'judge.json', 'data\\x')
        for name in forbidden:
            with self.subTest(name=name), self.assertRaises(ValueError): self.tools.path(name)
        self.assertEqual(self.tools.path('/testbed/data/a.txt'), self.task / 'testbed/data/a.txt')

    def test_real_write_read_and_versioned_unique_patch(self):
        first = self.tools.call('write_text', {'path': 'data/a.txt', 'content': 'first\nsecond\n'})
        read = self.tools.call('read_document', {'path': 'data/a.txt', 'offset': 0})
        self.assertEqual(read['text'], 'first\nsecond\n')
        changed = self.tools.call('replace_text', {'path': 'data/a.txt', 'expected_sha256': first['sha256'], 'old': 'second', 'new': 'updated'})
        self.assertTrue(changed['changed'])
        stale = self.tools.call('replace_text', {'path': 'data/a.txt', 'expected_sha256': first['sha256'], 'old': 'first', 'new': 'wrong'})
        self.assertIn('stale', stale['error'])
        self.assertEqual(self.tools.read('data/a.txt', 0)['text'], 'first\nupdated\n')

    def test_pagination_does_not_silently_discard_the_tail(self):
        body = 'x' * 6500
        self.tools.call('write_text', {'path': 'data/a.txt', 'content': body})
        first = self.tools.read('data/a.txt', 0)
        rest = self.tools.read('data/a.txt', first['next_offset'])
        self.assertEqual(first['text'] + rest['text'], body)
        self.assertIsNone(rest['next_offset'])

    def test_word_and_spreadsheet_roundtrip_preserves_unedited_cells(self):
        doc = self.tools.call('write_docx', {'path': 'data/out.docx', 'paragraphs': ['heading', 'Body facts.']})
        self.assertNotIn('error', doc)
        self.assertEqual(self.tools.read('data/out.docx', 0)['text'], 'heading\nBody facts.')
        self.tools.call('update_spreadsheet', {'path': 'data/out.xlsx', 'sheet': '', 'cells': [{'cell': 'A1', 'value': 'keep'}, {'cell': 'B2', 'value': 10}]})
        self.tools.call('update_spreadsheet', {'path': 'data/out.xlsx', 'sheet': '', 'cells': [{'cell': 'B2', 'value': 12.5}]})
        content = json.loads(self.tools.read('data/out.xlsx', 0)['text'])
        self.assertEqual(content['rows'][0]['values'][0], 'keep')
        self.assertEqual(content['rows'][1]['values'][1], 12.5)

    def test_email_is_only_a_local_rfc_message(self):
        result = self.tools.call('write_email', {'recipient_name': 'Alice', 'sender': 'bob@example.test',
            'recipients': 'alice@example.test', 'cc': '', 'subject': 'Review: draft', 'body': 'Hello Alice'})
        self.assertNotIn('error', result)
        raw = self.tools.path(result['path']).read_bytes()
        message = BytesParser(policy=policy.default).parsebytes(raw)
        self.assertEqual(message['Subject'], 'Review: draft')
        self.assertEqual(message['To'], 'alice@example.test')
        self.assertEqual(message.get_content().strip(), 'Hello Alice')

    def test_calendar_patch_keeps_unrelated_event_and_wrapper(self):
        text = 'BEGIN:VCALENDAR\nBEGIN:VEVENT\nUID:a\nSUMMARY:old\nEND:VEVENT\nBEGIN:VEVENT\nUID:b\nSUMMARY:keep\nEND:VEVENT\nEND:VCALENDAR\n'
        saved = self.tools.call('write_text', {'path': 'calendar/Alice.ics', 'content': text})
        self.tools.call('replace_text', {'path': 'calendar/Alice.ics', 'expected_sha256': saved['sha256'], 'old': 'SUMMARY:old', 'new': 'SUMMARY:new'})
        after = self.tools.read('calendar/Alice.ics', 0)['text']
        self.assertIn('UID:b\nSUMMARY:keep', after)
        self.assertIn('END:VCALENDAR', after)

    def test_math_rejects_code_and_date_handles_leap_day(self):
        self.assertEqual(arithmetic('round(sum([2, 3, 4])/3, 2)'), 3)
        self.assertEqual(arithmetic('(8-2)*3'), 18)
        for value in ('__import__("os").getcwd()', '2**1000000', '1/0'):
            with self.assertRaises((ValueError, ZeroDivisionError)): arithmetic(value)
        self.assertEqual(self.tools.call('date_info', {'iso_date': '2024-02-28', 'days': 1})['date'], '2024-02-29')

    def test_history_keeps_speaker_dates_indices_and_searches_without_labels(self):
        hits = self.history.search('Redwood')['hits']
        self.assertEqual({hit['index'] for hit in hits}, {0, 2})
        turn = self.history.read(2, 0)
        self.assertEqual(turn['speaker'], 'Alice')
        self.assertEqual(turn['date'], '2024-01-02')
        self.assertEqual(self.history.read(0, 0)['next_index'], 1)

    def test_schema_errors_are_logged_without_writing(self):
        result = self.tools.call('write_text', {'path': 'data/a.txt', 'content': 'x', 'extra': True})
        self.assertIn('error', result)
        self.assertEqual(self.tools.hashes(), {})
        self.assertEqual(self.trace.events[-1]['status'], 'error')


if __name__ == '__main__': unittest.main()
