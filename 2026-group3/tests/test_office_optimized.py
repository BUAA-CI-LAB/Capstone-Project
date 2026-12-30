from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

from harness import office_agent
from harness.client import ModelError
from harness.office_agent import messages, run_task
from harness.office_history import History
from harness.office_optimized import OptimizedOfficeTools, contextual_search
from harness.office_tools import OfficeTools, arithmetic
from harness.trace import Trace


def final(text='finished'):
    return {'choices': [{'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': text}}]}


def tool(name, args):
    return {'choices': [{'finish_reason': 'tool_calls', 'message': {'role': 'assistant', 'content': None,
            'tool_calls': [{'id': uuid4().hex, 'type': 'function',
                            'function': {'name': name, 'arguments': json.dumps(args)}}]}}]}


class OptimizedTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.task = self.root / 'task'
        (self.task / 'testbed/data').mkdir(parents=True)
        self.marker = 'SOURCE-' + uuid4().hex
        (self.task / 'task.json').write_text(json.dumps({'id': 'random-fixture', 'user': 'Someone',
            'intent': 'Create a Redwood report from the document and user instructions.', 'date': '2026-01-10'}))
        self.fixture = [{'conversation': {
            'session_1_date_time': '2026-01-01', 'session_1': [
                {'speaker': 'AI', 'text': 'Perhaps Redwood should use a table.', 'ts': 'a'},
                {'speaker': 'user', 'text': 'Redwood output should be data/my-draft.txt.', 'ts': 'b'},
                {'speaker': 'AI', 'text': 'I understand the requested path.', 'ts': 'c'}],
            'session_2_date_time': '2026-01-03', 'session_2': [
                {'speaker': 'Person', 'text': 'Changed my mind: Redwood should use paragraphs.', 'ts': 'd'},
                {'speaker': 'agent', 'text': 'That later request replaces the table suggestion.', 'ts': 'e'}]}}]
        (self.task / 'chat_history.json').write_text(json.dumps(self.fixture))
        (self.task / 'testbed/data/source.txt').write_text(self.marker)
        self.history = History(self.task / 'chat_history.json')
        self.trace = Trace(self.root / 'traces')
        self.tools = OptimizedOfficeTools(self.task, self.trace, self.history)

    def test_search_includes_sessions_and_user_neighbours_with_original_provenance(self):
        result = contextual_search(self.history, 'Redwood')
        turns = [turn for match in result['matches'] for turn in match['turns']]
        self.assertEqual({turn['session'] for turn in turns}, {'session_1', 'session_2'})
        for turn in turns:
            source = self.history.turns[turn['index']]
            self.assertEqual(turn['text'], source['text'][:len(turn['text'])])
            self.assertEqual(turn['speaker'], source['speaker'])
            self.assertEqual(turn['date'], source['date'])
        self.assertEqual(len(turns), len({turn['index'] for turn in turns}))

    def test_empty_search_and_empty_history_do_not_invent_evidence(self):
        self.assertEqual(contextual_search(self.history, 'unknownmarker')['matches'], [])
        with self.assertRaises(ValueError): contextual_search(self.history, '...')

    def test_adjacent_history_does_not_cross_sessions(self):
        result = self.tools.call('history_read', {'index': 2, 'offset': 0})
        self.assertTrue(all(t['session'] == 'session_1' for t in result['neighbours']))
        self.assertEqual(result['neighbours'][0]['index'], 1)

    def test_search_excerpt_has_continuation_and_total_text_bound(self):
        self.history.turns[1]['text'] = 'Redwood ' * 1500
        # Ranking still uses the initialized lexical index; returned source is exact.
        result = contextual_search(self.history, 'Redwood')
        turns = [turn for hit in result['matches'] for turn in hit['turns']]
        long = next(turn for turn in turns if turn['index'] == 1)
        self.assertIsNotNone(long['next_offset'])
        self.assertEqual(long['total_chars'], 12000)
        self.assertLessEqual(sum(len(turn['text']) for turn in turns), 5200)

    def test_bootstrap_is_logged_as_harness_and_consumes_total_tool_budget(self):
        self.tools.bootstrap('Redwood', 48)
        events = [e for e in self.trace.events if e['kind'] == 'tool']
        self.assertEqual(self.tools.calls, 3)
        self.assertEqual(self.tools.history_calls, 3)
        self.assertTrue(all(e['origin'] == 'harness' for e in events))
        self.assertTrue((self.trace.root / 'evidence-cache.json').is_file())

    def test_bootstrap_reserves_tools_when_caller_budget_is_small(self):
        self.tools.bootstrap('Redwood', 3)
        self.assertEqual(self.tools.calls, 1)

    def test_median_is_general_and_only_enabled_for_optimized_tools(self):
        self.assertEqual(arithmetic('median([9, 2, 5])', allow_median=True), 5)
        self.assertEqual(arithmetic('median([9, 2, 6, 4])', allow_median=True), 5)
        with self.assertRaises(ValueError): arithmetic('median([9, 2, 5])')
        self.assertEqual(self.tools.call('calculate', {'expression': 'median([8, 0, 3])'})['result'], 3)
        self.assertIn('error', self.tools.call('calculate', {'expression': 'median([])'}))

    def test_optimized_retrieval_still_validates_schema(self):
        result = self.tools.call('history_search', {'query': 'Redwood', 'secret': 'no'})
        self.assertIn('error', result)
        self.assertEqual(self.tools.history_cache, {})

    def test_document_and_dialogue_evidence_survive_old_round_removal(self):
        self.tools.call('read_document', {'path': 'data/source.txt', 'offset': 0})
        self.tools.call('history_search', {'query': 'Redwood'})
        state = self.tools.state(20, 45)
        prompt = messages({'id': 'fixture'}, 'plan', self.history, self.tools,
                          [[{'role': 'user', 'content': 'OLD-ROUND'}]], 0, execution_state=state)
        encoded = json.dumps(prompt)
        self.assertIn(self.marker, encoded)
        self.assertIn('Changed my mind', encoded)
        self.assertNotIn('OLD-ROUND', encoded)
        self.assertEqual(len(prompt), 2)

    def test_evidence_copy_cannot_be_mutated_by_tool_result_consumer(self):
        result = self.tools.call('read_document', {'path': 'data/source.txt', 'offset': 0})
        result['text'] = 'incorrect replacement'
        document = self.tools.state(20, 45)['evidence_cache']['documents'][0]
        self.assertEqual(document['text'], self.marker)

    def test_stale_document_version_is_visible_and_actual_readback_is_required(self):
        self.tools.call('read_document', {'path': 'data/source.txt', 'offset': 0})
        self.tools.call('write_text', {'path': 'data/source.txt', 'content': 'new real content'})
        state = self.tools.state(20, 45)
        self.assertFalse(state['evidence_cache']['documents'][0]['current_version'])
        self.assertEqual(state['execution']['verified_current_paths'], [])
        self.tools.call('read_document', {'path': 'data/source.txt', 'offset': 0})
        state = self.tools.state(19, 44)
        self.assertTrue(state['evidence_cache']['documents'][0]['current_version'])
        self.assertEqual(state['execution']['verified_current_paths'], ['data/source.txt'])

    def test_large_memory_view_compacts_but_keeps_raw_ledger(self):
        body = 'x' * 14000
        (self.task / 'testbed/data/source.txt').write_text(body)
        self.tools.call('read_document', {'path': 'data/source.txt', 'offset': 0})
        self.tools.call('read_document', {'path': 'data/source.txt', 'offset': 6000})
        original = (self.trace.root / 'evidence-cache.json').read_bytes()
        for _ in range(3): self.assertTrue(self.tools.compact())
        self.assertFalse(self.tools.compact())
        documents = self.tools.state(20, 45)['evidence_cache']['documents']
        self.assertLessEqual(sum(len(d['text']) for d in documents), 2500)
        self.assertEqual((self.trace.root / 'evidence-cache.json').read_bytes(), original)
        self.assertIsNotNone(documents[0]['next_offset'])

    def test_history_limit_removes_tools_and_rejects_unavailable_tool_call(self):
        for _ in range(12): self.tools.call('history_search', {'query': 'Redwood'})
        names = {t['function']['name'] for t in self.tools.declarations(20)}
        self.assertNotIn('history_search', names)
        self.assertNotIn('history_read', names)
        self.assertIn('write_docx', names)
        self.assertIn('read_document', names)
        self.assertIn('history_retrieval_budget_reached', self.tools.call('history_read', {'index': 0, 'offset': 0})['error'])

    def test_last_eight_model_requests_are_reserved_for_execution(self):
        self.assertIn('history_search', {t['function']['name'] for t in self.tools.declarations(9)})
        self.assertNotIn('history_search', {t['function']['name'] for t in self.tools.declarations(8)})
        self.assertTrue(self.tools.state(8, 40)['execution']['history_closed'])

    def test_baseline_tools_keep_original_history_shape_and_median_rejection(self):
        baseline = OfficeTools(self.task, Trace(self.root / 'baseline-trace'), self.history)
        self.assertIn('hits', baseline.call('history_search', {'query': 'Redwood'}))
        self.assertIn('error', baseline.call('calculate', {'expression': 'median([1, 2, 3])'}))

    def test_full_optimized_loop_gets_evidence_before_plan_and_counts_real_tools(self):
        calls = []
        marker = self.marker
        class Client:
            def __init__(client, *args, **kwargs):
                client.calls = client.tokenize_calls = 0
                client.timings = []
            def snapshot_metrics(client, phase): pass
            def total_tokens(client): return client.calls * 7
            def chat(client, prompt, **kwargs):
                calls.append((prompt, kwargs))
                client.calls += 1
                if client.calls == 1:
                    self.assertIn('Changed my mind', json.dumps(prompt))
                    self.assertIn('available_tools', prompt[1]['content'])
                    return final('Use the user-requested format and source, then write and verify.')
                if client.calls == 2: return tool('read_document', {'path': 'data/source.txt', 'offset': 0})
                if client.calls == 3:
                    self.assertIn(marker, json.dumps(prompt))
                    return tool('write_text', {'path': 'data/result.txt', 'content': marker})
                if client.calls == 4: return tool('read_document', {'path': 'data/result.txt', 'offset': 0})
                return final('Created result and read back the actual content.')
        args = SimpleNamespace(base_url='http://fixture/v1', model='fixture', profile='optimized', max_calls=24,
            max_tools=48, max_seconds=30, request_timeout=10, max_output_tokens=2048)
        with patch.object(office_agent, 'StreamModelClient', Client), patch.object(office_agent, 'MetricsSampler') as sampler, redirect_stdout(io.StringIO()):
            sampler.return_value.stop.return_value = {'stopped': True}
            result = run_task(self.task, self.trace, args, 'fixture-version')
        self.assertEqual(result['status'], 'model_completed')
        self.assertEqual(result['profile'], 'optimized')
        self.assertEqual(result['llm_calls'], 5)
        self.assertEqual(result['tool_calls'], 6)
        self.assertEqual(result['harness_tool_calls'], 3)
        self.assertEqual(result['model_tool_calls'], 3)
        self.assertIsNone(result['score'])
        self.assertEqual((self.task / 'testbed/data/result.txt').read_text(), marker)
        manifest = json.loads((self.trace.root / 'manifest.json').read_text())
        self.assertEqual(manifest['profile'], 'optimized')
        self.assertEqual(manifest['limits']['max_calls'], 24)

    def test_actual_context_overflow_compacts_evidence_view_and_retries_without_extra_generation(self):
        holder = {}
        class Client:
            def __init__(client, *args, **kwargs):
                client.calls = client.tokenize_calls = 0
                client.timings = []
                client.attempts = 0
                holder['client'] = client
            def snapshot_metrics(client, phase): pass
            def total_tokens(client): return 10
            def chat(client, prompt, **kwargs):
                client.attempts += 1
                if client.attempts == 1:
                    client.calls += 1
                    return final('Use evidence and write')
                if client.attempts == 2:
                    raise ModelError('context_token_limit: synthetic capacity preflight')
                client.calls += 1
                return final('Insufficient evidence; no output claimed.')
        args = SimpleNamespace(base_url='http://fixture/v1', model='fixture', profile='optimized', max_calls=24,
            max_tools=48, max_seconds=30, request_timeout=10, max_output_tokens=2048)
        with patch.object(office_agent, 'StreamModelClient', Client), patch.object(office_agent, 'MetricsSampler') as sampler, redirect_stdout(io.StringIO()):
            sampler.return_value.stop.return_value = {'stopped': True}
            result = run_task(self.task, self.trace, args, 'fixture-version')
        self.assertEqual(result['llm_calls'], 2)
        self.assertEqual(holder['client'].attempts, 3)
        self.assertTrue(any(e['kind'] == 'context_compaction' and e['evidence_view_level'] == 1 for e in self.trace.events))
        self.assertEqual(result['changed_files'], {})

    def check_planner_recovery(self, finish_reason):
        # Replay the two observed response shapes, keeping ordinary tool
        # execution and artifact creation real. No extra model-call allowance.
        marker = self.marker
        prompts = []
        class Client:
            def __init__(client, *args, **kwargs):
                client.calls = client.tokenize_calls = 0
                client.timings = []
            def snapshot_metrics(client, phase): pass
            def total_tokens(client): return client.calls * 10
            def chat(client, prompt, **kwargs):
                client.calls += 1
                prompts.append(prompt)
                if client.calls == 1:
                    return {'choices': [{'finish_reason': finish_reason,
                                         'message': {'role': 'assistant', 'content': None}}]}
                if client.calls == 2:
                    return tool('read_document', {'path': 'data/source.txt', 'offset': 0})
                if client.calls == 3:
                    self.assertIn(marker, json.dumps(prompt))
                    return tool('write_text', {'path': 'data/result.txt', 'content': marker})
                if client.calls == 4:
                    return tool('read_document', {'path': 'data/result.txt', 'offset': 0})
                return final('Created and checked the file.')
        args = SimpleNamespace(base_url='http://fixture/v1', model='fixture', profile='optimized', max_calls=24,
            max_tools=48, max_seconds=30, request_timeout=10, max_output_tokens=2048)
        with patch.object(office_agent, 'StreamModelClient', Client), patch.object(office_agent, 'MetricsSampler') as sampler, redirect_stdout(io.StringIO()):
            sampler.return_value.stop.return_value = {'stopped': True}
            result = run_task(self.task, self.trace, args, 'fixture-version')
        self.assertEqual(result['status'], 'model_completed')
        self.assertEqual(result['llm_calls'], 5)
        self.assertEqual(result['planner_fallbacks'], 1)
        self.assertEqual(result['truncated_requests'], int(finish_reason == 'length'))
        self.assertEqual(result['harness_tool_calls'], 3)
        self.assertEqual((self.task / 'testbed/data/result.txt').read_text(), marker)
        plan = json.loads(prompts[1][1]['content'])['plan']
        self.assertIn('original task and retrieved evidence', plan)
        self.assertEqual([e['origin'] for e in self.trace.events if e['kind'] == 'plan'], ['harness_fallback'])
        self.assertIsNone(result['score'])

    def test_empty_successful_planning_response_recovers(self):
        self.check_planner_recovery('stop')

    def test_truncated_planning_response_recovers_and_is_counted(self):
        self.check_planner_recovery('length')


if __name__ == '__main__':
    unittest.main()
