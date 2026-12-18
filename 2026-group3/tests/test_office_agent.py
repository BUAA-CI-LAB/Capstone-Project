from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from harness import office_agent
from harness.eval_odyssey import evaluate
from harness.office_agent import load_task, messages, run_task
from harness.office_history import History
from harness.office_smoke import exercise
from harness.office_tools import OfficeTools
from harness.trace import Trace


def final(text='done', reason='stop'):
    return {'choices': [{'finish_reason': reason, 'message': {'role': 'assistant', 'content': text}}]}


def tool(name, arguments, reason='tool_calls'):
    return {'choices': [{'finish_reason': reason, 'message': {'role': 'assistant', 'content': None,
        'tool_calls': [{'id': 'call-fixture', 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(arguments)}}]}}]}


class FakeClient:
    def __init__(self, *args, **kwargs):
        self.calls = 0; self.tokenize_calls = 0; self.timings = []; self.base_url = 'http://fixture/v1'; self.api_key = 'EMPTY'
    def snapshot_metrics(self, phase): pass
    def total_tokens(self): return self.calls * 20
    def chat(self, messages, **kwargs):
        self.calls += 1
        if self.calls == 1: return final('retrieve evidence, create output, verify')
        if self.calls == 2: return tool('write_text', {'path': 'data/output.txt', 'content': 'fixture result'})
        return final()


class OfficeAgentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.task = self.root / 'workspaces/fixture'; (self.task / 'testbed/data').mkdir(parents=True)
        (self.task / 'task.json').write_text(json.dumps({'id': 'fixture', 'intent': 'Create a note from user evidence.', 'user': 'User', 'date': '2026-12-18'}))
        (self.task / 'chat_history.json').write_text('[]')
        self.args = SimpleNamespace(base_url='http://fixture/v1', model='fixture', max_calls=4, max_tools=4,
                                    max_seconds=30, request_timeout=10, max_output_tokens=512)

    def running(self, client=FakeClient):
        trace = Trace(self.root / 'traces')
        with patch.object(office_agent, 'StreamModelClient', client), patch.object(office_agent, 'MetricsSampler') as sampler, redirect_stdout(io.StringIO()):
            sampler.return_value.stop.return_value = {'stopped': True}
            result = run_task(self.task, trace, self.args, 'fixture-commit')
        return result, trace

    def test_native_loop_writes_real_artifact_and_keeps_official_score_unknown(self):
        result, trace = self.running()
        self.assertEqual(result['status'], 'model_completed')
        self.assertIsNone(result['score'])
        self.assertEqual((self.task / 'testbed/data/output.txt').read_text(), 'fixture result')
        self.assertEqual(result['llm_calls'], 3)
        self.assertEqual(result['tool_calls'], 1)
        self.assertIn('data/output.txt', result['changed_files'])
        self.assertTrue((trace.root / 'initial-testbed').is_dir())
        self.assertFalse((trace.root / 'initial-testbed/data/output.txt').exists())

    def test_truncated_tool_message_is_never_executed(self):
        class CutClient(FakeClient):
            def chat(self, messages, **kwargs):
                self.calls += 1
                if self.calls == 1: return final('plan')
                if self.calls == 2: return tool('write_text', {'path': 'data/forbidden.txt', 'content': 'cut'}, reason='length')
                return final('Not enough information to finish.')
        result, trace = self.running(CutClient)
        self.assertFalse((self.task / 'testbed/data/forbidden.txt').exists())
        self.assertEqual(result['tool_calls'], 0)
        self.assertTrue(any(event['kind'] == 'truncated_generation' for event in trace.events))
        self.assertIsNone(result['score'])

    def test_used_workspace_is_not_reused_or_overwritten(self):
        self.running()
        before = (self.task / 'testbed/data/output.txt').read_bytes()
        again, _ = self.running()
        self.assertEqual(again['status'], 'error')
        self.assertEqual(again['llm_calls'], 0)
        self.assertEqual((self.task / 'testbed/data/output.txt').read_bytes(), before)

    def test_raw_evaluation_fields_are_rejected(self):
        (self.task / 'task.json').write_text('{"id":"fixture","intent":"x","user":"User","date":"2026-12-18","evaluation":{"secret":"not allowed"}}')
        with self.assertRaises(ValueError): load_task(self.task)

    def test_zero_history_rounds_does_not_accidentally_keep_all_rounds(self):
        trace = Trace(self.root / 'memory')
        history = History(self.task / 'chat_history.json')
        tools = OfficeTools(self.task, trace, history)
        prompt = messages(load_task(self.task), 'plan', history, tools, [[{'role': 'user', 'content': 'old observation'}]], 0)
        self.assertEqual(len(prompt), 2)
        self.assertNotIn('old observation', json.dumps(prompt))

    def test_batch_reports_ungraded_completion_and_keeps_trace_references(self):
        args = SimpleNamespace(**vars(self.args), workspace=self.task.parent, output=self.root / 'agent', limit=1, task_id=None)
        def fixture_runner(task_dir, trace, arguments, source_commit):
            return {'task_id': 'fixture', 'status': 'model_completed', 'llm_calls': 1, 'tool_calls': 1, 'total_tokens': 20,
                    'model_request_metrics': [{'output_tokens': 5, 'ttft_s': .1, 'tpot_s': .02, 'latency_s': .3}]}
        with redirect_stdout(io.StringIO()): summary = evaluate(args, runner=fixture_runner, code_version=lambda: 'fixture')
        self.assertIsNone(summary['official_score'])
        self.assertEqual(summary['status_counts'], {'model_completed': 1})
        row = json.loads((args.output / 'tasks.jsonl').read_text())
        self.assertIn('traces', row['trace'])
        with self.assertRaises(FileExistsError), redirect_stdout(io.StringIO()):
            evaluate(args, runner=fixture_runner, code_version=lambda: 'fixture')

    def test_protocol_smoke_reads_unpredictable_actual_fixture_content(self):
        trace = Trace(self.root / 'protocol')
        class ProtocolClient(FakeClient):
            def chat(self, messages, **kwargs):
                self.calls += 1
                if self.calls == 1: return tool('read_document', {'path': 'data/check.txt', 'offset': 0})
                return final(json.loads(messages[-1]['content'])['text'])
        client = ProtocolClient()
        result = exercise(client, trace)
        self.assertEqual(result['status'], 'protocol_pass')
        self.assertEqual(result['llm_calls'], 2)
        self.assertEqual(result['tool_calls'], 1)


if __name__ == '__main__': unittest.main()
