import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from harness.client import ModelError
from harness.stream_client import StreamModelClient
from harness.trace import Trace


def sse(events, done=True):
    wire = b''.join(b'data: ' + json.dumps(event).encode() + b'\n\n' for event in events)
    return wire + (b'data: [DONE]\n\n' if done else b'')


def delta(value, finish=None):
    return {'id': 'test-request', 'choices': [{'delta': value, 'finish_reason': finish}]}


class Clock:
    def __init__(self): self.value = 100
    def __call__(self): return self.value


class TimedStream(io.BytesIO):
    def __init__(self, body, clock):
        super().__init__(body); self.clock = clock
    def readline(self, *args):
        self.clock.value += .05
        return super().readline(*args)


class StreamingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.trace = Trace(Path(self.temp.name) / 'traces')
        self.clock = Clock()
        self.client = StreamModelClient('http://localhost:8103/v1', 'fixture', self.trace, 'SECRET-NOT-LOGGED', clock=self.clock)

    def opening(self, events, done=True):
        return patch('harness.stream_client.urlopen', return_value=TimedStream(sse(events, done), self.clock))

    def test_native_tool_fragments_are_assembled_and_timed(self):
        events = [delta({'role': 'assistant'}),
                  delta({'tool_calls': [{'index': 0, 'id': 'call-', 'function': {'name': 'read_', 'arguments': '{"path":'}}]}),
                  delta({'tool_calls': [{'index': 0, 'id': '1', 'function': {'name': 'document', 'arguments': '"data/a.txt","offset":0}'}}]}, 'tool_calls'),
                  {'choices': [], 'usage': {'prompt_tokens': 40, 'completion_tokens': 9, 'total_tokens': 49}}]
        with self.opening(events) as opening:
            response = self.client.chat([], tools=[], max_tokens=100)
        function = response['choices'][0]['message']['tool_calls'][0]
        self.assertEqual(function['id'], 'call-1')
        self.assertEqual(function['function']['name'], 'read_document')
        self.assertEqual(json.loads(function['function']['arguments']), {'path': 'data/a.txt', 'offset': 0})
        metrics = self.client.timings[0]
        self.assertAlmostEqual(metrics['ttft_s'], .2)
        self.assertAlmostEqual(metrics['tpot_s'], .1 / 8)
        self.assertEqual(metrics['itl_chunk_s']['n'], 1)
        self.assertIsNone(metrics['ttft_content_s'])
        self.assertEqual(self.client.total_tokens(), 49)
        payload = json.loads(opening.call_args.args[0].data)
        self.assertTrue(payload['stream_options']['include_usage'])
        self.assertFalse(payload['chat_template_kwargs']['enable_thinking'])
        for path in self.trace.root.iterdir():
            self.assertNotIn(b'SECRET-NOT-LOGGED', path.read_bytes())

    def test_text_without_usage_keeps_token_metrics_missing(self):
        with self.opening([delta({'content': 'hello'}), delta({'content': ' world'}, 'stop')]):
            result = self.client.chat([])
        self.assertEqual(result['choices'][0]['message']['content'], 'hello world')
        self.assertIsNone(self.client.timings[0]['tpot_s'])
        self.assertIsNone(self.client.timings[0]['output_tok_per_s'])
        self.assertIsNone(self.client.total_tokens())

    def test_missing_done_keeps_partial_wire_and_fails(self):
        with self.opening([delta({'content': 'partial'}, 'stop')], done=False):
            with self.assertRaisesRegex(ModelError, 'incomplete_stream'):
                self.client.chat([])
        self.assertIn(b'partial', (self.trace.root / 'llm-001.response.sse').read_bytes())
        self.assertEqual(self.client.timings, [])
        self.assertIsNone(self.client.total_tokens())

    def test_malformed_event_is_not_accepted_as_a_final_answer(self):
        with patch('harness.stream_client.urlopen', return_value=TimedStream(b'data: not-json\n\n', self.clock)):
            with self.assertRaises(ModelError):
                self.client.chat([])
        self.assertEqual((self.trace.root / 'llm-001.response.sse').read_bytes(), b'data: not-json\n\n')

    def test_http_error_body_is_retained(self):
        error = HTTPError('http://fixture', 400, 'bad', {}, io.BytesIO(b'{"error":"fixture"}'))
        with patch('harness.stream_client.urlopen', side_effect=error):
            with self.assertRaisesRegex(ModelError, 'HTTP 400'):
                self.client.chat([])
        self.assertEqual((self.trace.root / 'llm-001.error.body').read_bytes(), b'{"error":"fixture"}')

    def test_token_rechecks_have_distinct_artifacts_and_block_generation(self):
        self.client.context_preflight = True
        with patch('harness.client.urlopen', return_value=io.BytesIO(b'{"count":16000,"max_model_len":16384}')), \
             patch('harness.stream_client.urlopen') as generating:
            with self.assertRaisesRegex(ModelError, 'context_token_limit'):
                self.client.chat([], max_tokens=2048)
        generating.assert_not_called()
        original = (self.trace.root / 'tokenize-001.response.body').read_bytes()
        with patch('harness.client.urlopen', return_value=io.BytesIO(b'{"count":100,"max_model_len":16384}')), \
             self.opening([delta({'content': 'ok'}, 'stop')]):
            self.client.chat([], max_tokens=2048)
        self.assertEqual(self.client.calls, 1)
        self.assertEqual(self.client.tokenize_calls, 2)
        self.assertEqual((self.trace.root / 'tokenize-001.response.body').read_bytes(), original)
        self.assertTrue((self.trace.root / 'tokenize-002.response.body').exists())

    def test_length_finish_remains_visible_to_agent(self):
        with self.opening([delta({'content': 'cut off'}, 'length')]):
            response = self.client.chat([])
        self.assertEqual(response['choices'][0]['finish_reason'], 'length')

    def test_partial_tool_header_on_length_is_discarded_only_when_enabled(self):
        cut=[delta({'tool_calls':[{'index':0,'function':{'arguments':'partial'}}]},'length')]
        with self.opening(cut), self.assertRaisesRegex(ModelError,'incomplete_streamed_tool_call'):
            self.client.chat([])
        self.client.discard_cut_tools=True
        with self.opening(cut):
            choice=self.client.chat([])['choices'][0]
        self.assertEqual(choice['finish_reason'],'length')
        self.assertNotIn('tool_calls',choice['message'])
        self.assertIn(b'partial',(self.trace.root/'llm-002.response.sse').read_bytes())
        with self.opening(cut,done=False), self.assertRaisesRegex(ModelError,'incomplete_stream'):
            self.client.chat([])

    def test_single_arrival_cannot_claim_zero_decode_time_per_token(self):
        events = [delta({'content': 'buffered full output'}, 'stop'),
                  {'choices': [], 'usage': {'prompt_tokens': 10, 'completion_tokens': 4, 'total_tokens': 14}}]
        with self.opening(events): self.client.chat([])
        self.assertIsNone(self.client.timings[0]['tpot_s'])
        self.assertEqual(self.client.timings[0]['itl_chunk_s']['n'], 0)

    def test_read_timeout_has_explicit_status_and_partial_artifact(self):
        with patch('harness.stream_client.urlopen', side_effect=TimeoutError('fixture timeout')):
            with self.assertRaisesRegex(ModelError, 'request_timeout'):
                self.client.chat([])
        self.assertEqual(self.trace.events[-1]['status'], 'timeout')
        self.assertTrue((self.trace.root / 'llm-001.response.sse').exists())


if __name__ == '__main__': unittest.main()
