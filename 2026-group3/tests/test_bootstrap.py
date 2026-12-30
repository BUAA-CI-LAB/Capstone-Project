import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from harness.client import ModelClient, ModelError
from harness.trace import Trace
from harness.smoke import exercise, list_files


def completion(message, reason='stop', tokens=30):
    return {'id': 'chatcmpl-test', 'choices': [{'message': message, 'finish_reason': reason}],
            'usage': {'prompt_tokens': 20, 'completion_tokens': tokens - 20, 'total_tokens': tokens}}


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.trace = Trace(self.root / 'traces')
        self.client = ModelClient('http://127.0.0.1:8103/v1', 'test-model', self.trace, 'DO-NOT-LOG')

    @patch('harness.client.urlopen')
    def test_real_request_shape_usage_and_artifacts(self, opening):
        opening.return_value = io.BytesIO(json.dumps(completion({'role': 'assistant', 'content': 'ok'})).encode())
        self.client.chat([{'role': 'user', 'content': 'hello'}])
        payload = json.loads(opening.call_args.args[0].data)
        self.assertFalse(payload['stream'])
        self.assertFalse(payload['chat_template_kwargs']['enable_thinking'])
        self.assertEqual(self.client.total_tokens(), 30)
        self.assertIsNone(self.trace.events[-1]['ttft_s'])
        for file in self.trace.root.iterdir():
            self.assertNotIn('DO-NOT-LOG', file.read_text(encoding='utf-8'))

    @patch('harness.client.urlopen')
    def test_http400_body_preserved_and_no_retry(self, opening):
        body = b'{"error":"tool parser not enabled"}'
        opening.side_effect = HTTPError('http://test', 400, 'bad request', {}, io.BytesIO(body))
        with self.assertRaisesRegex(ModelError, 'tool parser not enabled'):
            self.client.chat([])
        self.assertEqual(opening.call_count, 1)
        self.assertEqual((self.trace.root / 'llm-001.error.body').read_bytes(), body)
        self.assertIsNone(self.client.total_tokens())

    @patch('harness.client.urlopen')
    def test_timeout_is_retained(self, opening):
        self.client.timeout = 600
        opening.side_effect = URLError(TimeoutError('timed out'))
        with self.assertRaises(ModelError):
            self.client.chat([])
        self.assertEqual(self.trace.events[-1]['status'], 'timeout')
        self.assertEqual(opening.call_args.kwargs['timeout'], 600)
        request_event = next(e for e in self.trace.events if e['kind'] == 'llm_request')
        self.assertEqual(request_event['timeout_s'], 600)
        self.assertEqual(opening.call_count, 1)

    @patch('harness.client.urlopen')
    def test_invalid_json_response_is_retained(self, opening):
        opening.return_value = io.BytesIO(b'not-json')
        with self.assertRaisesRegex(ModelError, 'invalid_response'):
            self.client.chat([])
        self.assertEqual((self.trace.root / 'llm-001.response.body').read_bytes(), b'not-json')

    def test_directory_listing_is_real_and_path_restricted(self):
        product = self.root / 'product'
        product.mkdir()
        (product / 'example.txt').write_text('fixture', encoding='utf-8')
        result = list_files(product, {'path': '.'})
        self.assertEqual(result['entries'], [{'name': 'example.txt', 'type': 'file'}])
        for args in ({'path': '..'}, {'path': str(self.root)}, {'path': '.', 'other': 'x'}, []):
            with self.assertRaises(ValueError):
                list_files(product, args)

    def test_two_requests_use_the_actual_tool_observation(self):
        product = self.root / 'product'
        product.mkdir()
        (product / 'a.txt').write_text('fixture', encoding='utf-8')
        calls = []
        first = completion({'role': 'assistant', 'content': None, 'tool_calls': [
            {'id': 'call-1', 'type': 'function', 'function': {'name': 'list_files', 'arguments': '{"path":"."}'}}
        ]}, reason='tool_calls')

        class FakeClient:
            def chat(self, messages, **kwargs):
                calls.append(json.loads(json.dumps(messages)))
                if len(calls) == 1:
                    return first
                return completion({'role': 'assistant', 'content': '目录包含a.txt。'})

        result = exercise(FakeClient(), self.trace, product)
        observed = json.loads(calls[1][-1]['content'])
        self.assertEqual(observed['entries'][0]['name'], 'a.txt')
        self.assertEqual(calls[1][-1]['tool_call_id'], 'call-1')
        self.assertTrue(result['needs_manual_review'])
        self.assertEqual(len([e for e in self.trace.events if e['kind'] == 'tool']), 1)

    def test_truncated_final_response_is_failure(self):
        product = self.root / 'product'
        product.mkdir()

        class FakeClient:
            calls = 0
            def chat(self, messages, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    return completion({'role': 'assistant', 'tool_calls': [{'id': 'call-1', 'type': 'function',
                        'function': {'name': 'list_files', 'arguments': '{"path":"."}'}}]}, 'tool_calls')
                return completion({'role': 'assistant', 'content': 'partial'}, 'length')

        with self.assertRaisesRegex(ValueError, 'normally finished'):
            exercise(FakeClient(), self.trace, product)

    @patch('harness.client.urlopen')
    def test_metrics_endpoint_uses_server_root(self, opening):
        opening.return_value = io.BytesIO(b'# HELP example\n')
        self.client.snapshot_metrics('before')
        self.assertEqual(opening.call_args.args[0].full_url, 'http://127.0.0.1:8103/metrics')
        self.assertEqual((self.trace.root / 'metrics-before.txt').read_bytes(), b'# HELP example\n')

    @patch('harness.client.urlopen')
    def test_token_preflight_uses_root_and_reserves_output_without_counting_generation(self, opening):
        self.client.context_preflight = True
        opening.side_effect = [io.BytesIO(b'{"count":100,"max_model_len":16384,"tokens":[]}'),
                               io.BytesIO(json.dumps(completion({'role': 'assistant', 'content': 'ok'})).encode())]
        self.client.chat([{'role': 'user', 'content': 'hello'}], max_tokens=1536)
        self.assertEqual(opening.call_args_list[0].args[0].full_url, 'http://127.0.0.1:8103/tokenize')
        self.assertEqual(self.client.calls, 1)
        self.assertEqual(self.client.tokenize_calls, 1)
        token_event = next(e for e in self.trace.events if e['kind'] == 'tokenize_result')
        self.assertEqual(token_event['output_reserve'], 1536)
        self.assertEqual(token_event['template_safety_margin'], 512)
        for file in self.trace.root.iterdir():
            self.assertNotIn('DO-NOT-LOG', file.read_text(encoding='utf-8'))

    @patch('harness.client.urlopen')
    def test_token_overflow_prevents_generation_without_dropping_sources(self, opening):
        self.client.context_preflight = True
        opening.return_value = io.BytesIO(b'{"count":16000,"max_model_len":16384,"tokens":[]}')
        with self.assertRaisesRegex(ModelError, 'context_token_limit'):
            self.client.chat([{'role': 'user', 'content': 'source remains intact'}], max_tokens=1536)
        self.assertEqual(opening.call_count, 1)
        self.assertEqual(self.client.calls, 0)
        self.assertEqual(self.client.total_tokens(), 0)
        self.assertEqual(self.trace.events[-1]['status'], 'context_overflow')

    @patch('harness.client.urlopen')
    def test_tokenize_endpoint_error_is_preserved(self, opening):
        self.client.context_preflight = True
        opening.side_effect = HTTPError('http://test/tokenize', 404, 'not found', {}, io.BytesIO(b'fixture error'))
        with self.assertRaisesRegex(ModelError, 'tokenize HTTP 404'):
            self.client.chat([])
        self.assertEqual(opening.call_count, 1)
        self.assertEqual(self.client.calls, 0)
        self.assertEqual((self.trace.root / 'tokenize-001.error.body').read_bytes(), b'fixture error')


if __name__ == '__main__':
    unittest.main()
