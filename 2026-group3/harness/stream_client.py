"""Native-tool SSE client; desktop's original non-streaming client stays unchanged."""
import json
import math
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .client import ModelClient, ModelError


def distribution(values):
    values = sorted(values)
    def percentile(p):
        return values[max(0, math.ceil(p * len(values)) - 1)] if values else None
    return {'n': len(values), 'mean': sum(values) / len(values) if values else None,
            'p50': percentile(.5), 'p95': percentile(.95), 'p99': percentile(.99)}


class StreamModelClient(ModelClient):
    def __init__(self, *args, clock=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.clock = clock or time.monotonic
        self.timings = []

    def chat(self, messages, *, tools=None, tool_choice=None, max_tokens=2048):
        step = self.calls + 1
        payload = {'model': self.model, 'messages': messages, 'temperature': 0, 'max_tokens': max_tokens,
                   'stream': True, 'stream_options': {'include_usage': True},
                   'chat_template_kwargs': {'enable_thinking': False}}
        if tools is not None:
            payload['tools'] = tools
        if tool_choice is not None:
            payload['tool_choice'] = tool_choice
        if self.context_preflight:
            self.check_context(payload, self.tokenize_calls + 1)
        self.calls += 1
        stem = f'llm-{step:03d}'
        request_file = self.trace.save_json(stem + '.request.json', payload)
        self.trace.event('llm_request', step=step, endpoint=self.base_url + '/chat/completions',
                         request_file=request_file, timeout_s=self.timeout, max_output_tokens=max_tokens, streaming=True,
                         tokenize_step=self.tokenize_calls if self.context_preflight else None)
        request = Request(self.base_url + '/chat/completions', data=json.dumps(payload, ensure_ascii=False).encode(),
                          headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + self.api_key})
        raw, chunks, arrivals, calls = [], [], [], {}
        text, reasoning, usage, finish, response_id = '', '', None, None, None
        first_content = first_tool = None
        done = False
        started = self.clock()
        try:
            with urlopen(request, timeout=self.timeout) as response:
                pending = []
                while True:
                    line = response.readline()
                    if self.clock() - started > self.timeout:
                        raise TimeoutError('stream_request_time_budget_exhausted')
                    if not line:
                        break
                    raw.append(line)
                    if line.strip():
                        if line.startswith(b'data:'):
                            pending.append(line[5:].strip())
                        continue
                    if not pending:
                        continue
                    body = b'\n'.join(pending)
                    pending = []
                    if body == b'[DONE]':
                        done = True
                        break
                    event = json.loads(body)
                    arrived = self.clock() - started
                    chunks.append({'arrival_s': arrived, 'event': event})
                    if event.get('error'):
                        raise ModelError('stream_server_error: ' + str(event['error']))
                    response_id = event.get('id') or response_id
                    if isinstance(event.get('usage'), dict):
                        usage = event['usage']
                    choices = event.get('choices') or []
                    if not choices:
                        continue
                    choice = choices[0]
                    finish = choice.get('finish_reason') or finish
                    delta = choice.get('delta') or {}
                    meaningful = False
                    content = delta.get('content')
                    if content:
                        if not isinstance(content, str):
                            raise ModelError('unsupported non-text content delta')
                        text += content
                        first_content = arrived if first_content is None else first_content
                        meaningful = True
                    thought = delta.get('reasoning_content') or delta.get('reasoning')
                    if thought:
                        reasoning += thought
                        meaningful = True
                    for part in delta.get('tool_calls') or []:
                        index = part.get('index', 0)
                        if type(index) is not int or index < 0:
                            raise ModelError('invalid streamed tool index')
                        call = calls.setdefault(index, {'id': '', 'type': 'function', 'function': {'name': '', 'arguments': ''}})
                        if part.get('id'):
                            call['id'] += part['id']
                        function = part.get('function') or {}
                        for field in ('name', 'arguments'):
                            if function.get(field):
                                call['function'][field] += function[field]
                                meaningful = True
                                first_tool = arrived if first_tool is None else first_tool
                    if meaningful:
                        arrivals.append(arrived)
            elapsed = self.clock() - started
            if not done or not finish:
                raise ModelError('incomplete_stream: missing DONE or finish_reason')
            # Opt-in: a properly terminated length response may cut a tool
            # header in half. Preserve raw SSE, but never dispatch its fragments.
            if finish == 'length' and getattr(self, 'discard_cut_tools', False):
                calls.clear()
            if calls and any(not call['id'] or not call['function']['name'] for call in calls.values()):
                raise ModelError('incomplete_streamed_tool_call')
            message = {'role': 'assistant', 'content': text or None}
            if calls:
                message['tool_calls'] = [calls[i] for i in sorted(calls)]
            if reasoning:
                message['reasoning'] = reasoning
            result = {'id': response_id, 'choices': [{'index': 0, 'message': message, 'finish_reason': finish}], 'usage': usage}
            output_tokens = usage.get('completion_tokens') if usage else None
            valid_count = type(output_tokens) is int and output_tokens >= 0
            tpot = ((arrivals[-1] - arrivals[0]) / (output_tokens - 1)
                    if len(arrivals) >= 2 and valid_count and output_tokens > 1 else None)
            intervals = [b - a for a, b in zip(arrivals, arrivals[1:])]
            timing = {'step': step, 'request_id': response_id, 'status': 'ok', 'latency_s': elapsed,
                      'ttft_s': arrivals[0] if arrivals else None, 'ttft_content_s': first_content,
                      'ttft_tool_s': first_tool, 'tpot_s': tpot, 'itl_chunk_s': distribution(intervals),
                      'output_tokens': output_tokens, 'meaningful_chunks': len(arrivals),
                      'output_tok_per_s': output_tokens / elapsed if valid_count and elapsed > 0 else None,
                      'finish_reason': finish,
                      'note': 'Client arrival timing; TTFT includes text/tool/reasoning; TPOT uses usage and first/last meaningful chunk. ITL is chunk, not token, spacing.'}
            self.timings.append(timing)
            self.usages.append(usage)
            self.trace.save_json(stem + '.response.json', result)
            self.trace.save_json(stem + '.metrics.json', {**timing, 'itl_chunk_samples_s': intervals})
            self.trace.event('llm_result', **timing, usage=usage, response_file=stem + '.response.sse')
            return result
        except HTTPError as exc:
            error_file = self.trace.save_bytes(stem + '.error.body', exc.read())
            self.trace.event('llm_error', step=step, status='http_error', http_status=exc.code,
                             error_file=error_file, latency_s=self.clock() - started)
            raise ModelError(f'HTTP {exc.code}; see {error_file}') from exc
        except (ValueError, KeyError, IndexError, TypeError, OSError, URLError, ModelError) as exc:
            timed_out = isinstance(exc, TimeoutError) or isinstance(getattr(exc, 'reason', None), TimeoutError)
            self.trace.event('llm_error', step=step, status='timeout' if timed_out else 'error', error=f'{type(exc).__name__}: {exc}',
                             latency_s=self.clock() - started)
            raise ModelError(('request_timeout: ' if timed_out else '') + str(exc)) from exc
        finally:
            self.trace.save_bytes(stem + '.response.sse', b''.join(raw))
            self.trace.save_json(stem + '.chunks.json', chunks)
