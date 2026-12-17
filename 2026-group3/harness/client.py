"""OpenAI-compatible HTTP client using only the Python standard library.

This first stage uses non-streaming requests: latency is measured, TTFT/TPOT are
not measured. Streaming instrumentation will be added before performance runs.
"""
import json
import socket
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


class ModelError(RuntimeError):
    pass


class ModelClient:
    def __init__(self, base_url, model, trace, api_key='EMPTY', timeout=180):
        self.base_url = base_url.rstrip('/')
        parsed = urlsplit(self.base_url)
        if parsed.scheme not in ('http', 'https') or not parsed.netloc or parsed.username or parsed.password:
            raise ValueError('base_url must be an HTTP(S) URL without embedded credentials')
        if not self.base_url.endswith('/v1'):
            raise ValueError('base_url must end with /v1')
        self.model, self.trace, self.api_key, self.timeout = model, trace, api_key, timeout
        self.calls = 0
        self.usages = []

    def chat(self, messages, *, tools=None, tool_choice=None, max_tokens=256):
        self.calls += 1
        step = self.calls
        payload = dict(model=self.model, messages=messages, temperature=0,
                       max_tokens=max_tokens, stream=False,
                       chat_template_kwargs={'enable_thinking': False})
        if tools is not None:
            payload['tools'] = tools
        if tool_choice is not None:
            payload['tool_choice'] = tool_choice
        request_file = self.trace.save_json(f'llm-{step:03d}.request.json', payload)
        self.trace.event('llm_request', step=step, endpoint=self.base_url + '/chat/completions',
                         request_file=request_file, timeout_s=self.timeout, max_output_tokens=max_tokens)
        request = Request(self.base_url + '/chat/completions',
                          data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
                          headers={'Content-Type': 'application/json',
                                   'Authorization': 'Bearer ' + self.api_key})
        started = time.monotonic()
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = response.read()
            response_file = self.trace.save_bytes(f'llm-{step:03d}.response.body', body)
            try:
                data = json.loads(body)
                choice = data['choices'][0]
                if not isinstance(choice['message'], dict):
                    raise ValueError('message is not an object')
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                raise ModelError(f'invalid_response: {exc}; see {response_file}') from exc
            self.usages.append(data.get('usage'))
            self.trace.event('llm_result', step=step, status='ok', request_id=data.get('id'),
                             response_file=response_file, usage=data.get('usage'),
                             finish_reason=choice.get('finish_reason'),
                             latency_s=time.monotonic() - started,
                             ttft_s=None, tpot_s=None,
                             timing_note='non-streaming; TTFT/TPOT not measured')
            return data
        except HTTPError as exc:
            body = exc.read()
            error_file = self.trace.save_bytes(f'llm-{step:03d}.error.body', body)
            self.trace.event('llm_error', step=step, status='http_error', http_status=exc.code,
                             error_file=error_file, latency_s=time.monotonic() - started)
            detail = body.decode('utf-8', errors='replace')[:1200]
            raise ModelError(f'HTTP {exc.code}: {detail}; full response: {error_file}') from exc
        except (TimeoutError, socket.timeout, URLError, OSError, ModelError) as exc:
            is_timeout = isinstance(exc, (TimeoutError, socket.timeout)) or isinstance(getattr(exc, 'reason', None), (TimeoutError, socket.timeout))
            self.trace.event('llm_error', step=step, status='timeout' if is_timeout else 'error',
                             error=f'{type(exc).__name__}: {exc}', latency_s=time.monotonic() - started)
            raise ModelError(str(exc)) from exc

    def snapshot_metrics(self, phase):
        endpoint = self.base_url[:-3] + '/metrics'
        try:
            with urlopen(Request(endpoint, headers={'Authorization': 'Bearer ' + self.api_key}),
                         timeout=min(self.timeout, 10)) as response:
                body = response.read()
            artifact = self.trace.save_bytes(f'metrics-{phase}.txt', body)
            self.trace.event('metrics_snapshot', phase=phase, status='ok', endpoint=endpoint, artifact=artifact)
        except (HTTPError, URLError, OSError) as exc:
            self.trace.event('metrics_snapshot', phase=phase, status='error', error=str(exc))

    def total_tokens(self):
        if len(self.usages) != self.calls or not all(isinstance(u, dict) and isinstance(u.get('total_tokens'), int) for u in self.usages):
            return None
        return sum(u['total_tokens'] for u in self.usages)
