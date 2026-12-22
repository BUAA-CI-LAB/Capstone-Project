from datetime import datetime, timezone
import json
import time
import httpx
from cobza.api import ModelClient
def now():
    return datetime.now(timezone.utc).isoformat()


class Trace:
    def __init__(self, directory, module):
        directory.mkdir(parents=True, exist_ok=False)
        self.directory = directory
        self.module = module
        self.step = 0
        self.request_number = 0

    def record(self, layer, **fields):
        row = dict(run_id=self.directory.parent.parent.name+"-"+self.directory.name, module=self.module, step=self.step, **fields)
        with (self.directory / f"{layer}.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


class RecordedStream(httpx.AsyncByteStream):
    def __init__(self, inner, finalize):
        self.inner = inner
        self.finalize = finalize
        self.done = False

    async def __aiter__(self):
        async for data in self.inner:
            self.finalize.data(data)
            yield data
        self.done = True

    async def aclose(self):
        try:
            await self.inner.aclose()
        finally:
            self.finalize.finish(self.done)


class RequestRecord:
    def __init__(self, trace, request):
        trace.request_number += 1
        self.trace = trace
        self.number = trace.request_number
        self.input = json.loads(request.content)
        self.start = now()
        self.t0 = time.perf_counter()
        self.request_id = None
        self.first = self.last = self.usage = None
        self.pending = b""
        self.http_status = None
        self.path = trace.directory / f"request-{self.number:03d}.sse"
        self.raw = self.path.open("xb")
        self.finished = False
        self.saw_done = False

    def data(self, chunk):
        t = time.perf_counter()
        self.raw.write(chunk)
        self.pending += chunk
        *lines, self.pending = self.pending.split(b"\n")
        for line in lines:
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                self.saw_done = True
                continue
            try:
                item = json.loads(line[5:])
            except ValueError:
                continue
            self.request_id = item.get("id") or self.request_id
            self.usage = item.get("usage") or self.usage
            for choice in item.get("choices") or []:
                delta = choice.get("delta", {})
                if any(delta.get(key) for key in ("content", "reasoning_content", "reasoning", "tool_calls")):
                    if self.first is None:
                        self.first = t
                    self.last = t

    def finish(self, done, error=None):
        if self.finished:
            return
        self.finished = True
        self.raw.close()
        elapsed = time.perf_counter() - self.t0
        self.trace.record("agent", type="llm", request_id=self.request_id, attempt=self.number,
                          start=self.start, end=now(), input=self.input, output_sse=self.path.name,
                          usage=self.usage, complete=self.saw_done, transport_exhausted=done, http_status=self.http_status, error=error)
        tokens = (self.usage or {}).get("completion_tokens", 0)
        cached = ((self.usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
        prompt = (self.usage or {}).get("prompt_tokens", 0)
        self.trace.record("serving", type="client_stream", request_id=self.request_id, attempt=self.number,
                          ttft_ms=(self.first-self.t0)*1000 if self.first else None,
                          tpot_ms=(self.last-self.first)*1000/(tokens-1) if self.first and tokens > 1 else None,
                          output_tokens_per_s=tokens/elapsed if tokens else None, elapsed_s=elapsed,
                          cached_prompt_tokens=cached,
                          cached_prompt_ratio=cached/prompt if cached is not None and prompt else None)


class RecordedTransport(httpx.AsyncBaseTransport):
    def __init__(self, trace):
        self.trace = trace
        self.transport = httpx.AsyncHTTPTransport()

    async def handle_async_request(self, request):
        if not request.url.path.endswith("/chat/completions"):
            return await self.transport.handle_async_request(request)
        record = RequestRecord(self.trace, request)
        try:
            response = await self.transport.handle_async_request(request)
        except BaseException as exc:
            record.finish(False, str(exc))
            raise
        record.http_status = response.status_code
        response.stream = RecordedStream(response.stream, record)
        return response

    async def aclose(self):
        await self.transport.aclose()


