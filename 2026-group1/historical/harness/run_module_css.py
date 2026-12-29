"""Cobza course adapter: existing model client with bounded product tools and JSONL."""
import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import httpx
from cobza.api import ModelClient
from cobza.tools import tool

FIELDS = {"path": {"type": "string", "enum": ["index.html", "style.css", "main.js"]}}
READ_ONLY_FILES = {"assets/ploopy-reva.glb.parts.json", "assets/PLOOPY-LICENSE.txt"}
READ_FIELDS = {"path": {"type": "string", "enum": FIELDS["path"]["enum"] + sorted(READ_ONLY_FILES)}}
TOOLS = [
    tool("list_files", "List files in the course product workspace.", {}, []),
    tool("read_file", "Read a product text file or the licensed asset's node list.", READ_FIELDS, ["path"]),
    tool("write_file", "Write a complete UTF-8 product text file.",
         {**FIELDS, "content": {"type": "string"}}, ["path", "content"]),
]
TEXT_FILES = set(FIELDS["path"]["enum"])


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
        row = dict(run_id=self.directory.name, module=self.module, step=self.step, **fields)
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


def run_tool(product, trace, call):
    function = call["function"]
    name = function["name"]
    args = function["arguments"]
    changed = []
    started = time.perf_counter()
    code = 0
    try:
        args = json.loads(args)
        if name == "list_files":
            result = "\n".join(str(p.relative_to(product)) for p in sorted(product.rglob("*")) if p.is_file())
        else:
            filename = args["path"]
            allowed = TEXT_FILES | READ_ONLY_FILES if name == "read_file" else TEXT_FILES
            if filename not in allowed:
                raise ValueError("The path is outside the allowed file list")
            target = product / filename
            if target.is_symlink():
                raise ValueError("Symbolic links are not permitted")
            if name == "read_file":
                result = target.read_text(encoding="utf-8")
            elif name == "write_file":
                content = args["content"].encode("utf-8")
                if len(content) > 64000:
                    raise ValueError("Maximum text file size is 64 KB")
                target.write_bytes(content)
                changed.append({"path": filename, "sha256": hashlib.sha256(content).hexdigest()})
                result = f"Wrote {filename} ({len(content)} bytes)"
            else:
                raise ValueError("Unknown tool")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        code = 1
        result = str(exc)
    trace.record("agent", type="tool", call_id=call["id"], name=name, args=args, result=result,
                 exit_code=code, duration_ms=(time.perf_counter()-started)*1000, files_changed=changed)
    return result


async def run(args):
    trace = Trace(args.trace, args.task.stem)
    transport = RecordedTransport(trace)
    client = ModelClient(args.url, transport)
    messages = [{"role": "system", "content": (
        "You are Cobza, a local coding agent. Implement the task in the product workspace using tool calls. "
        "The assembled Ploopy GLB uses millimeters and has separate named meshes. Use the local import map: "
        "three -> ./vendor/three.module.js and three/addons/ -> ./vendor/addons/. "
        "Keep each product file readable, inspect errors, and finish once code is written. "
        "No outside network or external website assets."
    )}, {"role": "user", "content": args.task.read_text(encoding="utf-8")}]

    if args.component:
        html_file = args.product / "index.html"
        html = html_file.read_text(encoding="utf-8") if html_file.is_file() else ""
        messages = [{"role": "system", "content":
            "Return only complete source code, no markdown, tools, prose, or XML tags. "
            "Keep the output below 700 tokens."},
            {"role": "user", "content": f"Generate {args.component} for this HTML:\n" + html + "\n"
            + ("Use compact JavaScript. Import three and GLTFLoader. Load assets/ploopy-reva.glb, "
               "add it to a Three.js scene with lights, fit camera on Y-up Box3, mount a canvas in #stage. "
               "Set window.__site with ready, errors, and parts (array of mesh names and positions). "
               "Set ready after actual render. Resize and use requestAnimationFrame. Limit DPR. "
               "Give the canvas a definite viewport size."
               if args.component == "main.js" else
                "Return CSS only. Budget: 18 short CSS rules, about 450 tokens. "
               "Essential rules: body margin 0 with navy background and white text; "
               "#stage position fixed inset 0 width and height 100%; canvas display block; "
               "header, hero and footer visible as readable layers above the canvas; "
               "mobile title and footer remain readable. No comments, no gradients, "
               "no extra effects or explanations. Close every brace.")}]
    status = "step_budget"
    total_tokens = 0
    t0 = time.monotonic()
    try:
        async with asyncio.timeout(args.seconds):
            model = await client.select("Qwen3.8-27B")

            if args.component:
                trace.step = 1
                response = await client.complete(model.name, messages, None, 1100, enable_thinking=False)
                total_tokens = (response.usage or {}).get("total_tokens", 0)
                trace.record("agent", type="assistant", output=response.message(), finish_reason=response.finish_reason)
                text = response.content.strip()
                if text.startswith("```") and text.endswith("```"):
                    text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
                hints = ("import ", "WebGLRenderer") if args.component == "main.js" else ("{", "}")
                if (response.finish_reason != "stop" or not text or response.tool_calls
                        or "<tool_call" in text or "<function=" in text
                        or not all(hint in text for hint in hints)):
                    raise ValueError("Source file generation did not finish")
                trace.record("agent", type="component_dispatch", source="assistant_content",
                             path=args.component, transform="strip surrounding whitespace or fence")
                tool_result = run_tool(args.product, trace, {"id": "component-dispatch", "function": {
                    "name": "write_file", "arguments": json.dumps({"path": args.component, "content": text+"\n"})}})
                if not tool_result.startswith("Wrote "):
                    raise RuntimeError(tool_result)
                status = "component_written"
                return
            for n in range(1, 13):
                trace.step = n
                response = await client.complete(model.name, messages, TOOLS, 4300,
                    enable_thinking=False)
                total_tokens += (response.usage or {}).get("total_tokens", 0)
                trace.record("agent", type="assistant", output=response.message(), finish_reason=response.finish_reason)
                messages.append(response.message())
                if not response.tool_calls:
                    status = "model_stopped"
                    break
                for call in response.tool_calls:
                    result = run_tool(args.product, trace, call)
                    messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
                if total_tokens >= 110000:
                    status = "token_budget"
                    break
    except BaseException as exc:
        status = "timeout" if isinstance(exc, TimeoutError) else "error"
        trace.record("agent", type="run_error", error=repr(exc))
        raise
    finally:
        trace.record("agent", type="run_end", status=status, total_reported_tokens=total_tokens,
                     duration_s=time.monotonic()-t0)
        await client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--product", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--component", choices=("style.css", "main.js"))
    parser.add_argument("--seconds", type=int, default=600)
    parser.add_argument("--url", default="http://127.0.0.1:8101/v1")
    asyncio.run(run(parser.parse_args()))
