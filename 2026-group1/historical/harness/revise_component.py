"""Request a bounded full-file revision using the existing Cobza client and raw Trace."""
import argparse
import asyncio
from pathlib import Path
import re
import time

import httpx
from cobza.api import ModelClient
from run_module_css import RecordedTransport, Trace, run_tool


async def run(args):
    trace = Trace(args.trace, args.task.stem)
    client = ModelClient(args.url, RecordedTransport(trace))
    client.http.timeout = httpx.Timeout(args.seconds, connect=10)
    trace.step = 1
    original = (args.product / args.filename).read_text(encoding="utf-8")
    html = (args.product / "index.html").read_text(encoding="utf-8")
    css = (args.product / "style.css").read_text(encoding="utf-8")
    messages = [
        {"role": "system", "content": "Return a single complete source file for the provided task. "
         "The workspace has local assets only. Write source directly. No tool calls, plans or prose."},
        {"role": "user", "content": args.task.read_text(encoding="utf-8") + "\n\n"
         + f"Output only {args.filename}. The original file follows:\n{original}\n"
         + f"Existing entry document:\n{html}\nExisting stylesheet:\n{css}"},
    ]
    status = "error"
    tokens = 0
    start = time.monotonic()
    try:
        async with asyncio.timeout(args.seconds):
            model = await client.select("Qwen3.8-27B")
            answer = await client.complete(model.name, messages, None, args.output_tokens,
                                           enable_thinking=False)
            tokens = (answer.usage or {}).get("total_tokens", 0)
            trace.record("agent", type="assistant", output=answer.message(),
                         finish_reason=answer.finish_reason)
            code = answer.content.strip()
            fenced = re.fullmatch(r"```(?:javascript|js)?\s*\n(.*)\n```", code, re.DOTALL)
            if fenced:
                code = fenced[1].strip()
            if (answer.finish_reason != "stop" or answer.tool_calls or
                    not code.startswith("import ") or "<tool_call" in code or "WebGLRenderer" not in code):
                raise ValueError("The model did not return a complete JavaScript file")
            trace.record("agent", type="component_dispatch", source="assistant_content",
                         path=args.filename, transform="strip enclosing fence and whitespace")
            import json
            result = run_tool(args.product, trace, {
                "id": "component-dispatch", "function": {"name": "write_file", "arguments":
                    json.dumps({"path": args.filename, "content": code + "\n"})},
            })
            if not result.startswith("Wrote "):
                raise RuntimeError(result)
            status = "component_written"
    except BaseException as exc:
        status = "timeout" if isinstance(exc, TimeoutError) else "error"
        trace.record("agent", type="run_error", error=repr(exc))
        raise
    finally:
        trace.record("agent", type="run_end", status=status, total_reported_tokens=tokens,
                     duration_s=time.monotonic()-start)
        await client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--product", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--filename", choices=("main.js",), default="main.js")
    parser.add_argument("--seconds", type=int, default=510)
    parser.add_argument("--output-tokens", type=int, default=1950)
    parser.add_argument("--url", default="http://127.0.0.1:8101/v1")
    asyncio.run(run(parser.parse_args()))
