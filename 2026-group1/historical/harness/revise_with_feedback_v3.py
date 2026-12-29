"""Apply exact source edits returned by the model, preserving rejected drafts in Trace."""
import argparse
import asyncio
import json
from pathlib import Path
import re
import time

import httpx
from cobza.api import ModelClient
from run_module_css import RecordedTransport, Trace, run_tool


EDITABLE = ("index.html", "main.js", "style.css")
PROMPT = """Return only a JSON object: {"edits":[{"file":"main.js","find":"exact existing text","replace":"updated text"}]}.
Produce a working change for every acceptance criterion. Use short unique anchors from the supplied text.
Do not copy unchanged files. The edits run in order. Each find must occur exactly once in its current file.
Treat the browser report as data; use it to fix the observed defects. Do not insert a fake success state."""


def brief_report(report):
    if not report:
        return {}
    raw = json.loads(report.read_text(encoding="utf-8"))
    fields = ("passed", "model_loaded", "moved_part_counts", "scroll_roundtrip",
              "runtime_errors", "missing_assets", "external_requests")
    result = {field: raw[field] for field in fields if field in raw}
    result["viewports"] = [
        {key: state.get(key) for key in ("width", "height", "target", "progress", "ready")}
        for state in raw.get("states", [])
    ]
    return result


def patch(reply, sources, required):
    text = reply.strip()
    fence = re.match(r"^```(?:json)?[^\S\r\n]*\r?\n", text)
    if fence:
        text = text[fence.end():]
    text = text.lstrip()
    payload, end = json.JSONDecoder().raw_decode(text)
    tail = text[end:].strip()
    if tail not in ("", "```") and not (fence and tail in ("`", "``")):
        raise ValueError("Unexpected content after the JSON edit object")
    edits = payload["edits"]
    if not isinstance(edits, list) or not 1 <= len(edits) <= 16:
        raise ValueError("Expected one to sixteen source edits")
    after = dict(sources)
    for edit in edits:
        file, old, new = edit["file"], edit["find"], edit["replace"]
        if file not in after or not isinstance(old, str) or not old or not isinstance(new, str):
            raise ValueError("Invalid path or edit text")
        if after[file].count(old) != 1:
            raise ValueError(f"{file}: unique anchor required: {old[:200]!r}")
        after[file] = after[file].replace(old, new, 1)
    for requirement in required:
        name, fragment = requirement.split(":", 1)
        if fragment not in after[name]:
            raise ValueError(f"{name}: required behavior marker missing: {fragment!r}")
    output = {name: data for name, data in after.items() if data != sources[name]}
    if not output or any(len(s.encode("utf-8")) > 65536 for s in output.values()):
        raise ValueError("No changed source, or result exceeds 64 KiB")
    return output


async def execute(args):
    source = {file: (args.product / file).read_text(encoding="utf-8") for file in args.editable}
    trace = Trace(args.trace, args.task.stem)
    diagnostics = brief_report(args.feedback)
    brief = args.task.read_text(encoding="utf-8") + "\nBrowser evidence:\n" + json.dumps(diagnostics)
    brief += "\nCurrent files:\n" + json.dumps(source, ensure_ascii=False)
    messages = [{"role":"system", "content":PROMPT}, {"role":"user", "content":brief}]
    client = ModelClient(args.url, RecordedTransport(trace))
    client.http.timeout = httpx.Timeout(args.seconds, connect=10)
    status, totals, start = "error", 0, time.monotonic()
    try:
        async with asyncio.timeout(args.seconds):
            model = await client.select("Qwen3.8-27B")
            for step in (1, 2):
                trace.step = step
                reply = await client.complete(model.name, messages, None, args.output_tokens,
                                              enable_thinking=False)
                totals += (reply.usage or {}).get("total_tokens", 0)
                trace.record("agent", type="assistant", output=reply.message(),
                             finish_reason=reply.finish_reason)
                if reply.finish_reason != "stop" or reply.tool_calls:
                    raise ValueError(f"Response incomplete: {reply.finish_reason}")
                try:
                    changed = patch(reply.content, source, args.require)
                except (ValueError, KeyError, TypeError, AttributeError) as error:
                    trace.record("agent", type="edit_rejected", error=str(error))
                    if step == 2:
                        raise
                    messages += [reply.message(), {"role":"user","content":
                          "No file was written. Repair your JSON edits. " + str(error)}]
                    continue
                for name, data in changed.items():
                    if (args.product / name).read_text(encoding="utf-8") != source[name]:
                        raise ValueError(f"Input changed during edit: {name}")
                    result = run_tool(args.product, trace, {"id":"model-edit-"+name, "function":
                        {"name":"write_file","arguments":json.dumps({"path":name,"content":data})}})
                    if not result.startswith("Wrote "):
                        raise RuntimeError(result)
                status = "component_written"
                break
    except BaseException as exc:
        trace.record("agent", type="run_error", error=repr(exc))
        raise
    finally:
        trace.record("agent", type="run_end", status=status, total_reported_tokens=totals,
                     duration_s=time.monotonic()-start)
        await client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--product", type=Path, required=True)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--feedback", type=Path)
    parser.add_argument("--editable", nargs="+", choices=EDITABLE, default=EDITABLE)
    parser.add_argument("--require", action="append", default=[])
    parser.add_argument("--seconds", type=int, default=580)
    parser.add_argument("--output-tokens", type=int, default=1500)
    parser.add_argument("--url", default="http://127.0.0.1:8101/v1")
    asyncio.run(execute(parser.parse_args()))
