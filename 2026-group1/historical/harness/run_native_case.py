"""Run one frozen office case through the actual Cobza Agent class."""
import argparse
import asyncio
import json
from pathlib import Path

from cobza.agent import Agent
from cobza.api import ModelClient
from cobza.config import Settings

from run_module_css import RecordedTransport, Trace


async def run(args):
    workspace = args.workspace.resolve()
    settings = Settings(root=workspace, cwd=workspace, base_url=args.url,
                        output_tokens=900, max_steps=args.steps, max_calls=args.steps,
                        max_tools=args.steps * 3, timeout=args.seconds, seed=1234,
                        office_tools=args.tools == "office")
    trace = Trace(args.trace, args.workspace.name)
    client = ModelClient(settings.base_url, RecordedTransport(trace))

    async def observe(kind, data):
        if kind == "tool_start":
            trace.step += 1
            trace.record("agent", type="native_tool_started", **data)
        elif kind == "tool_end":
            trace.record("agent", type="native_tool_completed", **data)

    agent = Agent(settings, model=args.model, client=client, sink=observe,
                  efforts={args.model: "off"})
    try:
        answer = await agent.run(args.task.read_text(encoding="utf-8"))
        print(answer, flush=True)
    finally:
        metadata = agent.last_run | {"tool_set":args.tools,"session_path":str(agent.session.path)}
        (args.trace / "native-run.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2),
                                                   encoding="utf-8")
        await agent.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--task", type=Path, required=True)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--tools", choices=["basic", "office"], required=True)
    p.add_argument("--model", default="Qwen3.8-27B")
    p.add_argument("--url", default="http://127.0.0.1:8101/v1")
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--seconds", type=int, default=300)
    asyncio.run(run(p.parse_args()))
