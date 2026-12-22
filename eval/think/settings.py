import os
from pathlib import Path
from run_module_css import ModelClient, RecordedTransport

MODEL = "Qwen3.8-27B"
HOST = "127.0.0.1"
PORT = 8000
URL = f"http://{HOST}:{PORT}"
SEED = 1234
GEN = dict(temperature=0, seed=SEED, enable_thinking=True, reasoning_effort="xhigh")
class Session:
    def __init__(self, trace):
        self.client = ModelClient(URL + "/v1", RecordedTransport(trace))

    async def count(self, messages):
        return await self.client.count_tokens(
            MODEL, messages, [], chat_template_kwargs={"enable_thinking": True, "reasoning_effort": "xhigh"}
        )

    async def generate(self, messages):
        count=await self.count(messages)
        if count is None or count>24000:raise ValueError(f"Invalid input token count: {count}")
        budget=32768-count
        schema = {
            "type": "object",
            "properties": {
                "tool": {"type": "string", "enum": self.allowed},
                "args": {"type": "object"},
            },
            "required": ["tool", "args"],
            "additionalProperties": False,
        }
        return await self.client.complete(
            MODEL,
            messages,
            None,
            json_output={
                "type": "json_schema",
                "json_schema": {"name": "action", "schema": schema},
            },
            max_tokens=budget, **GEN,
        )

    async def close(self):
        await self.client.close()
