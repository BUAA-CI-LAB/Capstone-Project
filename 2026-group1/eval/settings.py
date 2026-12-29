import os
from pathlib import Path
from run_module_css import ModelClient, RecordedTransport

MODEL = "Qwen3.8-27B"
HOST = "127.0.0.1"
PORT = 8000
URL = f"http://{HOST}:{PORT}"
SEED = 1234
GEN = dict(max_tokens=640, temperature=0, seed=SEED, enable_thinking=False)
class Session:
    def __init__(self, trace):
        self.client = ModelClient(URL + "/v1", RecordedTransport(trace))

    async def count(self, messages):
        return await self.client.count_tokens(
            MODEL, messages, [], chat_template_kwargs={"enable_thinking": False}
        )

    async def generate(self, messages):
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
            **GEN,
        )

    async def close(self):
        await self.client.close()
