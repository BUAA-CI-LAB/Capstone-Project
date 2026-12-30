"""Append-only events and unmodified request/response artifacts for one run."""
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class Trace:
    def __init__(self, parent):
        self.run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '-' + uuid4().hex[:8]
        self.root = Path(parent) / self.run_id
        self.root.mkdir(parents=True, exist_ok=False)
        self.events = []

    def save_json(self, name, data):
        (self.root / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
        return name

    def save_bytes(self, name, data):
        (self.root / name).write_bytes(data)
        return name

    def event(self, kind, **fields):
        item = dict(kind=kind, run_id=self.run_id, utc=utc_now(), monotonic_s=time.monotonic(), **fields)
        with (self.root / 'events.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(item, ensure_ascii=False) + '\n')
        self.events.append(item)

    def summary(self, data):
        # Called once at the end; never overwrites a previous run.
        target = self.root / 'summary.json'
        with target.open('x', encoding='utf-8') as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
