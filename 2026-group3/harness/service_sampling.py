"""Independent periodic service metrics; never inserted into task prompts."""
import json
from pathlib import Path
import threading
import time
from urllib.request import Request, urlopen

from .trace import utc_now


class MetricsSampler:
    def __init__(self, client, output, interval=2):
        self.endpoint = client.base_url[:-3] + '/metrics'
        self.api_key = client.api_key
        self.output = Path(output)
        self.interval = interval
        self.stop_event = threading.Event()
        self.thread = None

    def start(self):
        self.output.mkdir(parents=True, exist_ok=False)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        index = 0
        while not self.stop_event.is_set():
            started = time.monotonic()
            record = {'index': index, 'utc': utc_now(), 'monotonic_s': started, 'endpoint': self.endpoint}
            try:
                with urlopen(Request(self.endpoint, headers={'Authorization': 'Bearer ' + self.api_key}), timeout=2) as response:
                    body = response.read()
                name = f'sample-{index:05d}.txt'
                (self.output / name).write_bytes(body)
                record.update(status='ok', file=name)
            except Exception as exc:
                record.update(status='error', error=f'{type(exc).__name__}: {exc}')
            record['latency_s'] = time.monotonic() - started
            with (self.output / 'index.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
            index += 1
            self.stop_event.wait(max(0.01, self.interval - (time.monotonic() - started)))

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=5)
        return {'stopped': not self.thread or not self.thread.is_alive(), 'interval_s': self.interval}
