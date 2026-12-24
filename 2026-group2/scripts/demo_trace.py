"""Display only request metadata for an offline two-layer demo."""
import argparse
import json
import re
from pathlib import Path


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    service = args.run / "service.jsonl"
    if not service.is_file():
        parser.error("Missing service.jsonl. This run cannot demonstrate two-layer linkage.")
    agent = list(rows(args.run / "trace.jsonl"))
    calls = [x for x in agent if "request_id" in x]
    metrics = [x for x in rows(service) if "request_id" in x]
    if not calls or len(calls) != len(metrics):
        parser.error("Request counts differ or no requests found.")
    seen = set()
    for x, y in zip(calls, metrics):
        key = x["request_id"]
        if not re.fullmatch(r"chatcmpl-[A-Za-z0-9_-]+", key or "") or key in seen or key == "chatcmpl-unknown":
            parser.error("Missing, invalid or repeated request ID.")
        seen.add(key)
        if any(x.get(k) != y.get(k) for k in ("run_id", "step", "type", "request_id")):
            parser.error("Mismatched agent and service records.")
        if x["run_id"] != args.run.name:
            parser.error("Unexpected run directory name.")
    print("step  type         request ID                     TTFT(ms)  TPOT(ms/token)  tools(exit)")
    for x, y in zip(calls, metrics):
        tools = []
        if x["type"] == "llm":
            for t in agent:
                if t["type"] == "tool" and t["step"] == x["step"]:
                    name = t.get("tool", "")
                    if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]{0,47}", name):
                        name = "tool"
                    tools.append(f"{name}({int(t['exit_code'])})")
        print(f"{int(x['step']):>4}  {x['type']:<11}  {x['request_id']:<29} "
              f"{str(y.get('ttft_ms')):>8}  {str(y.get('tpot_ms')):>14}  {', '.join(tools)}")
    print(f"Matched {len(calls)} unique requests. Tool exit codes do not determine the official result.")


if __name__ == "__main__":
    main()
