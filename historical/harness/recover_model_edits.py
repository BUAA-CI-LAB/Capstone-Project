"""Replay only complete edit entries from a length-limited model response."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from revise_with_feedback import EDITABLE, patch


def replay(product, trace, output):
    data = trace.read_bytes()
    last = next(row for row in reversed([json.loads(line) for line in data.splitlines()])
                if row["type"] == "assistant")
    if last["finish_reason"] != "length":
        raise ValueError("Recovery is only for an explicitly truncated response")
    response = last["output"]["content"]
    start = re.match(r'^\s*(?:```json\s*)?\{\s*"edits"\s*:\s*\[', response)
    if not start:
        raise ValueError("No recognized exact-edit array")
    edits, ends = [], []
    cursor = start.end()
    decoder = json.JSONDecoder()
    while cursor < len(response):
        st = cursor
        while cursor < len(response) and response[cursor] in " ,\r\n\t":
            cursor += 1
        try:
            item, end = decoder.raw_decode(response, cursor)
        except json.JSONDecodeError:
            cursor = st
            break
        if not isinstance(item,dict) or set(item)!={"file","find","replace"}:
            raise ValueError("Unexpected complete entry")
        edits.append(item)
        ends.append(end)
        cursor = end
    if not edits:
        raise ValueError("No complete edits to replay")
    before = {file:(product/file).read_text(encoding="utf-8") for file in EDITABLE}
    after = patch(json.dumps({"edits":edits}),before,[])
    inputs = {}
    files = []
    for file, text in after.items():
        path = product/file
        inputs[file] = hashlib.sha256(path.read_bytes()).hexdigest()
        path.write_text(text,encoding="utf-8",newline="")
        files.append({"path":file,"sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
    report = {"type":"replay_completed_model_edits","source":str(trace),
              "source_sha256":hashlib.sha256(data).hexdigest(),"complete_edits":len(edits),
              "last_complete_offset":ends[-1],"response_chars":len(response),
              "inputs":inputs,"files_changed":files}
    with output.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,ensure_ascii=False)
    print(json.dumps(report,ensure_ascii=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--product",type=Path,required=True)
    p.add_argument("--trace",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    x=p.parse_args()
    replay(x.product,x.trace,x.output)
