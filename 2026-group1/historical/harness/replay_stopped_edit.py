"""Replay one complete model edit on its original byte-matched input."""
import argparse
import hashlib
import json
from pathlib import Path

from revise_with_feedback_v3 import EDITABLE, patch


def digest(data):
    return hashlib.sha256(data).hexdigest()


def run(args):
    for line in args.input_hashes.read_text(encoding="utf-8").splitlines():
        expected,name=line.split(maxsplit=1)
        f=args.product.parent/name
        if digest(f.read_bytes())!=expected:
            raise ValueError(f"Base file changed: {name}")
    for data in args.trace.read_bytes().splitlines():
        event=json.loads(data)
        if event.get("step")==args.step and event["type"]=="assistant":
            break
    else:
        raise ValueError("The requested model response is absent")
    if event["finish_reason"]!="stop":
        raise ValueError("This replay requires a naturally stopped response")
    before={file:(args.product/file).read_text(encoding="utf-8") for file in args.editable}
    changed=patch(event["output"]["content"], before, args.require)
    if args.output.exists():
        raise FileExistsError(args.output)
    report={"type":"replay_stopped_model_edit","source":str(args.trace),"source_step":args.step,
            "assistant_sha256":digest(data),"files_changed":[]}
    for name,text in changed.items():
        f=args.product/name
        f.write_text(text,encoding="utf-8",newline="")
        report["files_changed"].append({"path":name,"sha256":digest(f.read_bytes())})
    with args.output.open("x",encoding="utf-8") as fh:json.dump(report,fh,indent=2)
    print(json.dumps(report,ensure_ascii=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--product",type=Path,required=True)
    p.add_argument("--trace",type=Path,required=True)
    p.add_argument("--input-hashes",type=Path,required=True)
    p.add_argument("--step",type=int,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--editable", nargs="+", choices=EDITABLE, default=["main.js"])
    p.add_argument("--require", nargs="*", default=["main.js:progress","main.js:scroll"])
    run(p.parse_args())
