from pathlib import Path
import json, hashlib
here=Path(__file__).resolve().parent
root=here.parent
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def check(ok,where):
    if not ok:raise ValueError(str(where))
data=json.loads((here/"index.json").read_text(encoding="utf-8"))
check([r["round"] for r in data]==list(range(1,32)),"round sequence")
for row in data:
    for name,expected in row["sha256"].items():
        check(sha(root/name)==expected,name)
    for req in row["requests"]:
        for key in ["agent","serving"]:
            if req[key]:
                path=root/req[key]
                check(any(json.loads(x).get("request_id")==req["id"] for x in path.read_text(encoding="utf-8").splitlines()),path)
    if row["browser"]:
        check(json.loads((root/row["browser"]).read_text(encoding="utf-8")).get("passed")==row["passed"],row["round"])
for f in ("main.js","style.css","index.html"):
    check(sha(root/"product-expanded"/f)==sha(root/data[-1]["folder"]/f),f)
print("Verified",len(data),"rounds,",sum(len(v["sha256"]) for v in data),"files and final product.")
