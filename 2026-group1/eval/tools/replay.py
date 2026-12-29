"""Offline replay with recorded results only. Never invokes a live tool."""

from pathlib import Path
import sys, json, re, hashlib, collections
from actions import Actions
from loop import decode, signature


def read(p):
    return json.loads(p.read_text())


def lines(p):
    return [json.loads(x) for x in p.read_text().splitlines()]


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def content(p):
    parts = []
    for line in p.read_text().splitlines():
        if not line.startswith("data:") or line.endswith("[DONE]"):
            continue
        for c in json.loads(line[5:]).get("choices", []):
            parts.append(c["delta"].get("content") or "")
    return "".join(parts)


def replay(d):
    rows = lines(d / "agent.jsonl")
    llm = [x for x in rows if x["type"] == "llm"]
    serving = lines(d / "serving.jsonl")
    assert [r["request_id"] for r in llm] == [r["request_id"] for r in serving]
    assert llm and rows[-1]["type"] == "run_end"
    assert all(x["complete"] and x["request_id"] and x["usage"] for x in llm)
    tid = llm[0]["module"]
    office = "/" in tid
    goal = (
        read(d.parents[1] / "workspace" / d.name / "task.json")["intent"]
        if office
        else llm[0]["input"]["messages"][1]["content"]
    )
    tools = [r for r in rows if r["type"] == "tool"]
    assert all(
        {"args", "result", "exit_code", "duration_ms", "files_changed"} <= set(r)
        for r in tools
    )
    automatic = {"world.execute", "list_files", "retrieve", "preview"}
    decisions = [r for r in tools if r["tool"] not in automatic]
    assert all(r["step"] > 0 for r in decisions)
    assert all(
        r["step"] == 0 and not r["files_changed"]
        for r in tools
        if r["tool"] in ("preview", "retrieve", "list_files")
    )
    assert all(
        r["tool"] in ("write_word", "write_sheet", "set_cell", "append_row", "email")
        for r in tools
        if r["files_changed"]
    )
    assert len(llm) == len([r for r in rows if r["type"] == "assistant"])
    for r in tools:
        if r["tool"] == "world.execute":
            for endpoint in re.findall(
                r"apis[.]([a-z_]+[.][a-z_]+)", r["args"]["code"]
            ):
                if endpoint.startswith("api_docs."):
                    continue
                possible = [x for x in decisions if x["step"] == r["step"]]
                if endpoint == "supervisor.complete_task":
                    assert any(x["tool"] == "finish" for x in possible)
                elif endpoint.endswith(".login") or endpoint in (
                    "supervisor.show_profile",
                    "supervisor.show_account_passwords",
                ):
                    assert any(x["tool"] in ("api", "pages") for x in possible)
                else:
                    assert any(
                        x["tool"] in ("api", "pages")
                        and (
                            x["args"]["positional"] or [x["args"]["keyword"].get("key")]
                        )[0]
                        == endpoint
                        for x in possible
                    )
    queue = collections.deque(decisions)
    errors = []

    def stub(name):
        def call(*args, **kw):
            if not queue:
                errors.append("extra call")
                raise ValueError()
            x = queue.popleft()
            if (x["tool"], x["step"], x["args"]) != (
                name,
                step,
                dict(positional=list(args), keyword=kw),
            ):
                errors.append("mismatch")
            if x["exit_code"]:
                raise ValueError(x["result"])
            return x["result"]

        return call

    names = (
        [
            "search_history",
            "read",
            "write_word",
            "write_sheet",
            "append_row",
            "set_cell",
            "email",
            "finish",
        ]
        if office
        else ["catalog", "docs", "api", "pages", "finish"]
    )
    vm = Actions(None, {n: stub(n) for n in names}, {"goal": goal})
    seen = set()
    for r in llm:
        step = r["step"]
        raw = content(d / r["output_sse"])
        assert all(
            json.loads(line[5:]).get("id") == r["request_id"]
            for line in (d / r["output_sse"]).read_text().splitlines()
            if line.startswith("data:") and not line.endswith("[DONE]")
        )
        assert raw == next(
            x["output"]["content"] or ""
            for x in rows
            if x["type"] == "assistant" and x["step"] == step
        )
        try:
            if (
                next(x for x in rows if x["type"] == "assistant" and x["step"] == step)[
                    "finish_reason"
                ]
                == "length"
            ):
                raise ValueError("truncated")
            code = decode(raw, names)
            key = signature(code)
        except Exception:
            vm.review = False
            assert any(
                x["type"] == "execution_error" and x["step"] == step for x in rows
            )
            continue
        vm.last = None
        skipped = any(
            x["type"] == "duplicate_skipped" and x["step"] == step for x in rows
        )
        assert skipped == (key in seen)
        if skipped:
            vm.review = False
            continue
        try:
            vm.run(code)
            if not vm.review or vm.calls:
                seen.add(key)
            assert vm.review == any(
                x["type"] == "finish_proposed" and x["step"] == step for x in rows
            )
        except AssertionError:
            raise
        except Exception:
            vm.review = False
            if vm.calls:
                seen.add(key)
            assert any(
                x["type"] == "execution_error" and x["step"] == step for x in rows
            )
        if vm.last is not None:
            vm.values["v" + str(step)] = vm.last
    assert not queue and not errors, (tid, len(queue), errors)
    return dict(
        task=tid,
        steps=len(llm),
        tokens=sum(x["usage"]["total_tokens"] for x in llm),
        actions=len(decisions),
        tools=dict(collections.Counter(x["tool"] for x in decisions)),
        errors=sum(x["type"] == "execution_error" for x in rows),
        status=rows[-1]["status"],
        sha256=sha(d / "agent.jsonl"),
    )


if __name__ == "__main__":
    root = Path("private") / sys.argv[1]
    for path, h in read(root / "sources.json").items():
        assert sha(Path(path)) == h
    run = root / (sys.argv[1] + "-" + sys.argv[2])
    results = read(run / "official.json") if (run / "official.json").exists() else {}
    if results:
        assert {d.name for d in (run / "traces").iterdir()} == {
            k.replace("/", "_") for k in results
        }
    for d in sorted((run / "traces").iterdir()):
        if not results and not (d / "agent.jsonl").is_file():
            continue
        if lines(d / "agent.jsonl")[-1]["type"] != "run_end":
            assert not results
            continue
        row = replay(d)
        row["passed"] = results.get(row["task"])
        print(json.dumps(row))
