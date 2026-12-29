"""Offline compatibility test. No real tools, no file outputs, no submissions."""

import ast, json, sys
from collections import Counter
from pathlib import Path
from unittest.mock import Mock
from actions import Actions
from bridge import Bridge


def check(root):
    counts = Counter()
    for f in sorted(root.glob("*/agent.jsonl")):
        rows = list(map(json.loads, f.open()))
        counts["traces"] += 1
        vm = Actions(None, {})
        for r in rows:
            if r["type"] == "assistant":
                counts["responses"] += 1
                try:
                    obj = json.loads(r["output"]["content"])
                except ValueError:
                    continue
                if obj.get("tool") != "compute":
                    continue
                code = obj["args"]["code"]
                try:
                    tree = ast.parse(code)
                except SyntaxError:
                    continue
                if any(
                    isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Name)
                    and n.func.id
                    in {
                        "finish",
                        "api",
                        "pages",
                        "catalog",
                        "docs",
                        "read",
                        "write_word",
                        "write_sheet",
                        "email",
                        "append_row",
                        "set_cell",
                    }
                    for n in ast.walk(tree)
                ):
                    continue
                if any(
                    x["type"] == "duplicate_skipped" and x["step"] == r["step"]
                    for x in rows
                ):
                    continue
                old_error = any(
                    x["type"] == "execution_error" and x["step"] == r["step"]
                    for x in rows
                )
                counts["compute_attempts"] += 1
                if old_error:
                    counts["previous_compute_errors"] += 1
                try:
                    vm.run(code)
                except Exception:
                    counts["compute_errors_now"] += 1
                else:
                    if old_error:
                        counts["compute_recovered"] += 1
            if r["type"] != "tool" or r["tool"] == "world.execute" or r["step"] == 0:
                continue
            if r["tool"] == "pages" and r["exit_code"]:
                b = Bridge.__new__(Bridge)
                b.api = Mock(return_value=[])
                counts["pagination_tests"] += 1
                try:
                    b.pages(*r["args"]["positional"], **r["args"]["keyword"])
                except Exception:
                    counts["pagination_errors"] += 1
                else:
                    if b.api.called:
                        counts["pagination_dispatched_to_mock"] += 1
            if not r["exit_code"]:
                vm.values["v" + str(r["step"])] = r["result"]
    return counts


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
