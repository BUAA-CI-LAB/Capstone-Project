"""Judge OdysseyBench workspaces with the official check functions, without Docker.

    python judge.py --workspace runs/baseline --output runs/baseline/results.json

The checks follow utils/evaluate.py in OdysseyBench (MIT) and OfficeBench (Apache-2.0):
Word files are read paragraph by paragraph (tables are not read), Excel files are read
from the active sheet as "(row, col): value" text, and emails are the .eml files under
testbed/emails/<user>/. Requires openpyxl and python-docx.
"""
import argparse
import glob
import json
import os
import pathlib
from email import policy
from email.parser import BytesParser

import openpyxl
from docx import Document

KIT = pathlib.Path(__file__).resolve().parent


def excel_text(path):
    sheet = openpyxl.load_workbook(path).active
    text = ""
    for row in sheet.iter_rows():
        for cell in row:
            value = "[Empty Cell]" if cell.value is None else cell.value
            text += f"({cell.row}, {cell.column}): {value}\t"
        text += "\n"
    return text


def word_text(path):
    return "\n".join(p.text for p in Document(path).paragraphs)


def email_body(msg):
    parts = msg.iter_parts() if msg.is_multipart() else [msg]
    out = []
    for part in parts:
        if part.get_content_type() in ("text/plain", "text/html"):
            payload = part.get_payload(decode=True) or b""
            out.append(payload.decode(part.get_content_charset() or "utf-8", errors="replace"))
    return "\n".join(out)


def emails_text(testbed, username):
    folder = os.path.join(testbed, "emails", username)
    if not os.path.isdir(folder):
        folder = os.path.join(testbed, "emails", username.lower())
    if not os.path.isdir(folder):
        folder = next((d for d in glob.glob(os.path.join(testbed, "emails", "*")) if username.lower() in d.lower()), "")
    text = ""
    for f in glob.glob(os.path.join(folder, "*.eml")):
        with open(f, "rb") as fh:
            msg = BytesParser(policy=policy.default).parsebytes(fh.read())
        text += (f"Email ID: {os.path.basename(f)}\nFrom: {msg['From']}\nTo: {msg['To']}\n"
                 f"Subject: {msg['Subject']}\nContent: {email_body(msg)}\n" + "-" * 50 + "\n")
    return text


def contains(content, keywords):
    content = content.lower()
    for kw in keywords:
        kw = kw.lower()
        try:
            float(kw)
            content = content.replace(",", "")
        except ValueError:
            pass
        if kw not in content:
            return False
    return True


def evaluate_file_exist(testbed, args):
    return os.path.exists(os.path.join(testbed, args["file"]))


def evaluate_contain(testbed, args):
    kind = args["doc_type"]
    if kind == "email":
        return contains(emails_text(testbed, args["username"]), args["keywords"])
    path = os.path.join(testbed, args["file"])
    if not os.path.isfile(path):
        return False
    readers = {"docx": word_text, "doc": word_text, "xlsx": excel_text,
               "txt": lambda p: open(p, encoding="utf-8").read(), "ics": lambda p: open(p, encoding="utf-8").read()}
    return contains(readers[kind](path), args["keywords"])


def evaluate_excel_cell_value(testbed, args):
    path = os.path.join(testbed, args["file"])
    if not os.path.exists(path):
        return False
    text = excel_text(path)
    return all(f"({m['row']}, {m['col']}): {m['value']}" in text for m in args["matches"])


CHECKS = {f.__name__: f for f in (evaluate_file_exist, evaluate_contain, evaluate_excel_cell_value)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default="workspace")
    parser.add_argument("--output", help="write per-task results to this JSON file")
    args = parser.parse_args()

    tasks = json.loads((KIT / "data" / "tasks.json").read_text(encoding="utf-8"))
    specs = json.loads((KIT / "data" / "judge.json").read_text(encoding="utf-8"))
    results = []
    for t in tasks:
        testbed = pathlib.Path(args.workspace) / t["dir"] / "testbed"
        if not testbed.is_dir():
            results.append({"id": t["id"], "passed": False, "missing": True, "checks": []})
            continue
        checks = []
        for item in specs[t["id"]]:
            try:
                ok = bool(CHECKS[item["function"]](str(testbed), item["args"]))
            except Exception as exc:  # unreadable output counts as a failed check
                ok, item = False, {**item, "error": repr(exc)}
            checks.append({"function": item["function"], "passed": ok, **({"error": item["error"]} if "error" in item else {})})
        results.append({"id": t["id"], "passed": all(c["passed"] for c in checks), "checks": checks})

    for r in results:
        detail = "workspace not found" if r.get("missing") else "  ".join(
            f"{c['function'].replace('evaluate_', '')}:{'ok' if c['passed'] else 'fail'}" for c in r["checks"])
        print(f"{r['id']:12s} {'PASS' if r['passed'] else 'FAIL'}  {detail}")
    passed = sum(r["passed"] for r in results)
    print(f"passed {passed}/{len(results)}")
    if args.output:
        pathlib.Path(args.output).write_text(json.dumps({"passed": passed, "total": len(results), "results": results},
                                                        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
