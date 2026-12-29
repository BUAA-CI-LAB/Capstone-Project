"""Generic Office primitives independent of the instruction and evaluation."""

import json, re, io, statistics, os
from email.message import EmailMessage
from pathlib import Path
import openpyxl, docx, icalendar, pypdf
from actions import record
from loop import drive

REFERENCE = """search_history(query) returns conversation excerpts relevant to a query.
read(path) returns a PDF's text, Excel active sheet rows, Word paragraphs, calendar events or text. Files are relative to testbed. A bare filename means data/.
write_word(file, text) creates a new .docx using plain text paragraphs.
write_sheet(file, rows) creates a new .xlsx from a list of row lists.
append_row(file, row) appends a list of values to an existing Excel active sheet.
set_cell(file, cell, value) writes to an empty Excel address.
email(to, subject, body, attachment=None) writes one local .eml in the recipient's folder; to is a person name. Attachment is optional and must exist.
finish() ends the task.
Use file names, formatting and preferences supported by the provided conversation. Include key facts in plain text. Excel cells may contain numbers or strings. Do not write placeholders."""


def excerpts(history, query):
    lines = [
        m["speaker"] + ": " + m["text"]
        for h in history
        for v in h["conversation"].values()
        if isinstance(v, list)
        for m in v
    ]

    def words(s):
        return {x.rstrip("s") for x in re.findall(r"[a-z0-9_]{3,}", s.casefold())}

    keys = words(query)

    def score(i):
        line = lines[i]
        return (
            len(keys & words(line))
            + 3 * bool(re.search(r"\w+\.[a-z]{2,5}\b", line, re.I))
            + 2
            * bool(
                re.search(
                    "must|should|always|prefer|remember|please|include|make sure",
                    line,
                    re.I,
                )
            )
        )

    selected = set()
    for i in sorted(range(len(lines)), key=score, reverse=True):
        if not score(i) or len(selected) >= 60:
            break
        selected.update(range(max(0, i - 1), min(i + 2, len(lines))))
    return "\n".join(lines[i] for i in sorted(selected))[:5400]


class Office:
    def __init__(self, root, user, trace):
        self.root = root.resolve()
        self.user = user
        self.trace = trace
        self.changed = []

    def path(self, file, write=False):
        p = Path(file)
        if not p.name or p.is_absolute() or ".." in p.parts:
            raise ValueError("use a path relative to testbed")
        if len(p.parts) == 1:
            p = Path("data") / p
        if write and p.parts[0] != "data":
            raise ValueError("writes only in data")
        path = self.root / p
        if path.resolve() != path or not path.is_relative_to(self.root):
            raise ValueError("invalid path")
        return path

    def save(self, p, data, replace=False):
        if p.resolve() != p or not p.is_relative_to(self.root):
            raise ValueError("invalid path")
        if len(data) > 8000000:
            raise ValueError("artifact too large")
        p.parent.mkdir(exist_ok=True, parents=True)
        with p.open("wb" if replace else "xb") as fp:
            fp.write(data)
        rel = str(p.relative_to(self.root))
        self.changed.append(rel)
        return rel

    def read(self, path):
        p = self.path(path)
        if p.suffix == ".pdf":
            return "\n".join(
                page.extract_text() or "" for page in pypdf.PdfReader(p).pages
            )
        if p.suffix == ".xlsx":
            return [
                [str(c) if hasattr(c, "isoformat") else c for c in row]
                for row in openpyxl.load_workbook(p, data_only=True).active.values
            ]
        if p.suffix == ".docx":
            return "\n".join(x.text for x in docx.Document(p).paragraphs)
        if p.suffix == ".ics":
            return [
                dict(
                    summary=str(e.get("SUMMARY", "")),
                    start=e.decoded("DTSTART").isoformat(),
                    end=e.decoded("DTEND").isoformat(),
                    hours=(e.decoded("DTEND") - e.decoded("DTSTART")).total_seconds()
                    / 3600,
                )
                for e in icalendar.Calendar.from_ical(p.read_bytes()).walk("VEVENT")
            ]
        return p.read_text()[:12000]

    def write_word(self, file, text):
        p = self.path(file, True)
        if p.suffix != ".docx":
            raise ValueError("expected .docx")
        d = docx.Document()
        for line in text.splitlines():
            d.add_paragraph(line)
        buf = io.BytesIO()
        d.save(buf)
        return self.save(p, buf.getvalue())

    def workbook(self, file, rows=None, append=None, cell=None, value=None):
        p = self.path(file, True)
        if p.suffix != ".xlsx":
            raise ValueError("expected .xlsx")
        b = openpyxl.Workbook() if rows is not None else openpyxl.load_workbook(p)
        for row in (
            rows if rows is not None else [append] if append is not None else [[value]]
        ):
            if (
                not isinstance(row, list)
                or not row
                or any(isinstance(x, str) and x.startswith("=") for x in row)
            ):
                raise ValueError("use a row list of literal values")
            if cell is None:
                b.active.append(row)
            else:
                if b.active[cell].value is not None:
                    raise ValueError("occupied cell")
                b.active[cell] = value
        buf = io.BytesIO()
        b.save(buf)
        return self.save(p, buf.getvalue(), rows is None)

    def write_sheet(self, file, rows):
        return self.workbook(file, rows=rows)

    def append_row(self, file, row):
        return self.workbook(file, append=row)

    def set_cell(self, file, cell, value):
        return self.workbook(file, cell=cell, value=value)

    def email(self, to, subject, body, attachment=None):
        user = to.split("@")[0]
        if not re.fullmatch(r"[\w -]+", user) or not subject.strip() or "/" in subject:
            raise ValueError("recipient or subject")
        m = EmailMessage()
        m["From"] = self.user + "@example.com"
        m["To"] = to if "@" in to else to + "@example.com"
        m["Subject"] = subject
        m.set_content(body)
        if attachment:
            p = self.path(attachment)
            m.add_attachment(
                p.read_bytes(),
                maintype="application",
                subtype="octet-stream",
                filename=p.name,
            )
        return self.save(self.root / "emails" / user / (subject + ".eml"), m.as_bytes())

    def finish(self):
        return "finished"

    def wrapper(self, name):
        def perform(*args, **kw):
            self.changed = []
            return record(
                self.trace,
                name,
                dict(positional=args, keyword=kw),
                lambda: getattr(self, name)(*args, **kw),
                lambda: self.changed,
            )

        return perform


async def run(case, t, client):
    task = json.loads((case / "task.json").read_text())
    history = json.loads((case / "chat_history.json").read_text())
    box = Office(case / "testbed", task["user"], t)
    tools = {
        k: box.wrapper(k)
        for k in (
            "read",
            "write_word",
            "write_sheet",
            "append_row",
            "set_cell",
            "email",
            "finish",
        )
    }

    def lookup(*args, **kw):
        return record(
            t,
            "search_history",
            dict(positional=args, keyword=kw),
            lambda: excerpts(history, *args, **kw),
        )

    tools["search_history"] = lookup
    listing = record(
        t,
        "list_files",
        {},
        lambda: sorted(
            str(f.relative_to(box.root)) for f in box.root.rglob("*") if f.is_file()
        ),
    )

    def previews():
        output = {}
        for f in listing:
            try:
                output[f] = str(box.read(f))[: 3000 // max(len(listing), 1)]
            except Exception:
                output[f] = "preview unavailable"
        return output

    preview = record(t, "preview", {"paths": listing}, previews)
    notes = record(t, "retrieve", {}, lambda: excerpts(history, task["intent"]))
    request = (
        "Conversation excerpts:\n"
        + notes
        + "\nFiles: "
        + str(listing)
        + "\nRead-only file previews (may be truncated): "
        + str(preview)[:3300]
        + "\nUser and date: "
        + task["user"]
        + " "
        + task["date"]
        + "\nTask: "
        + task["intent"]
    )
    return await drive(t, client, tools, {"goal": task["intent"]}, REFERENCE, request)
