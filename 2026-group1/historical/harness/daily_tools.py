"""Offline office tools available to the Cobza evaluation runner."""
import csv
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

from table_ops import aggregate_csv
from xlsx_reader import worksheet_rows


class Workspace:
    def __init__(self, root):
        self.root = Path(root).resolve()

    def path(self, relative, *, write=False):
        candidate = Path(relative)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise ValueError("Use a relative path within the task workspace")
        target = (self.root / candidate).resolve()
        allowed = self.root / "out" if write else self.root
        if not target.is_relative_to(allowed) or target == allowed:
            raise ValueError("This path is outside the allowed workspace")
        return target

    def files(self):
        return [p.relative_to(self.root).as_posix() for p in
                sorted(self.root.glob("**/*")) if p.is_file()
                and p.resolve().is_relative_to(self.root)][:200]

    def text(self, relative, limit=8000):
        target = self.path(relative)
        if target.suffix.lower() not in {".txt", ".md", ".json", ".csv", ".log"}:
            raise ValueError("Select a supported text file")
        limit = min(max(int(limit), 1), 24000)
        with target.open(encoding="utf-8-sig") as file:
            text = file.read(limit + 1)
        return {"text": text[:limit], "truncated": len(text) > limit}

    def search(self, phrase, limit=12):
        needle = phrase.strip().casefold()
        if not needle:
            raise ValueError("Provide a nonempty search phrase")
        hits = []
        for path in self.files():
            if not path.startswith("input/"):
                continue
            target = self.path(path)
            if target.suffix.lower() not in {".txt", ".md", ".json", ".csv", ".log"}:
                continue
            try:
                if target.stat().st_size > 2_000_000:
                    continue
                with target.open(encoding="utf-8-sig") as lines:
                    for number, line in enumerate(lines, 1):
                        match = line.casefold().find(needle)
                        if match == -1:
                            continue
                        start = max(0, match - 120)
                        hits.append({"path": path, "line": number, "excerpt": line[start:start+400].strip()})
                        if len(hits) >= min(max(int(limit), 1), 30):
                            return hits
            except (ValueError, OSError):
                continue
        return hits

    def table(self, relative, sheet=None, start=0, limit=35):
        file = self.path(relative)
        start = max(int(start), 0)
        limit = min(max(int(limit), 1), 100)
        if file.suffix.lower() == ".csv":
            with file.open(encoding="utf-8-sig", newline="") as source:
                reader = csv.reader(source)
                return self.table_slice(reader, start, limit)
        if file.suffix.lower() == ".xlsx":
            return self.table_slice(worksheet_rows(file, sheet), start, limit)
        raise ValueError("Supported table formats: CSV and XLSX")

    @staticmethod
    def table_slice(rows, start, limit):
        from itertools import islice
        entries = iter(rows)
        columns = list(next(entries, ()))
        data = [list(row) for row in islice(entries, start, start + limit + 1)]
        return {"columns": columns, "rows": data[:limit], "start": start,
                "next_start": start + limit if len(data) > limit else None}

    def document(self, relative, start=0, limit=20):
        path = self.path(relative)
        if path.suffix.lower() != ".docx":
            raise ValueError("Provide a DOCX file")
        with ZipFile(path) as package:
            meta = package.getinfo("word/document.xml")
            if meta.file_size > 2_000_000:
                raise ValueError("Document XML exceeds 2 MB")
            root = ElementTree.fromstring(package.read(meta))
        ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        start, limit = max(int(start), 0), min(max(int(limit), 1), 50)
        paragraphs = ["".join(node.text or "" for node in paragraph.iter(ns + "t"))[:1000]
                      for paragraph in root.iter(ns + "p")]
        return {"paragraphs": paragraphs[start:start+limit], "start": start,
                "next_start": start+limit if start+limit < len(paragraphs) else None}

    def aggregate(self, relative, operation, column=None, group_by=None, where=(), *, end_column=None):
        return aggregate_csv(self.path(relative), operation, column, group_by, where, end_column=end_column)

    def write(self, relative, text):
        file = self.path(relative, write=True)
        data = text.encode("utf-8")
        if len(data) > 65536:
            raise ValueError("Output exceeds 64 KiB")
        if file.suffix.lower() not in {".txt", ".md", ".json", ".csv"}:
            raise ValueError("Supported output formats: TXT, Markdown, JSON and CSV")
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(data)
        return {"path": file.relative_to(self.root).as_posix(), "bytes": len(data)}
