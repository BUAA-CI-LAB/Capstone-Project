"""Read a bounded XLSX worksheet without a desktop spreadsheet dependency."""
import json
import posixpath
import re
from xml.etree import ElementTree
from zipfile import ZipFile

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


def read_xml(z, name, limit=4_000_000):
    meta = z.getinfo(name)
    if meta.file_size > limit:
        raise ValueError(f"{name} exceeds the XML size limit")
    return ElementTree.fromstring(z.read(meta))


def worksheet_rows(path, sheet_name=None):
    with ZipFile(path) as package:
        workbook = read_xml(package, "xl/workbook.xml", 400_000)
        sheets = workbook.findall(f"{NS}sheets/{NS}sheet")
        matching = [s for s in sheets if sheet_name is None or s.attrib["name"] == sheet_name]
        if not matching:
            raise ValueError("Requested worksheet does not exist")
        key = matching[0].attrib[R+"id"]
        rels = read_xml(package, "xl/_rels/workbook.xml.rels", 400_000)
        relationship = next((e for e in rels if e.attrib.get("Id")==key),None)
        if relationship is None or relationship.attrib.get("TargetMode")=="External":
            raise ValueError("Worksheet relationship must be local")
        target = relationship.attrib["Target"]
        name = posixpath.normpath(target.lstrip("/") if target.startswith("/") else "xl/"+target)
        if not name.startswith("xl/worksheets/") or not name.endswith(".xml"):
            raise ValueError("Unrecognized worksheet part")
        worksheet = read_xml(package,name)
        try:
            strings = ["".join(t.text or "" for t in x.iter(NS+"t"))
                       for x in read_xml(package,"xl/sharedStrings.xml").findall(NS+"si")]
        except KeyError:
            strings = []
        for element in worksheet.findall(f"{NS}sheetData/{NS}row"):
            row = []
            for cell in element.findall(NS+"c"):
                loc = re.fullmatch(r"([A-Z]+)\d+",cell.attrib.get("r",""))
                if not loc:
                    raise ValueError("Worksheet cell has no valid coordinate")
                column = 0
                for letter in loc[1]:
                    column = column*26+ord(letter)-64
                if column > 256:
                    raise ValueError("Worksheet exceeds 256 columns")
                while len(row) < column:
                    row.append(None)
                kind = cell.attrib.get("t")
                value = cell.findtext(NS+"v")
                if kind == "inlineStr":
                    value = "".join(t.text or "" for t in cell.iter(NS+"t"))
                elif kind == "s" and value is not None:
                    value = strings[int(value)]
                elif kind == "b" and value is not None:
                    value = value=="1"
                elif kind in (None,"n") and value:
                    try:
                        value=json.loads(value)
                    except ValueError:
                        pass
                row[column-1]=value
            yield row
