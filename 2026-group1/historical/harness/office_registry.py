"""Structured office tool schemas and execution used by both Cobza entry points."""
import json
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from cobza.tools import tool


def string(description):
    return {"type": "string", "description": description}


def integer(description):
    return {"type": "integer", "description": description}


PATH = string("Relative path inside the task workspace")
STRUCTURED = [
    tool("search_text", "Find a literal phrase across the input documents.",
         {"phrase": string("Literal search phrase")}, ["phrase"]),
    tool("read_table", "Read a CSV or XLSX header and a page of rows.",
         {"path": PATH, "start": integer("Zero-based data-row offset"),
          "limit": integer("Max rows"), "sheet": string("Excel sheet name")}, ["path"]),
]
OFFICE = [
    tool("aggregate_csv", "Aggregate CSV rows after AND filters. Use duration_sum_minutes for total elapsed time between same-day HH:MM columns. Values are exact decimal strings.",
         {"path": PATH, "operation": {"type": "string", "enum": ["count", "sum", "median", "min", "max", "duration_sum_minutes"]},
          "column": string("Numeric or start-time column, omit for count"),
          "end_column": string("End time column for duration_sum_minutes"), "group_by": string("Optional column"),
          "where": {"type": "array", "items": {"type": "object", "properties": {
              "column": string("CSV column"), "op": {"type":"string","enum":["eq","ne","lt","le","gt","ge"]},
              "value": string("Comparison value, numbers still passed as strings")},
              "required": ["column","op","value"], "additionalProperties": False}}},
         ["path", "operation"]),
    tool("read_document", "Read a page of DOCX paragraphs in document order.",
         {"path": PATH, "start": integer("Zero-based paragraph offset"),
          "limit": integer("Max paragraphs")}, ["path"]),
]


TOOLS = STRUCTURED + OFFICE
NAMES = frozenset(spec["function"]["name"] for spec in TOOLS)


def execute_office(workspace, name, args):
    if not isinstance(args, dict):
        raise ValueError("Office tool arguments must be an object")
    try:
        if name == "search_text":
            result = workspace.search(args["phrase"])
        elif name == "aggregate_csv":
            result = workspace.aggregate(args["path"], args["operation"], args.get("column"),
                                         args.get("group_by"), args.get("where", ()),
                                         end_column=args.get("end_column"))
        elif name == "read_document":
            result = workspace.document(args["path"], args.get("start", 0), args.get("limit", 20))
        elif name == "read_table":
            result = workspace.table(args["path"], args.get("sheet"), args.get("start", 0),
                                     args.get("limit", 35))
        else:
            raise ValueError(f"Unknown office tool: {name}")
    except (BadZipFile, ParseError) as error:
        raise ValueError(f"The file cannot be opened as a document or workbook: {error}") from error
    if len(json.dumps(result, ensure_ascii=False)) > 10_000:
        raise ValueError("Tool result exceeds 10,000 characters. Use a smaller page or narrower input.")
    return result
