"""Deterministic reductions for bounded CSV files in a task workspace."""
import csv
from collections import defaultdict
from datetime import datetime
from decimal import Decimal, InvalidOperation
from itertools import islice
from operator import eq, ge, gt, le, lt, ne
from statistics import median


OPERATORS = {"eq": eq, "ne": ne, "lt": lt, "le": le, "gt": gt, "ge": ge}


def number(value):
    try:
        n = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("Use plain finite numbers for numeric comparisons") from exc
    if not n.is_finite():
        raise ValueError("Use a finite number")
    return n


def minute_of_day(value):
    parsed = datetime.strptime(value, "%H:%M")
    return parsed.hour * 60 + parsed.minute


def aggregate_csv(path, operation, column=None, group_by=None, where=(), *, end_column=None):
    if operation not in {"count", "sum", "median", "min", "max", "duration_sum_minutes"}:
        raise ValueError("Unsupported aggregation")
    if path.suffix.lower() != ".csv" or path.stat().st_size > 4_000_000:
        raise ValueError("Provide a CSV with at most 4 MB")
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields):
            raise ValueError("Column names must be unique")
        if not isinstance(where, (list, tuple)) or len(where) > 8:
            raise ValueError("Provide an array of at most eight filter clauses")
        comparisons = []
        for condition in where:
            key, op, value = condition["column"], condition["op"], condition["value"]
            if key not in fields or op not in OPERATORS or not isinstance(value, str):
                raise ValueError("Invalid filter column, operator, or value")
            comparisons.append((key, op, value if op in {"eq", "ne"} else number(value)))
        if group_by is not None and group_by not in fields:
            raise ValueError("Grouping column is absent")
        if operation != "count" and column not in fields:
            raise ValueError("Value column is absent")
        duration = operation == "duration_sum_minutes"
        if duration and (end_column not in fields or end_column == column):
            raise ValueError("Duration requires different start and end time columns")
        grouped = defaultdict(list)
        if group_by is None:
            grouped[""]
        for index, row in enumerate(islice(reader, 50001), 1):
            if index > 50000:
                raise ValueError("CSV exceeds 50,000 rows; filter a smaller input")
            if any(row.get(f) is None for f in fields) or None in row:
                raise ValueError(f"Malformed CSV row {index}")
            if not all(OPERATORS[op](row[key] if op in {"eq", "ne"} else number(row[key]), value)
                       for key, op, value in comparisons):
                continue
            group = row[group_by] if group_by is not None else ""
            value = row[column].strip() if operation != "count" else "1"
            if duration:
                end = row[end_column].strip()
                if value and end:
                    elapsed = minute_of_day(end) - minute_of_day(value)
                    if elapsed < 0:
                        raise ValueError(f"End precedes start on data row {index}; use same-day times")
                    grouped[group].append(elapsed)
            elif value:
                grouped[group].append(number(value))
    if len(grouped) > 100:
        raise ValueError("Grouping produced more than 100 groups; add a filter")
    output = []
    for group, values in sorted(grouped.items()):
        if operation == "count":
            result = str(len(values))
        elif operation in {"sum", "duration_sum_minutes"}:
            result = str(sum(values, Decimal(0)))
        else:
            reducers = {"min": min, "max": max, "median": median}
            result = str(reducers[operation](values)) if values else None
        output.append({"group": group if group_by is not None else None,
                       "count": len(values), "value": result})
    return {"operation": operation, "groups": output}
