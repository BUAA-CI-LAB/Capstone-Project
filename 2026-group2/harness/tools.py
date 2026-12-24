"""Core coding tools with fixed OpenAI schemas for prefix-cache stability."""

from __future__ import annotations

import json
from typing import Any
from pathlib import Path

from harness.browser_tool import inspect_web_page
from harness.context import truncate_text
from harness.sandbox import WorkspaceSandbox
from harness.tracer import real_monotonic


class TodoManager:
    """Lightweight structured task list maintained by the agent."""

    def __init__(self) -> None:
        self.items: list[dict[str, str]] = []

    def update(self, items: list[dict[str, Any]]) -> str:
        if len(items) > 15:
            raise ValueError("At most 15 todo items allowed")
        validated: list[dict[str, str]] = []
        in_progress = 0
        for idx, item in enumerate(items, start=1):
            text = str(item.get("text", "")).strip()
            status = str(item.get("status", "pending")).lower()
            item_id = str(item.get("id", idx))
            if not text:
                raise ValueError(f"Todo #{item_id} requires non-empty text")
            if status not in ("pending", "in_progress", "completed"):
                raise ValueError(f"Invalid status '{status}' for #{item_id}")
            if status == "in_progress":
                in_progress += 1
            validated.append({"id": item_id, "text": text, "status": status})
        if in_progress > 1:
            raise ValueError("Only one todo item may be in_progress at a time")
        self.items = validated
        return self.render()

    def render(self) -> str:
        if not self.items:
            return "No todos."
        marks = {"pending": "[ ]", "in_progress": "[>]", "completed": "[x]"}
        lines = [f"{marks[it['status']]} #{it['id']}: {it['text']}" for it in self.items]
        done = sum(1 for it in self.items if it["status"] == "completed")
        lines.append(f"({done}/{len(self.items)} completed)")
        return "\n".join(lines)


def _schema(name: str, desc: str, props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {"name": name, "description": desc, "parameters": {"type": "object", "properties": props, "required": required}},
    }


TOOL_SCHEMAS: list[dict[str, Any]] = [
    _schema("todo_write", "Update the structured task checklist (one in_progress at a time).", {
        "items": {"type": "array", "items": {"type": "object", "properties": {
            "id": {"type": "string"}, "text": {"type": "string"},
            "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]},
        }, "required": ["text", "status"]}},
    }, ["items"]),
    _schema("list_dir", "List files and sizes inside a workspace directory.", {"path": {"type": "string"}}, []),
    _schema("read_file", "Read a file with line numbers (1-indexed).", {
        "path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"},
    }, ["path"]),
    _schema("write_file", "Create or overwrite a file under product/.", {
        "path": {"type": "string"}, "content": {"type": "string"},
    }, ["path", "content"]),
    _schema("edit_file", "Apply an exact SEARCH/REPLACE edit to a file under product/.", {
        "path": {"type": "string"}, "search": {"type": "string"}, "replace": {"type": "string"},
    }, ["path", "search", "replace"]),
    _schema("run_shell", "Read-only inspection commands (ls, pwd, cat, head, tail, wc, grep). Use write_file/edit_file for changes.", {
        "command": {"type": "string"}, "timeout": {"type": "integer"},
    }, ["command"]),
    _schema("inspect_page", "Inspect product Three.js 3D page via headless WebGL browser at ?p= scroll positions and/or ?view= landmark views; returns geometric (bbox, ground_gap, frustum, triangles, 404/errors), visual stats, and native VLM screenshot critique.", {
        "entry": {"type": "string"},
        "positions": {"type": "array", "items": {"type": "number"}},
        "views": {"type": "array", "items": {"type": "string"},
                  "description": "Chapter names. The night chapter is the CBD skyline."},
        "mode": {"type": "string", "description": "Lighting at the requested positions: day, dusk or night."},
        "portrait": {"type": "boolean", "description": "Use a 390 by 844 touch viewport for the tour"},
        "vlm_review": {"type": "boolean"},
        "review_focus": {"type": "string"},
    }, []),
]


class ToolRegistry:
    """Executes fixed-schema coding tools inside WorkspaceSandbox."""

    def __init__(
        self,
        sandbox: WorkspaceSandbox,
        shots_dir: Path | None = None,
        max_tool_chars: int = 8000,
        vlm_critic: Any | None = None,
        auto_vlm_review: bool = False,
    ) -> None:
        self.sandbox = sandbox
        self.todo = TodoManager()
        self.shots_dir = shots_dir or (sandbox.root_dir / "traces/shots")
        self.max_tool_chars = max_tool_chars
        self.vlm_critic = vlm_critic
        self.auto_vlm_review = auto_vlm_review
        self.current_step = 0
        self.inspections = 0
        self.reviewed = False
        self.schemas = TOOL_SCHEMAS
        self._handlers = {
            "todo_write": self._todo_write,
            "list_dir": self._list_dir,
            "read_file": self._read_file,
            "write_file": self._write_file,
            "edit_file": self._edit_file,
            "run_shell": self._run_shell,
            "inspect_page": self._inspect_page,
        }

    def _todo_write(self, items: list[dict[str, Any]]) -> tuple[str, int]:
        return self.todo.update(items), 0

    def _list_dir(self, path: str = ".") -> tuple[str, int]:
        target = self.sandbox.resolve_read_path(path)
        if not target.is_dir():
            return f"Not a directory: {path}", 1
        entries = []
        for p in sorted(target.iterdir()):
            kind = "dir" if p.is_dir() else f"{p.stat().st_size}B"
            entries.append(f"{p.name}{'/' if p.is_dir() else ''} ({kind})")
        return "\n".join(entries) if entries else "(empty directory)", 0

    def _read_file(self, path: str, start_line: int = 1, end_line: int | None = None) -> tuple[str, int]:
        target = self.sandbox.resolve_read_path(path)
        if not target.is_file():
            return f"File not found: {path}", 1
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        s = max(1, int(start_line))
        e = min(len(lines), int(end_line)) if end_line else min(len(lines), s + 199)
        body = "\n".join(f"{i}: {lines[i - 1]}" for i in range(s, e + 1))
        return f"[{path} lines {s}-{e} of {len(lines)}]\n{body}", 0

    def _write_file(self, path: str, content: str) -> tuple[str, int]:
        target = self.sandbox.resolve_write_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} chars to {path}", 0

    def _edit_file(self, path: str, search: str, replace: str) -> tuple[str, int]:
        target = self.sandbox.resolve_write_path(path)
        if not target.is_file():
            return f"File not found: {path}", 1
        if not search or search == replace:
            return (f"No change to {path}. Supply a non-empty SEARCH and a different replacement. "
                    "If the intended text is already present, inspect the result or move to the next issue."), 1
        text = target.read_text(encoding="utf-8", errors="replace")
        count = text.count(search)
        if count == 0:
            # A whitespace mismatch should elicit a new exact edit. Do not
            # silently rewrite a different span or change the logged request.
            needle = search.strip()
            if needle and needle != search and text.count(needle) == 1:
                line = text[:text.index(needle)].count("\n") + 1
                return (f"SEARCH block not found in {path}. A unique match at line {line} differs "
                        "in surrounding whitespace. Read that line and use its exact indentation."), 1
            return f"SEARCH block not found in {path} ({len(text.splitlines())} lines). Use read_file to verify exact text.", 1
        if count > 1:
            return f"SEARCH block matched {count} times in {path}; include more context lines to make it unique.", 1
        target.write_text(text.replace(search, replace, 1), encoding="utf-8")
        return f"Updated {path} (replaced 1 block)", 0

    def _run_shell(self, command: str, timeout: int = 30) -> tuple[str, int]:
        res = self.sandbox.run_shell(command, timeout=int(timeout))
        tag = "TIMEOUT" if res.timed_out else f"exit={res.returncode}"
        return f"[{tag}, {res.duration_ms}ms]\n{res.output}", res.returncode

    def _inspect_page(
        self,
        entry: str = "index.html",
        positions: list[float] | None = None,
        views: list[str] | None = None,
        mode: str | None = None,
        vlm_review: bool | None = None,
        review_focus: str = "",
        portrait: bool = False,
    ) -> tuple[str, int]:
        self.inspections += 1
        if getattr(self.sandbox, "allow_sdk", False):
            entry, views, positions = "sdk_gallery.html", ["gallery", "detail"], None
            mode = self.sandbox.sdk_part
            subject = {
                "roof": ("Imperial Chinese wudian roof with ochre ceramic tiles. Curved concave slopes "
                         "and rising eave corners are required. Look for attached curved ridges, seamless "
                         "fascia, tiles draining down each face, and ornaments following the hips. "
                         "Reject straight detached rods, gaps, or warped surface patterns"),
                "bridge": ("A shallow carved marble footbridge. Check for a single continuous walking "
                           "surface sloping to ground at both ends, a clear arch opening, and two visible "
                           "rows of posts and railings above the deck. No horizontal plate or barriers"),
                "glass": ("A flat curtain wall material sample, entire map in daylight then middle floors "
                          "enlarged at dusk. Check for coherent reflections, fine mullions, credible interiors "
                          "and sparse, restrained office lights without an overbright checkerboard"),
                "tower": "A sealed leaning glass loft with a deliberate waist and flared crown",
                "lattice": "An open steel stadium shell with an empty oculus and a saddle rim",
                "membrane": ("An ETFE material swatch on a finely subdivided square panel using the "
                             "material's own displacement. Daylight and then dusk. Check for pillowy, irregular "
                             "translucent-looking blue cushions with shared edges, soft highlight gradients "
                             "and no dark holes, crossing seams or harsh glowing grid"),
                "prism": ("One angular sheared glass office volume with a deliberately sloped roof. "
                          "Check closed solid faces and a fitted graphite diagrid clipped to the facade"),
            }.get(mode, "Seven separate architectural samples")
            review_focus = f"{subject} in a neutral test gallery. Judge this component alone. No surroundings or building bodies expected."
        res = inspect_web_page(
            self.sandbox.writable_dirs[0],
            self.shots_dir / f"{self.current_step:04d}-{self.inspections:02d}",
            entry=entry,
            positions=positions,
            views=views,
            mode=mode,
            portrait=portrait,
        )
        # The reviewer can diagnose a visibly broken assembly even when ray
        # tests fail. A browser crash or a missing specimen has no useful view.
        can_review = res.get("ok") and bool(res.get("screenshots"))
        if entry == "sdk_gallery.html":
            can_review = can_review and (res.get("total_triangles") or 0) > 0
            problems = [err for view in res.get("views", {}).values()
                        for err in (view.get("app_state") or {}).get("errors", [])]
            if problems:
                res = {"geometry_errors": list(dict.fromkeys(problems)), **res, "ok": False}
        if not res.get("ok"):
            self.reviewed = False
        should_vlm = self.auto_vlm_review if vlm_review is None else bool(vlm_review)
        if should_vlm and self.vlm_critic is not None and can_review:
            critique = self.vlm_critic.review(
                res["screenshots"],
                step=self.current_step,
                focus=review_focus,
                geo_summary=res,
            )
            self.reviewed = bool(res.get("ok") and critique.get("ok") and critique.get("passed"))
            res = {"vlm_review": critique, **res}
            if critique.get("ok") and not critique.get("passed"):
                res.setdefault("warnings", []).append(
                    f"VLM visual critic flagged issues (score={critique.get('score')}/10): "
                    f"{'; '.join(critique.get('defects') or [critique.get('summary', '')])}"
                )
        # A long screenshot review or a large scene dump can hide the actual
        # exception in a truncated tool response. Preserve measurements first.
        first = ("geometry_errors", "page_errors", "console_errors", "http_errors")
        errors = {key: res[key] for key in first if res.get(key)}
        if errors:
            res = {**errors, **res}
        return json.dumps(res, ensure_ascii=False, indent=2), (0 if res.get("ok") else 1)

    def execute(self, name: str, raw_args: str | dict[str, Any]) -> tuple[str, int, list[str], int]:
        t0 = real_monotonic()
        before = self.sandbox.snapshot_files()
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
            if name not in self._handlers:
                out, rc = f"Unknown tool: {name}", 1
            else:
                out, rc = self._handlers[name](**args)
        except Exception as exc:
            out, rc = f"Tool error ({type(exc).__name__}): {exc}", 1
        changed = self.sandbox.diff_snapshots(before, self.sandbox.snapshot_files())
        if changed:
            self.reviewed = False
        dur_ms = int((real_monotonic() - t0) * 1000)
        return truncate_text(str(out), max_chars=self.max_tool_chars), int(rc), changed, dur_ms
