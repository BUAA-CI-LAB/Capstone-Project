"""Directory boundary enforcement and subprocess timeout isolation."""

from __future__ import annotations

import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import sysconfig
import threading
from dataclasses import dataclass
from pathlib import Path

from harness.tracer import real_monotonic

SDK_STUDIES = {"0a": "roof", "0b": "bridge", "0c": "glass", "0d": "tower",
               "0e": "lattice", "0f": "membrane", "0g": "prism"}


class SandboxError(PermissionError):
    """Raised when an operation attempts to escape or mutate protected paths."""


@dataclass
class CmdResult:
    returncode: int
    output: str
    duration_ms: int
    timed_out: bool = False


class WorkspaceSandbox:
    """Restricts writes to designated product directories and isolates shell runs."""

    def __init__(
        self,
        root_dir: str | Path,
        writable_subdirs: tuple[str, ...] = ("product",),
        cmd_timeout: int = 30,
        max_output_chars: int = 12000,
        allow_sdk: bool = False,
        sdk_part: str | None = None,
    ) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.allow_sdk = allow_sdk
        if sdk_part is not None and (not allow_sdk or sdk_part not in SDK_STUDIES.values()):
            raise SandboxError("Unknown or unauthorized SDK study")
        self.sdk_part = sdk_part
        self.writable_dirs = [self.root_dir / sub for sub in writable_subdirs]
        for wdir in self.writable_dirs:
            if (wdir.resolve() != wdir or not wdir.is_relative_to(self.root_dir)
                    or wdir == self.root_dir or wdir.is_relative_to(self.root_dir / "tasks")):
                raise SandboxError(f"Invalid writable directory: {wdir}")
            wdir.mkdir(parents=True, exist_ok=True)
        if not self.writable_dirs or cmd_timeout < 1 or max_output_chars < 1:
            raise ValueError("A writable directory and positive command limits are required")
        self.cmd_timeout = cmd_timeout
        self.max_output_chars = max_output_chars

    def _resolve(self, path: str | Path) -> Path:
        raw = Path(path)
        return (raw if raw.is_absolute() else self.root_dir / raw).resolve()

    def resolve_read_path(self, path: str | Path) -> Path:
        resolved = self._resolve(path)
        if not resolved.is_relative_to(self.root_dir):
            raise SandboxError(f"Read path outside workspace: {resolved}")
        return resolved

    def resolve_write_path(self, path: str | Path) -> Path:
        resolved = self._resolve(path)
        # In particular, an SDK alias must never authorize a write to Three.js.
        if resolved != Path(os.path.abspath(self.root_dir / path)):
            raise SandboxError(f"Write denied through symlink: {path}")
        if resolved.exists() and (not resolved.is_file() or resolved.stat().st_nlink != 1):
            raise SandboxError(f"Write denied for non-regular or shared file: {path}")
        vendor_dir = self.root_dir / "product" / "vendor"
        if self.allow_sdk:
            permitted = vendor_dir / (f"arch/{self.sdk_part}.js" if self.sdk_part else "arch_sdk.js")
            if resolved != permitted:
                raise SandboxError(f"This study can write only {permitted.relative_to(self.root_dir)}")
        elif resolved.is_relative_to(vendor_dir):
            raise SandboxError(f"Write denied for read-only vendor dir: {resolved}")
        if any(resolved.is_relative_to(wdir) for wdir in self.writable_dirs):
            return resolved
        allowed = ", ".join(str(d) for d in self.writable_dirs)
        raise SandboxError(f"Write denied for {resolved}; writable dirs: [{allowed}]")

    def snapshot_files(self) -> dict[str, tuple[int, int]]:
        state: dict[str, tuple[int, int]] = {}
        for wdir in self.writable_dirs:
            if not wdir.exists():
                continue
            for item in wdir.rglob("*"):
                if item.is_file():
                    st = item.stat()
                    rel = item.relative_to(self.root_dir).as_posix()
                    state[rel] = (st.st_mtime_ns, st.st_size)
        return state

    @staticmethod
    def diff_snapshots(before: dict[str, tuple[int, int]], after: dict[str, tuple[int, int]]) -> list[str]:
        return sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))

    def _read_only_command(self, command: str, cwd: Path) -> list[str]:
        """Build an argv without a shell, arbitrary executables or option injection."""
        words = shlex.split(command)
        if not words or any(c in command for c in "\n\r\0") or any(
            w in {";", "|", "&", "&&", "||", ">", ">>", "<"} for w in words
        ):
            raise SandboxError("Use one read-only command without pipes or redirections")
        program, args = words[0], words[1:]

        def resource(name: str) -> str:
            p = Path(name)
            if p.parts and p.parts[0] in {"product", "tasks"}:
                p = self.root_dir / p
            resolved = self.resolve_read_path(cwd / p)
            if not any(resolved.is_relative_to(d) for d in [*self.writable_dirs, self.root_dir / "tasks"]):
                raise SandboxError(f"Only product and task files are available: {name}")
            if not (resolved.is_file() or resolved.is_dir()):
                raise SandboxError(f"No regular file or directory at {name}")
            return str(resolved)

        if program == "node" and len(args) == 2 and args[0] in {"--check", "-c"}:
            node = shutil.which("node", path=os.defpath)
            if not node:
                node = str(Path(sysconfig.get_path("purelib")) / "playwright" / "driver" / "node")
            if not Path(node).is_file():
                raise SandboxError("Node.js is unavailable; use inspect_page")
            return [node, "--check", resource(args[1])]

        # Accept only flags with no file or command argument. Operands below are
        # resolved to absolute paths and passed after an option terminator.
        flags = {
            "ls": r"-[alhA1tSR]+", "cat": r"-[nbs]+", "wc": r"-[clwm]+",
            "head": r"-[0-9]+", "tail": r"-[0-9]+", "grep": r"-[nFiEichlvwr]+",
        }
        if program not in flags and program not in {"pwd", "sleep"}:
            raise SandboxError("Allowed: ls, cat, wc, head, tail, grep, pwd, sleep, node --check. "
                               "For changes use write_file or edit_file.")
        binary = shutil.which(program, path=os.defpath)
        if binary is None:
            raise SandboxError(f"{program} not installed")
        if program == "sleep":
            if len(args) != 1 or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", args[0]):
                raise SandboxError("Expected sleep SECONDS")
            return [binary, *args]
        if program == "pwd":
            if args:
                raise SandboxError("Expected pwd without arguments")
            return [binary]
        argv = [binary]
        while args and args[0].startswith("-"):
            opt = args.pop(0)
            if opt == "--":
                break
            if opt == "-n" and program in {"head", "tail"} and args and args[0].isdigit():
                argv.extend([opt, args.pop(0)])
            elif re.fullmatch(flags[program], opt):
                argv.append(opt)
            else:
                raise SandboxError(f"Unsupported {program} option: {opt}")
        argv.append("--")
        if program == "grep":
            if not args:
                raise SandboxError("Expected grep PATTERN PATH")
            argv.append(args.pop(0))
        if not args and program in {"grep", "ls"}:
            args.append(".")
        return [*argv, *(resource(name) for name in args)]

    def run_shell(self, command: str, cwd: str | Path | None = None, timeout: int | None = None) -> CmdResult:
        """Agent diagnostics. Only file tools may mutate product source."""
        try:
            run_cwd = self.resolve_read_path(cwd) if cwd else self.writable_dirs[0]
            argv = self._read_only_command(command, run_cwd)
        except (SandboxError, ValueError, OSError) as exc:
            return CmdResult(126, f"Read-only shell: {exc}"[:self.max_output_chars], 0)
        limit = max(1, min(timeout or self.cmd_timeout, self.cmd_timeout))
        return self._run(argv, run_cwd, limit, {"PATH": os.defpath, "LC_ALL": "C.UTF-8"})

    def run_verifier(self, command: str, cwd: str | Path | None = None, timeout: int | None = None) -> CmdResult:
        """Trusted CLI-supplied acceptance command, never exposed as an agent tool."""
        run_cwd = self.resolve_read_path(cwd) if cwd else self.root_dir
        env = os.environ.copy()
        # Do not resolve a venv symlink to the system Python.
        env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{env.get('PATH', '')}"
        env.update({"NO_PROXY": "127.0.0.1,localhost,::1", "no_proxy": "127.0.0.1,localhost,::1"})
        return self._run(command, run_cwd, timeout or self.cmd_timeout, env)

    def _run(self, command: str | list[str], cwd: Path, limit: int, env: dict[str, str]) -> CmdResult:
        started = real_monotonic()
        cap = self.max_output_chars
        head = tail = ""
        length = 0

        def drain() -> None:
            # Drain even after the cap so verbose diagnostics cannot fill a pipe
            # or force the harness to buffer the entire output in memory.
            nonlocal head, tail, length
            assert proc.stdout is not None
            with proc.stdout as stream:
                for chunk in iter(lambda: stream.read(8192), ""):
                    length += len(chunk)
                    head += chunk[:cap - len(head)]
                    tail = (tail + chunk)[-cap:]

        proc = subprocess.Popen(
            command, shell=isinstance(command, str), cwd=cwd, env=env, text=True,
            encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, start_new_session=(os.name == "posix"),
        )
        reader = threading.Thread(target=drain, daemon=True)
        reader.start()
        timed_out = False
        try:
            rc = proc.wait(timeout=limit)
            reader.join(max(0, limit - (real_monotonic() - started)))
            if reader.is_alive():
                raise subprocess.TimeoutExpired(command, limit)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
            except ProcessLookupError:
                pass
            proc.wait()
            reader.join(1)
            rc = -1
        if length > cap:
            marker = "\n... [truncated] ...\n"
            keep = max(0, (cap - len(marker)) // 2)
            head = (head[:keep] + marker + (tail[-keep:] if keep else ""))[:cap]
        if timed_out:
            tag = f"[TIMEOUT after {limit}s]"
            head = head[:max(0, cap - len(tag) - 1)] + "\n" + tag
        return CmdResult(rc, head.strip()[:cap], int((real_monotonic() - started) * 1000), timed_out)
