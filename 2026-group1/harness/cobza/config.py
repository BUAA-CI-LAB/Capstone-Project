"""Runtime settings; model servers remain externally managed."""

import os
from dataclasses import dataclass
from pathlib import Path

MODELS = ("Qwen3.5-2B", "Qwen3.8-27B")


def project_root(cwd: Path) -> Path:
    for directory in (cwd, *cwd.parents):
        if (directory / ".git").exists() or (directory / "pyproject.toml").is_file():
            return directory
    return cwd


@dataclass(frozen=True)
class Settings:
    root: Path
    cwd: Path
    base_url: str = "http://127.0.0.1:8000/v1"
    output_tokens: int = 4096
    max_steps: int = 100
    planning: bool = False
    max_calls: int = 100
    max_tools: int = 200
    max_replans: int = 2
    timeout: float = 600
    temperature: float = 0
    seed: int = 1234

    @classmethod
    def discover(cls) -> "Settings":
        cwd = Path.cwd().resolve()
        return cls(
            root=project_root(cwd),
            cwd=cwd,
            base_url=os.environ.get("COBZA_BASE_URL", "http://127.0.0.1:8000/v1").rstrip("/"),
        )

    @property
    def session_root(self) -> Path:
        return self.root / ".cobza" / "sessions"
