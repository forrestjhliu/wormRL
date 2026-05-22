"""共享路径工具, 供 sac/ 下多个模块使用。"""

from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_input_path(path: Path, label: str) -> Path:
    raw = Path(path)
    candidates: List[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.append(raw)
        candidates.append(PROJECT_ROOT / raw)
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    tried = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"{label} not found: {path}. tried: {tried}")


def resolve_output_path(path: Path) -> Path:
    raw = Path(path)
    if raw.is_absolute():
        return raw
    return (PROJECT_ROOT / raw).resolve()


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
