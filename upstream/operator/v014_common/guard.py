"""Restrict generated checkpoints and evaluation outputs to the local model directory."""
from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys
_base = str(_Path(__file__).resolve().parents[2])
if _base not in _sys.path:
    _sys.path.insert(0, _base)
import simulation_paths as _sp


import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

V014_ROOT = _sp.local("operator")


def assert_v014_writable(path: Path | str) -> Path:
    p = Path(path).resolve()
    if not p.is_relative_to(V014_ROOT):
        raise PermissionError("Write outside local model directory")
    return p


def sha256_file(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def snapshot_hashes(paths: Iterable[Path | str]) -> dict[str, str]:
    return {str(Path(p).resolve()): sha256_file(p) for p in paths}


def verify_hashes(snapshot: dict[str, str]) -> bool:
    return all(sha256_file(p) == h for p, h in snapshot.items())


def _default_enc(x: Any) -> Any:
    if hasattr(x, "tolist"):
        return x.tolist()
    if hasattr(x, "item"):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(f"Object of type {type(x)} is not JSON serializable")


def save_json(path: Path | str, obj: Any) -> Path:
    p = assert_v014_writable(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_default_enc, allow_nan=False), encoding="utf-8")
    return p
