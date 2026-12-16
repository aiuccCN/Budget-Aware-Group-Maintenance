"""v011 shared cache-key and provenance utilities.

Rule: a cache file may only be reused if its stored key equals the key computed from
(data manifest, masks, assets, config, algorithm source digests). Any mismatch -> recompute.
Historical v006-v010 outputs are read-only inputs; never write into those directories.
"""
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

V011_ROOT = _sp.local("fit")


def _canon(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")


def digest_obj(obj: Any) -> str:
    return hashlib.sha256(_canon(obj)).hexdigest()[:16]


def digest_files(paths: Iterable[Path | str]) -> str:
    h = hashlib.sha256()
    for p in sorted(str(x) for x in paths):
        h.update(p.encode("utf-8"))
        h.update(Path(p).read_bytes())
    return h.hexdigest()[:16]


def make_key(*, data: Any, config: Any, sources: Iterable[Path | str]) -> dict:
    return {"data": digest_obj(data), "config": digest_obj(config), "code": digest_files(sources)}


def assert_writable(path: Path | str) -> None:
    if not Path(path).resolve().is_relative_to(V011_ROOT):
        raise PermissionError("Write outside local fit cache")


def load_cache(path: Path | str, key: dict):
    p = Path(path)
    if not p.exists():
        return None
    doc = json.loads(p.read_text(encoding="utf-8"))
    if doc.get("_cache_key") != key:
        print(f"[cache] key mismatch -> recompute: {p.name}", flush=True)
        return None
    return doc.get("payload")


def save_cache(path: Path | str, key: dict, payload: Any) -> None:
    p = Path(path)
    assert_writable(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"_cache_key": key, "payload": payload}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
