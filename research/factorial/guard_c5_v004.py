"""Stage 0 guard for distribution.

The output directory is local to this module. Upstream paths default to
empty input locations and can be mapped in memory by the author adapter.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

_LOCAL = Path(__file__).resolve().parent / "_local"
EXP_ROOT = _LOCAL / "output"

V005_SNAP = _LOCAL / "inputs" / "basis"
V006_ROOT = _LOCAL / "inputs" / "relations"
V011_C4 = _LOCAL / "inputs" / "fit"
V014_C4 = _LOCAL / "inputs" / "operator" / "c4"

UPSTREAM_FROZEN_ASSETS: dict[str, Path] = {
    "ch2_closed_loop_basis_npz": V005_SNAP / "basis.npz",
    "ch2_closed_loop_basis_json": V005_SNAP / "basis.json",
    "ch2_closed_loop_model_json": V005_SNAP / "model.json",
    "ch4_v006_config": V006_ROOT / "configs/c4_final_v006.json",
    "ch4_local_relation_gates_151": V011_C4 / "cache_refit/relation_gates_151_w1000.json",
    "ch4_frozen_operator_pt": V014_C4 / "models/c4_v014_operator_frozen.pt",
    "ch4_frozen_protocol_json": V014_C4 / "results/frozen_protocol_c4_v014.json",
}


def assert_v004_writable(path: Path | str) -> Path:
    p = Path(path).resolve()
    try:
        p.relative_to(EXP_ROOT)
    except ValueError as exc:
        raise PermissionError(f"Blocked write outside v004 workspace: {p}") from exc
    return p


def writable_path(path: Path | str) -> Path:
    p = assert_v004_writable(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_upstream_assets() -> dict[str, dict[str, Any]]:
    manifest: dict[str, dict[str, Any]] = {}
    for key, p in UPSTREAM_FROZEN_ASSETS.items():
        if not p.is_file():
            raise FileNotFoundError(f"Missing frozen upstream asset [{key}]: {p}")
        manifest[key] = {
            "path": str(p),
            "size_bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
        }
    return manifest


def save_json(path: Path | str, obj: Any) -> Path:
    p = writable_path(path)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def load_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_csv(path: Path | str, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> Path:
    p = writable_path(path)
    if not rows:
        p.write_text("", encoding="utf-8-sig")
        return p
    cols = fieldnames or list(rows[0].keys())
    with p.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return p
