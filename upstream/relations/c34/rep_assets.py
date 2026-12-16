"""Read-only C2 adapters. No legacy experiment entrypoint is imported.

Source snapshots remain external and immutable. Unweighted coefficient SVD
removes the function-space metric from direction selection, while sharing the
same mechanism-learned source candidates. It is not a pure-data POD baseline.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


@lru_cache(maxsize=8)
def source_module(path):
    """Unique module identity avoids legacy common/motif_core name collisions."""
    path = str(Path(path).resolve())
    name = "_c34_source_" + hashlib.sha256(path.encode()).hexdigest()[:20]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses require the defining module here
    old = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = old
    return module


def coefficient_svd_basis(net, gram, rank):
    """Ordinary SVD of vec(source net coefficients), then Gram norm per mode.

    Gram is deliberately absent from direction selection. Individual rescaling
    gives comparable amplitudes through the same decoder without rotating or
    Gram-orthogonalizing the selected coefficient-space directions.
    """
    net, gram = np.asarray(net, float), np.asarray(gram, float)
    if net.ndim != 3 or gram.shape != (net.shape[1], net.shape[1]):
        raise ValueError("Expected source net[E,L,d] and Gram[L,L]")
    if not np.isfinite(net).all() or not np.isfinite(gram).all():
        raise ValueError("Source coefficient SVD requires finite arrays")
    _, singular, vh = np.linalg.svd(net.reshape(len(net), -1), full_matrices=False)
    if rank < 1 or rank > len(singular) or singular[rank-1] <= singular[0]*1e-12:
        raise ValueError("Requested coefficient-SVD rank exceeds source numerical rank")
    directions = vh[:rank].reshape(rank, *net.shape[1:])
    norm_squared = np.einsum("kld,lm,kmd->k", directions, gram, directions)
    if not np.isfinite(norm_squared).all() or np.any(norm_squared <= 0):
        raise ValueError("Source Gram must give positive norms for selected directions")
    return directions/np.sqrt(norm_squared)[:, None, None]


_VERIFIED_HASHES: set[tuple[str, str]] = set()
_REGISTRY_CACHE: dict[str, dict] = {}
_RAW_ASSET_CACHE: dict[tuple[str, str, tuple[tuple[str, str], ...]], dict] = {}


def _read_json_cached(path):
    key = str(Path(path).resolve())
    cached = _REGISTRY_CACHE.get(key)
    if cached is None:
        cached = read_json(path)
        _REGISTRY_CACHE[key] = cached
    return cached


def load_assets(config):
    source = config.get("c2_assets")
    if source is None:
        source = Path(__file__).resolve().parents[1] / "configs/c2_assets.json"
    registry = _read_json_cached(source) if isinstance(source, (str, Path)) else source
    plant = config["plant"]
    if "assets" in registry:
        noise = config.get("noise", "noise00")
        key = "coupled" if plant == "coupled" else "reheater_" + noise
        entry = registry["assets"][key]
    else:
        key = plant
        entry = registry
    sha_items = tuple(sorted((str(Path(p).resolve()), exp) for p, exp in entry.get("sha256", {}).items()))
    for path, expected in entry.get("sha256", {}).items():
        resolved = str(Path(path).resolve())
        pair = (resolved, expected)
        if pair not in _VERIFIED_HASHES:
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
                raise ValueError("C2 asset hash changed: " + path)
            _VERIFIED_HASHES.add(pair)
    cache_key = (plant, key, sha_items)
    raw = _RAW_ASSET_CACHE.get(cache_key)
    if raw is None or not sha_items:
        with np.load(entry["state"], allow_pickle=False) as z:
            state = {k: z[k].copy() for k in z.files if k in
                     ("shape", "W", "Z", "coefficients")}
        if plant == "reheater":
            with np.load(entry["source"], allow_pickle=False) as z:
                arrays = {k: z[k].copy() for k in ("knots", "scale", "head_scale", "gram")}
            base_shape = state["shape"]
            net = np.einsum("ek,kld->eld", state["Z"], state["W"])
            norms = read_json(entry["normalization"])
        elif plant == "coupled":
            with np.load(entry["basis"], allow_pickle=False) as z:
                base_shape = z["shapes"].copy()
                arrays = dict(scale=z["output_scale"].copy(), head_scale=z["latent_scale"].copy())
            spec = read_json(entry["basis_meta"])["spec"]
            arrays["knots"] = np.r_[np.zeros(spec["degree"] + 1), spec["interior_knots"],
                                      np.full(spec["degree"] + 1, spec["horizon"])]
            # Exact source SplineSpec.gram construction, without importing its
            # experiment runner or any module named common/motif_core.
            grid = np.linspace(0, arrays["knots"][-1], 1561)
            b = BSpline.design_matrix(grid, arrays["knots"], 3).toarray()[:, 1:]
            arrays["gram"] = b.T @ b / len(b)
            net = state["coefficients"]
            norms = {}
        else:
            raise ValueError("Unknown plant: " + plant)
        raw = dict(entry=entry, base_shape=base_shape, net=net,
                   model=read_json(entry["model"]), normalization=norms, arrays=arrays)
        if sha_items:
            _RAW_ASSET_CACHE[cache_key] = raw
    base_shape = raw["base_shape"]
    arrays = {k: v.copy() for k, v in raw["arrays"].items()}
    k = int(config.get("rank", entry["rank"]))
    if not 1 <= k <= len(base_shape):
        raise ValueError("Requested rank exceeds saved C2 source capacity")
    if config["method"] == "coefficient_svd":
        shape = coefficient_svd_basis(raw["net"], arrays["gram"], k)
    else:
        shape = base_shape[:k].copy()
    return dict(entry=copy.deepcopy(raw["entry"]),
                shape=shape, model=copy.deepcopy(raw["model"]),
                normalization=dict(raw["normalization"]), **arrays)
