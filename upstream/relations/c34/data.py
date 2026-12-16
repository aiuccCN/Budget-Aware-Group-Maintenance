"""Observation-only interfaces. Simulator truth is loaded by scoring, never fitting.

All times are physical seconds, all values SI unless the channel contract says
otherwise. A window retains absolute time and known input-event times. A missing
measurement is NaN, including every masked point; no hidden clean values travel
through the fitting API.
"""
from __future__ import annotations

import csv
import hashlib
import gzip
import lzma
import json
from pathlib import Path
from typing import Any

import numpy as np


def json_read(path):
    path=Path(path)
    opener=gzip.open if path.suffix=='.gz' else lzma.open if path.suffix=='.xz' else open
    with opener(path,'rt',encoding='utf-8-sig') as stream:
        result=json.load(stream)
    if isinstance(result,dict) and result.get('__c34_storage__')=='exact_fit_reference_v1':
        payload=Path(result['payload_path'])
        if sha256(payload)!=result['payload_sha256']:
            raise ValueError('Referenced result hash mismatch: '+str(payload))
        body=json_read(payload)
        body.update(result['metadata'])
        return body
    return result


def plain(value: Any):
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def json_write(path, value, *, overwrite=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Large machine-readable outputs remain ordinary JSON with every value;
    # whitespace compression materially reduces the full experiment footprint.
    compact=path.name in ("result.json","result.json.gz","result.json.xz","full_plan.json","worker_runtime.json")
    opener=gzip.open if path.suffix=='.gz' else lzma.open if path.suffix=='.xz' else open
    with opener(path,"wt" if overwrite else "xt", encoding="utf-8") as f:
        # Plans contain only JSON types. Stream them directly rather than making
        # two more multi-gigabyte copies of the full task graph.
        payload=value if path.name in ("full_plan.json","worker_runtime.json") else plain(value)
        json.dump(payload,f,ensure_ascii=False,indent=None if compact else 2,
                  separators=(",",":") if compact else None,allow_nan=False)
        f.write("\n")


def write_task_result(path,value):
    """One losslessly compressed numerical payload, small per-task provenance.

    The ordinary JSON manifest documents its storage format. json_read resolves
    it with a checksum check; no output arrays, seeds or fitting records are lost.
    """
    reuse=value.get('exact_fit_reuse') if isinstance(value,dict) else None
    if reuse:
        names=('exact_fit_reuse','observation_id','manifest_sha256','declared_method','frozen_reference')
        json_write(path,dict(__c34_storage__='exact_fit_reference_v1',
            payload_path=reuse['path'],payload_sha256=reuse['sha256'],
            metadata={k:value[k] for k in names if k in value}))
        return [Path(reuse['path'])]
    json_write(path,value)
    return []


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_columns(path, columns):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = set(columns) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
        rows = [[float(r[c]) if r[c].strip() else np.nan for c in columns] for r in reader]
    a = np.asarray(rows, dtype=float)
    if a.ndim != 2 or len(a) < 2:
        raise ValueError("A trajectory needs at least two rows")
    return a


def validate_observation(obs):
    forbidden = {"truth", "theta_true", "ground_truth", "fault_onset", "source_label", "y_clean"}
    if forbidden & set(obs):
        raise ValueError(f"Truth cannot enter a learner: {forbidden & set(obs)}")
    t, u, y = (np.asarray(obs[k], dtype=float) for k in ("t", "u", "y"))
    mask = np.asarray(obs["mask"], dtype=bool)
    if t.ndim != 1 or len(t) < 2 or np.any(np.diff(t) <= 0) or not np.isfinite(t).all():
        raise ValueError("t must be finite and strictly increasing")
    if u.ndim != 2 or y.ndim != 2 or len(t) != len(u) or len(t) != len(y) or y.shape != mask.shape:
        raise ValueError("Expected t[N], u[N,P], y/mask[N,M]")
    if not np.isfinite(u).all() or not np.isfinite(y[mask]).all():
        raise ValueError("Known inputs and available observations must be finite")
    if np.isfinite(y[~mask]).any():
        raise ValueError("Masked values must be removed, not just marked unavailable")
    if len(obs["input_names"]) != u.shape[1] or len(obs["output_names"]) != y.shape[1]:
        raise ValueError("Column-name and array dimensions differ")
    return obs


def load_observation(csv_path, contract, *, case_id, event_times=()):
    names = [contract.get("time_column", "t")] + contract["input_columns"] + contract["output_columns"]
    a = read_columns(csv_path, names)
    p = len(contract["input_columns"])
    y = a[:, 1 + p:]
    obs = dict(case_id=case_id, t=a[:, 0], u=a[:, 1:1 + p], y=y,
               mask=np.isfinite(y), input_names=contract["input_names"],
               output_names=contract["output_names"], event_times=np.asarray(event_times, float))
    return validate_observation(obs)


def window(obs, start, end):
    keep = (obs["t"] >= start) & (obs["t"] <= end)
    out = {k: np.asarray(obs[k])[keep].copy() for k in ("t", "u", "y", "mask")}
    for k in ("case_id", "input_names", "output_names"):
        out[k] = obs[k]
    # Earlier events can still contribute to the current window. Never drop them
    # merely because their onsets precede the window's left boundary.
    out["event_times"] = np.asarray(obs.get("event_times", []))[np.asarray(obs.get("event_times", [])) <= end]
    return validate_observation(out)


def chronological_windows(obs, duration_s, stride_s, *, min_observed_per_channel=3):
    if min(duration_s, stride_s) <= 0:
        raise ValueError("Window duration and stride must be positive")
    end = float(obs["t"][0] + duration_s)
    while end <= obs["t"][-1] + 1e-9:
        w = window(obs, end - duration_s, end)
        if np.any(w["mask"].sum(axis=0) < min_observed_per_channel):
            w["insufficient_observations"] = True
        yield w
        end += stride_s


def observation_split(obs, *, fit_fraction=0.65, select_fraction=0.15):
    """Within a past window: chronological fit / selection / verification masks.

    A continuous interpolation grid is retained. Only fit observations enter the
    optimizer; later masks are scored with frozen parameters. These are past
    observations for the next forecast, not the final future test trajectory.
    """
    if fit_fraction <= 0 or select_fraction <= 0 or fit_fraction + select_fraction >= 1:
        raise ValueError("Need nonempty chronological fit/select/check portions")
    n = len(obs["t"])
    i, j = int(n * fit_fraction), int(n * (fit_fraction + select_fraction))
    if not 1 < i < j < n:
        raise ValueError("Too few rows for three chronological portions")
    masks = []
    for left, right in ((0, i), (i, j), (j, n)):
        m = np.zeros_like(obs["mask"], dtype=bool)
        m[left:right] = obs["mask"][left:right]
        masks.append(m)
    return masks


def blocked_row_roles(times, *, block_duration_s=1000.0, select_blocks=(4, 9), check_blocks=(6, 11, 13)):
    """Partition time rows into contiguous non-overlapping fit/select/check blocks."""
    t = np.asarray(times, dtype=float)
    if t.ndim != 1 or len(t) < 6 or block_duration_s <= 0:
        raise ValueError("Valid 1D time grid and positive block_duration_s required")
    span = float(t[-1] - t[0])
    n_blocks = max(int(np.round(span / block_duration_s)), 1)
    # Assign right endpoint t[-1] to the final block (n_blocks - 1).
    block_idx = np.floor((t - t[0]) / block_duration_s + 1e-12).astype(int)
    block_idx = np.clip(block_idx, 0, n_blocks - 1)
    sel_set = {int(b) for b in select_blocks if int(b) < n_blocks}
    chk_set = {int(b) for b in check_blocks if int(b) < n_blocks}
    if sel_set & chk_set:
        raise ValueError("Selection and check block indices must be disjoint")
    # For shorter rolling windows (e.g. 9000s = 9 blocks), ensure nonempty select/check
    if not sel_set or not chk_set:
        raise ValueError(f"Blocked split has empty select/check on span={span}s (n_blocks={n_blocks})")
    sel_rows = np.isin(block_idx, sorted(sel_set))
    chk_rows = np.isin(block_idx, sorted(chk_set))
    fit_rows = ~(sel_rows | chk_rows)
    if not (fit_rows.any() and sel_rows.any() and chk_rows.any()):
        raise ValueError("Blocked split produced an empty fit, selection, or check row set")
    return fit_rows, sel_rows, chk_rows


def blocked_observation_split(obs, *, block_duration_s=1000.0, select_blocks=(4, 9), check_blocks=(6, 11, 13)):
    """Contiguous block hold-out split avoiding extrapolative regime mismatch."""
    fit_rows, sel_rows, chk_rows = blocked_row_roles(
        obs["t"], block_duration_s=block_duration_s, select_blocks=select_blocks, check_blocks=check_blocks)
    base_mask = np.asarray(obs["mask"], dtype=bool)
    return [
        base_mask & fit_rows[:, None],
        base_mask & sel_rows[:, None],
        base_mask & chk_rows[:, None],
    ]


def restricted(obs, allowed_mask):
    out = {k: obs[k] for k in ("t", "u", "input_names", "output_names", "event_times") if k in obs}
    out["case_id"] = "observation_only"
    out["mask"] = np.asarray(allowed_mask, bool) & obs["mask"]
    out["y"] = np.where(out["mask"], obs["y"], np.nan)
    return validate_observation(out)


def make_measurements(clean_y, *, scale, noise_fraction, seed, stride=1, gaps=(), times=None,
                      initial_prefix_s=0.0, bias=None):
    """Record-side noise only. Does not alter plant state or controller signals."""
    clean_y, scale = np.asarray(clean_y, float), np.asarray(scale, float)
    if clean_y.ndim != 2 or scale.shape != (clean_y.shape[1],) or np.any(scale <= 0):
        raise ValueError("Positive source-only scale per channel is required")
    if stride < 1 or noise_fraction < 0:
        raise ValueError("Invalid noise or stride")
    t = np.asarray(times if times is not None else np.arange(len(clean_y)), float)
    rng = np.random.default_rng(seed)
    y = clean_y + rng.normal(size=clean_y.shape) * scale * noise_fraction
    if bias is not None:
        y += np.broadcast_to(np.asarray(bias, float), y.shape)
    available = np.arange(len(y)) % stride == 0
    if initial_prefix_s > 0:
        available |= t <= t[0] + initial_prefix_s
    for a, b in gaps:
        available &= ~((t >= a) & (t <= b))
    mask = np.broadcast_to(available[:, None], y.shape).copy()
    return np.where(mask, y, np.nan), mask


def assert_disjoint_groups(records):
    """All load/source/noise variants of one operating history stay in one split."""
    seen = {}
    for r in records:
        group, role = r["group_id"], r["role"]
        if group in seen and seen[group] != role:
            raise ValueError(f"Trajectory family {group} crosses {seen[group]} / {role}")
        seen[group] = role


def write_observation_csv(path, obs):
    validate_observation(obs)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t", *obs["input_names"], *obs["output_names"]])
        for row in np.column_stack((obs["t"], obs["u"], obs["y"])):
            writer.writerow(["" if not np.isfinite(x) else format(x, ".17g") for x in row])
