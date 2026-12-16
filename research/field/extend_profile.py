"""Chronological grid assembly and profile projection. All inputs stay in memory."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    """Optional local integrity check. Do not publish fingerprints of private material."""
    h = sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def relative_minutes(times, origin):
    """Map local timestamps to integer minute bins. Resolve time zones before use."""
    t = np.asarray(times, dtype="datetime64[us]")
    base = np.datetime64(origin, "us")
    require(not np.isnat(base) and not np.any(np.isnat(t)), "Missing clock values")
    return (t - base).astype("timedelta64[m]").astype(np.int64)


def read_grid(path, array_key, clock_key, columns, convert_clock):
    """Select local input channels in a private column order."""
    with np.load(path, allow_pickle=False) as data:
        return convert_clock(data[clock_key]), data[array_key][:, list(columns)]


def read_extension(path, clock_column, columns, convert_clock, dtype):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        table = csv.DictReader(f)
        times, samples = [], []
        for row in table:
            times.append(row[clock_column])
            samples.append([row[k] for k in columns])
    return convert_clock(times), np.asarray(samples, dtype=dtype)


def source(blocks, expected_minutes, *, require_overlap=False):
    """Validate a cached grid and all continuations, including overlap records."""
    grid = None
    overlap_seen = False
    for ticks, samples in blocks:
        ticks = np.asarray(ticks)
        values = np.asarray(samples)
        require(ticks.ndim == 1 and ticks.size and np.issubdtype(ticks.dtype, np.integer),
                "Expected integer offsets")
        require(values.ndim == 2 and len(values) == len(ticks) and values.shape[1] > 0,
                "Invalid block shape")
        require(np.isfinite(values).all(), "Incomplete processed data")
        start = int(ticks[0])
        require(start >= 0 and np.all(np.diff(ticks.astype(np.int64)) == 1),
                "Nonconsecutive offsets")
        if grid is None:
            require(start == 0, "First offset must be zero")
            grid = values.copy()
            continue
        require(start <= len(grid) and values.shape[1] == grid.shape[1], "Grid discontinuity")
        n = min(len(grid) - start, len(values))
        if n:
            require(np.array_equal(values[:n], grid[start:start + n]), "Overlap mismatch")
            overlap_seen = True
        if n < len(values):
            grid = np.concatenate([grid, values[n:]], axis=0)
    require(grid is not None and len(grid) == expected_minutes, "Incomplete span")
    require(not require_overlap or overlap_seen, "Overlap comparison missing")
    return grid


@dataclass(frozen=True)
class Plan:
    """Indices address columns of the locally mapped dense matrix."""
    split: int
    period: int
    minimum_active: int
    segment_lengths: tuple[int, ...]
    online_above: tuple[tuple[int, float], ...]
    offline_below: tuple[tuple[int, float], ...]
    pressure_columns: tuple[int, ...]
    load_floor: float
    load_span: float

    def validate(self, grid):
        require(grid.ndim == 2 and np.isfinite(grid).all(), "Invalid grid")
        require(0 < self.minimum_active <= self.period <= min(self.split, len(grid) - self.split),
                "Invalid window bounds")
        require(self.segment_lengths and min(self.segment_lengths) > 0, "Invalid segment lengths")
        require(self.online_above and self.offline_below and self.pressure_columns, "Empty rule")
        for rule in (self.online_above, self.offline_below):
            require(len(dict(rule)) == len(rule), "Repeated test column")
            require(all(np.isfinite(t) for _, t in rule), "Missing threshold")
        require(len(set(self.pressure_columns)) == len(self.pressure_columns), "Repeated channel")
        indices = set(dict(self.online_above)) | set(dict(self.offline_below)) | set(self.pressure_columns)
        require(min(indices) >= 0 and max(indices) < grid.shape[1], "Invalid column mapping")
        require(np.isfinite([self.load_floor, self.load_span]).all() and self.load_span > 0,
                "Invalid simulation scale")

    def masks(self, grid):
        self.validate(grid)
        on = np.logical_and.reduce([grid[:, i] > t for i, t in self.online_above])
        off = np.logical_and.reduce([grid[:, i] < t for i, t in self.offline_below])
        require(not np.any(on & off), "Inconsistent thresholds")
        return on, off

    def windows(self, on):
        """Drop incomplete tails separately on each side of the split."""
        for phase, (start, stop) in enumerate(((0, self.split), (self.split, len(on)))):
            for idx in range((stop - start) // self.period):
                left = start + idx * self.period
                region = slice(left, left + self.period)
                count = int(on[region].sum())
                yield dict(phase=phase, index=idx, active=count,
                           eligible=count >= self.minimum_active), region


def project(windows, plan):
    """Rank each measurement family against its own reference population."""
    ref = [w for w in windows if w["eligible"] and w["phase"] == 0]
    test = [w for w in windows if w["eligible"] and w["phase"] == 1]
    require(ref and len(test) >= sum(plan.segment_lengths), "Insufficient qualified windows")
    names = [k for k in ref[0] if k.startswith(("grid_", "observed_", "full_"))]
    require("grid_0" in names, "No primary control channel")
    order = {k: np.sort([w[k] for w in ref]) for k in names}
    require(all(np.isfinite(v).all() for v in order.values()), "Incomplete reference population")
    pos = 0
    rows = []
    for group, length in enumerate(plan.segment_lengths):
        for seq in range(length):
            w = test[pos]
            pos += 1
            item = {k: v for k, v in w.items()
                    if k in {"index", "active", "max_absence"} or k.startswith("samples_")}
            for k, v in order.items():
                require(np.isfinite(w[k]), "Invalid eligible window")
                item[k] = int(np.searchsorted(v, w[k], side="right"))
            q = item["grid_0"] / len(ref)
            item.update(segment=group, position=seq, quantile=q,
                        command=plan.load_floor + plan.load_span * q)
            rows.append(item)
    return rows, len(ref)


def get_profile(grid, plan):
    """Compute the processed primary series without calling the raw-sample pipeline."""
    on, _ = plan.masks(grid)
    windows = []
    for w, region in plan.windows(on):
        if w["eligible"]:
            w["grid_0"] = np.median(grid[region, plan.pressure_columns[0]][on[region]])
        windows.append(w)
    return project(windows, plan)


def compare_prefix(rows, previous, *, atol=1e-12):
    """Compare a frozen, privately retained prefix to a new computation."""
    require(0 < len(previous) <= len(rows), "Invalid prefix length")
    for obtained, expected in zip(rows, previous):
        for k in ("index", "active", "position"):
            require(int(expected[k]) == obtained[k], "Window mismatch")
        for k in ("quantile", "command"):
            require(abs(float(expected[k]) - obtained[k]) <= atol, "Command mismatch")
    if len(previous) < len(rows):
        require(rows[len(previous)]["index"] > rows[len(previous) - 1]["index"],
                "Overlapping continuations")
