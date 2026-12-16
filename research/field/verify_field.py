"""Recompute rank agreement, empirical coverage and window feasibility in memory."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from itertools import groupby
from math import isclose, sqrt
from statistics import mean, median, stdev

if __package__:
    from .extend_profile import require
else:
    from extend_profile import require


def rank(x):
    ordered = sorted(x)
    return [(bisect_left(ordered, v) + 1 + bisect_right(ordered, v)) / 2 for v in x]


def rho(x, y):
    """Average ties. Return None for an empty or constant set of ranks."""
    a, b = rank(x), rank(y)
    m = (len(a) + 1) / 2
    scale = sqrt(sum((u - m) ** 2 for u in a) * sum((v - m) ** 2 for v in b))
    return sum((p - m) * (q - m) for p, q in zip(a, b)) / scale if scale else None


def delta(x):
    return [q - p for p, q in zip(x, x[1:])]


def col(rows, key):
    return [item[key] for item in rows]


def assess(rows, a, b, nref):
    x, y = col(rows, a), col(rows, b)
    changes = [(p, q) for p, q, g in zip(delta(x), delta(y), delta(col(rows, "index"))) if g == 1]
    return dict(n=len(rows), source=a, comparison=b, rho=rho(x, y),
                mae_pct_points=(mean(abs(p - q) for p, q in zip(x, y)) * 100 / nref if x else None),
                contiguous=len(changes), same=sum(p * q > 0 for p, q in changes),
                opposite=sum(p * q < 0 for p, q in changes), ties=sum(p * q == 0 for p, q in changes))


def distribution(rows, plan, load_factor, low, high):
    positions, command = col(rows, "index"), col(rows, "command")
    gap = delta(positions)
    changes = [abs(v) for v, step in zip(delta(command), gap) if step == 1]
    runs = [len(list(items)) for _, items in groupby(enumerate(positions), key=lambda x: x[1] - x[0])]
    return dict(n=len(rows), span_minutes=(positions[-1] - positions[0] + 1) * plan.period,
                skipped_minutes=sum((k - 1) * plan.period for k in gap),
                runs=runs, gaps=[(i, j, j - i - 1) for i, j in zip(positions, positions[1:]) if j > i + 1],
                max_absence=max(col(rows, "max_absence")), minimum=min(command),
                maximum=max(command), mean=mean(command), sd=stdev(command) if len(rows) > 1 else None,
                n_contiguous=len(changes), mean_change=mean(changes) if changes else None,
                both_floor=sum(v * load_factor <= plan.load_floor + 1e-12 for v in command),
                low=sum(v <= low + 1e-12 for v in command), high=sum(v >= high - 1e-12 for v in command))


def verify(result, plan):
    rows, windows, nref = result["rows"], result["windows"], result["reference_size"]
    require(all(x["eligible"] == (x["active"] >= plan.minimum_active) for x in windows),
            "Invalid active-minute count")
    for phase in (0, 1):
        indices = [w["index"] for w in windows if w["phase"] == phase]
        require(indices == list(range(len(indices))), "Window alignment failed")
    require(nref == sum(w["phase"] == 0 and w["eligible"] for w in windows) and nref > 0,
            "Reference count mismatch")
    targets = [w for w in windows if w["phase"] == 1 and w["eligible"]]
    require(len(targets) >= len(rows) == sum(plan.segment_lengths), "Segment lengths differ")
    labels = [(s, p) for s, n in enumerate(plan.segment_lengths) for p in range(n)]
    for row, window, label in zip(rows, targets, labels):
        require((row["segment"], row["position"]) == label, "Ordering error")
        require(all(row[k] == window[k] for k in ("index", "active")), "Wrong window")
        for k in range(len(plan.pressure_columns)):
            require(0 < row[f"samples_{k}"] <= row["active"], "Invalid coverage")
            require(all(0 <= row[f"{p}_{k}"] <= nref for p in ("grid", "observed", "full")),
                    "Out-of-range ordinal")
        q = row["grid_0"] / nref
        u = plan.load_floor + q * plan.load_span
        require(isclose(row["quantile"], q, rel_tol=0, abs_tol=1e-12)
                and isclose(row["command"], u, rel_tol=0, abs_tol=1e-12), "Projection mismatch")
    for i, e in enumerate(result["events"]):
        require(e["episode"] == i and e["total"] == e["offline"] + e["online"] + e["transition"],
                "Inconsistent episode counts")


def summarize(result, plan, *, support_column, support_minimum, prefix_length,
              job_minutes, load_factor, low, high):
    verify(result, plan)
    require(all(t > 0 for t in job_minutes) and low <= high and 0 < load_factor <= 1,
            "Invalid simulation limits")
    require(0 <= support_column < len(plan.pressure_columns) and support_minimum >= 0,
            "Invalid sample rule")
    require(0 <= prefix_length <= plan.segment_lengths[-1], "Invalid prefix length")
    nref = result["reference_size"]
    channels = range(len(plan.pressure_columns))
    pairs = [(f"{p}_0", f"{p}_{c}") for p in ("grid", "observed", "full") for c in channels if c]
    pairs += [("grid_0", f"observed_{c}") for c in channels]

    def compare(items):
        return [assess(items, p, q, nref) for p, q in pairs]

    segments = []
    for i in range(len(plan.segment_lengths)):
        rows = [v for v in result["rows"] if v["segment"] == i]
        selected = [v for v in rows if v[f"samples_{support_column}"] >= support_minimum]
        rates = {}
        for k in channels:
            obs = [r[f"samples_{k}"] * 100 / r["active"] for r in rows]
            rates[k] = (min(obs), median(obs), max(obs))
        segments.append(dict(distribution=distribution(rows, plan, load_factor, low, high),
                             agreement=compare(rows), sensitivity=compare(selected), coverage=rates))
    prefix = compare(rows[:prefix_length]) if prefix_length else []
    events = result["events"]
    timing = {}
    if events:
        for k in events[0]:
            if k.endswith(("_first", "_longest")):
                timing[k] = {t: sum(e[k] >= t for e in events) for t in job_minutes}
    return dict(segments=segments, prefix=prefix, timing=timing,
                offline_minutes=sum(e["offline"] for e in events),
                longest_direct=max(col(events, "longest_direct"), default=0))
