"""Private, caller-configured measurement aggregation. No output files or network I/O."""

from __future__ import annotations

import re
from zipfile import ZipFile
from xml.etree import ElementTree as ET

import numpy as np

if __package__:
    from .extend_profile import compare_prefix, get_profile, project, require
else:
    from extend_profile import compare_prefix, get_profile, project, require


def read_inline_workbook(path, sheet_map, convert_clock):
    """Load two inline-string columns per private sheet. Skip the header row.

    sheet_map maps neutral integer column indices to local sheet names. Use
    an external reader for spreadsheets that store numeric or shared cells.
    """
    pair = re.compile(
        rb'<t>([^<]+)</t></is></c><c r="B[0-9]+" t="inlineStr"><is><t>([^<]*)</t>'
    )
    block = {}
    with ZipFile(path) as archive:
        book = ET.fromstring(archive.read("xl/workbook.xml"))
        refs = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        links = {el.get("Id"): el.get("Target") for el in refs}
        sheets = {}
        for sheet in book.findall(".//{*}sheet"):
            ref = next(v for k, v in sheet.attrib.items() if k.endswith("}id"))
            sheets[sheet.get("name")] = links[ref]
        for index, label in sheet_map.items():
            require(label in sheets, "Missing worksheet")
            ref = sheets[label]
            xml = archive.read(ref[1:] if ref.startswith("/") else "xl/" + ref)
            samples = pair.findall(xml)
            require(samples and xml.count(b"<c ") == 2 * len(samples), "Unsupported worksheet")
            stamps = [t.decode("utf8") for t, _ in samples[1:]]
            values = np.asarray([v or b"nan" for _, v in samples[1:]], dtype=float)
            block[index] = (convert_clock(stamps), values)
    return block


def raw_monthly(blocks, n_minutes, plan):
    """Compute one median per observed channel-minute and retain independent vetoes."""
    limits = dict(plan.offline_below)
    required = sorted(set(limits) | set(plan.pressure_columns))
    cols = {c: k for k, c in enumerate(plan.pressure_columns)}
    off_cols = {c: k for k, c in enumerate(limits)}
    seen = np.zeros((n_minutes, len(limits)), dtype=bool)
    veto = np.zeros(n_minutes, dtype=bool)
    raw = np.full((n_minutes, len(cols)), np.nan)
    counts = dict.fromkeys(required, 0)
    for block in blocks:
        for c in required:
            require(c in block, "Incomplete raw channel map")
            ticks, values = block[c]
            ticks, values = np.asarray(ticks), np.asarray(values, dtype=float)
            require(ticks.ndim == 1 and values.shape == ticks.shape
                    and np.issubdtype(ticks.dtype, np.integer), "Invalid sample block")
            valid = (ticks >= 0) & (ticks < n_minutes) & np.isfinite(values)
            ix, val = ticks[valid], values[valid]
            counts[c] += len(ix)
            if not len(ix):
                continue
            if c in limits:
                seen[ix, off_cols[c]] = True
                veto[ix[val >= limits[c]]] = True
            if c in cols:
                order = np.lexsort((val, ix))
                x, y = ix[order], val[order]
                first = np.flatnonzero(np.r_[True, np.diff(x) != 0])
                end = np.r_[first[1:], len(x)]
                indices = x[first]
                k = cols[c]
                require(np.isnan(raw[indices, k]).all(), "Minute split across partitions")
                raw[indices, k] = (y[(first + end - 1) // 2] + y[(first + end) // 2]) / 2
    return raw, seen, veto, counts


def spans(flag, operating, allowance):
    """Join nearby runs only if the intervening gap contains no operation."""
    require(allowance >= 0, "Invalid gap allowance")
    cut = np.diff(np.r_[False, flag, False].astype(np.int8))
    seq = []
    for left, right in zip(np.flatnonzero(cut == 1), np.flatnonzero(cut == -1)):
        if (seq and left - seq[-1][1] <= allowance
                and not operating[seq[-1][1]:left].any()):
            seq[-1] = (seq[-1][0], right)
        else:
            seq.append((left, right))
    return seq


def shutdowns(off, on, seen, veto, episodes, allowances):
    """Audit externally supplied half-open intervals within the private register."""
    n = len(on)
    require(len(off) == len(seen) == len(veto) == n and not (off & on).any(), "Invalid masks")
    require(all(g > 0 and isinstance(g, int) for g in allowances), "Invalid allowances")
    covered = np.zeros(n, dtype=bool)
    events = []
    for i, (start, stop) in enumerate(episodes):
        require(0 <= start < stop <= n, "Out-of-range event")
        r = slice(start, stop)
        require(not covered[r].any(), "Event overlap")
        covered[r] = True
        down, up, blocked = off[r], on[r], veto[r]
        complete = seen[r].all(axis=1)
        direct = complete & ~blocked
        row = dict(episode=i, total=len(down), offline=int(down.sum()), online=int(up.sum()),
                   transition=int((~(down | up)).sum()), complete=int(complete.sum()),
                   direct=int(direct.sum()), vetoed=int((down & blocked).sum()),
                   longest_direct=max((int(j - k) for k, j in spans(direct, up, 0)), default=0))
        modes = [("strict", 0), ("veto", 0)] + [(f"bridge_{g}", g) for g in allowances]
        for mode, gap in modes:
            eligible = down & ~blocked if mode == "veto" else down
            pieces = spans(eligible, up, gap)
            first = pieces[0] if pieces else (0, 0)
            longest = max(pieces, key=lambda t: t[1] - t[0], default=(0, 0))
            for anchor, (a, b) in (("first", first), ("longest", longest)):
                require(not up[a:b].any(), "Online interval crossed")
                row[f"{mode}_{anchor}"] = int(eligible[a:b].sum())
                row[f"{mode}_{anchor}_excluded"] = int((~eligible[a:b]).sum())
        events.append(row)
    require(not (off & ~covered).any(), "Unregistered offline interval")
    return events


def window_stats(grid, raw, on, plan):
    """Retain only the temporary medians needed to form empirical ranks."""
    summaries = []
    for entry, region in plan.windows(on):
        if entry["eligible"]:
            mask = on[region]
            observed = raw[region][mask]
            missing = ~np.isfinite(raw[region]).any(axis=1)
            entry["max_absence"] = max((int(b - a) for a, b in spans(missing, ~missing, 0)),
                                       default=0)
            require(np.isfinite(observed).any(axis=0).all(),
                    "A qualified window lacks raw observations")
            for k, c in enumerate(plan.pressure_columns):
                entry[f"grid_{k}"] = np.median(grid[region, c][mask])
                entry[f"observed_{k}"] = np.nanmedian(observed[:, k])
                entry[f"full_{k}"] = np.nanmedian(raw[region, k])
                entry[f"samples_{k}"] = int(np.isfinite(observed[:, k]).sum())
        summaries.append(entry)
    return summaries


def derive(grid, blocks, plan, *, register_end, episodes, allowances, previous=None):
    """Return the local rank and audit structures without exporting measurements."""
    on, off = plan.masks(grid)
    require(0 <= register_end <= len(grid), "Invalid register bound")
    raw, seen, veto, counts = raw_monthly(blocks, len(grid), plan)
    events = shutdowns(off[:register_end], on[:register_end], seen[:register_end],
                       veto[:register_end], episodes, allowances)
    windows = window_stats(grid, raw, on, plan)
    profiles, nref = project(windows, plan)
    dense, n_dense = get_profile(grid, plan)
    require(nref == n_dense, "Inconsistent reference size")
    compare_prefix(profiles, dense)
    if previous is not None:
        compare_prefix(profiles, previous)
    return dict(rows=profiles, windows=[{k: w[k] for k in ("phase", "index", "active", "eligible")}
                                       for w in windows], events=events,
                reference_size=nref, counts=counts)
