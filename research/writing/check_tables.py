"""Verify manuscript Tables 5–8 from archived, cycle-level simulations.

Run python writing/check_tables.py from the archive root, or invoke this file
by its path from any directory. No files are changed unless --write is given.
Only Python, NumPy and pandas are needed. No simulation code is imported.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MANUSCRIPT = HERE / "aligned" / "aligned.md"
INDEX = HERE / "table_cells.csv"
CYCLES = "analysis_b/cycles.csv.gz"
PROFILES = {"S": "Synthetic commands", "H": "Field-derived profile F1"}
ARMS = {
    "A": "Periodic", "B": "Corrective", "D": "Reliability, Shi et al. [9]",
    "E": "Grouping, Yang et al. [10]", "C": "Default fixed weights",
    "K": "Tuned fixed weights", "Q": "PPO weights", "G": "Adaptive weights",
}
WEIGHTS = {"C": "Default fixed", "K": "Tuned fixed", "Q": "PPO network", "G": "Adaptive"}
REFS = {
    "D": (9, "Shi", "10.1016/j.ress.2020.107042"),
    "E": (10, "Yang", "10.1016/j.ress.2024.110426"),
}
CHARGES = (0.3625, 0.7250, 1.0875, 1.4500)
METRICS = ["cost", "planned_h", "standby_h", "trips"]
STRATA = {"independent": 30, "coupled": 45, "sensor_bias": 30, "corrupted_unknown": 15}
LOSS_CUT = 0.5554141678056632
DRAWS = 20_000
RNG_SEED = 37174201
DASH = "—"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(file):
    return pd.read_csv(ROOT / file, float_precision="round_trip")


def close(x, y, where):
    require(np.allclose(x, y, rtol=0, atol=1e-8), f"Inconsistent {where}")


def rounded(x, digits):
    """Round the unrounded statistic once, including exact decimal ties."""
    number = Decimal(str(x)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return format(number, "f").replace("-", "−")


@dataclass(frozen=True)
class Cell:
    display: str
    statistic: str
    raw: str = ""
    decimals: str = ""
    cycles: int | str = ""
    selector: str = ""
    inputs: str = ""


def numeric(values, digits, statistic, n, selector, files, pattern="{}"):
    values = np.atleast_1d(values)
    require(np.isfinite(values).all(), f"Nonfinite {statistic}: {selector}")
    if digits == 0:
        require(np.equal(values, np.rint(values)).all(), f"Fractional count: {selector}")
    display = pattern.format(*(rounded(x, digits) for x in values))
    raw = " | ".join(format(float(x), ".12g") for x in values)
    return Cell(display, statistic, raw, str(digits), n, selector, files)


def parse(text, t):
    """Read a single captioned pipe table. Ignore only column-edge padding."""
    blocks = re.split(r"\n[ \t]*\n", text.strip())
    matches = [i for i, s in enumerate(blocks) if s.startswith(f"Table {t}. ")]
    require(len(matches) == 1, f"Expected exactly one caption for Table {t}")
    i = matches[0]
    lines = blocks[i + 1].splitlines()
    require(len(lines) >= 3 and all(x.startswith("|") and x.endswith("|") for x in lines),
            f"Malformed Table {t}")
    grid = [[c.strip() for c in line[1:-1].split("|")] for line in lines]
    require(all(len(row) == len(grid[0]) for row in grid), f"Uneven Table {t} rows")
    require(all(re.fullmatch(r":?-{2,}:?", v) for v in grid.pop(1)), f"Table {t} separator")
    note = blocks[i + 2]
    require(note.startswith("Note."), f"Table {t} lacks its note")
    if t == 5:
        require(re.findall(r"\b\d\.\d{4}\b", note) == [f"{v:.4f}" for v in CHARGES],
                "Table 5 setup charge mapping or precision changed")
        for ref, author, doi in REFS.values():
            entries = [x for x in blocks if x.startswith(f"[{ref}] ")]
            require(len(entries) == 1 and entries[0].startswith(f"[{ref}] {author} ")
                    and entries[0].rstrip(".").endswith("https://doi.org/" + doi),
                    f"Reference [{ref}] must resolve to {author}, {doi}")
    return grid


class Audit:
    def __init__(self, text):
        self.tables = {t: parse(text, t) for t in range(5, 9)}
        self.next_row = Counter()
        self.records = []
        self.errors = []

    def row(self, t, profile, kind, cells):
        row = self.next_row[t]
        self.next_row[t] += 1
        grid = self.tables[t]
        require(row < len(grid) and len(grid[row]) == len(cells),
                f"Table {t} row {row + 1} has missing or extra cells")
        for col, cell in enumerate(cells):
            actual = grid[row][col]
            if actual != cell.display:
                self.errors.append(
                    f"Table {t} R{row + 1}C{col + 1} ({profile}, {cells[0].display}, "
                    f"{grid[0][col]}): found {actual!r}, expected {cell.display!r}"
                )
            self.records.append(dict(
                table=t, row=row + 1, column=col + 1,
                profile="F1" if profile == "H" else profile, kind=kind,
                row_label=cells[0].display, column_label=grid[0][col],
                display=cell.display, statistic=cell.statistic, estimate=cell.raw,
                decimals=cell.decimals, cycles=cell.cycles, selection=cell.selector,
                sources=cell.inputs,
            ))

    def header(self, t, labels):
        self.row(t, "", "header", [Cell(label, "column label") for label in labels])

    def panel(self, t, profile, n, source):
        label = PROFILES[profile]
        if t == 7:
            label += f" ({n} eligible starts)"
        first = Cell(label, "profile and sample", cycles=n, selector=profile, inputs=source)
        self.row(t, profile, "panel", [first] + [Cell("", "panel padding")] *
                 (len(self.tables[t][0]) - 1))

    def finish(self):
        for t, grid in self.tables.items():
            require(self.next_row[t] == len(grid), f"Table {t} contains unexpected rows")
        require(not self.errors, "\n".join(self.errors))
        self.records.sort(key=lambda r: (r["table"], r["row"], r["column"]))


def main_comparison(audit):
    x = read(CYCLES)
    x = x.loc[(x.budget_max == 16) & (x.stride == 1) & x.profile.isin(PROFILES)
              & x.arm.isin(ARMS) & x.setup.isin(CHARGES)]
    require((x.budget_overrun_attempts == 0).all(), "Budget limit violated in the main comparison")
    require(len(x) == 58 * 240, "Main comparison must contain 58 tested settings")
    close(x.econ_cost, x.cost, "cycle costs")
    close(x.econ_cost, x.direct_cost + x.downtime_cost + x.derate_cost + x.op_degrad_cost
          + x.interlock_cost, "component charges")
    close(x.hardware_interlock_trips, x.trip, "hardware trip counts")
    close(x.planned_outage_hours + x.forced_standby_hours, x.hours, "offline time")
    close(x.in_service_steps * 72 + x.hours, 48 * 72, "cycle duration")
    by_arm = x.groupby(["profile", "arm", "setup"])
    seeds = x[["seed", "block", "scenario"]].drop_duplicates()
    require(len(seeds) == seeds.seed.nunique() == 240, "Main sample identity mismatch")
    sizes = seeds.groupby(["block", "scenario"]).size()
    require(seeds.block.nunique() == 12 and len(sizes) == 48 and sizes.eq(5).all() and set(seeds.scenario) == set(STRATA),
            "Expected five seeds per scenario in each of twelve blocks")
    audit.header(5, ["Policy", *(f"{i}%" for i in (25, 50, 75, 100)), "Offline (h)", "Trips"])
    audit.header(6, ["Weights", "Mean ± SD", "Joint / all", "Planned (h)", "Standby (h)",
                     "Total (h)", "Cuts"])
    for p in PROFILES:
        for t in (5, 6):
            audit.panel(t, p, 240, CYCLES)
        for arm, name in ARMS.items():
            citation = ""
            if arm in REFS:
                number, _, doi = REFS[arm]
                citation = f" [{number}] https://doi.org/{doi}"
            row = [Cell(name, "policy" + citation, selector=arm, inputs=CYCLES)]
            for fee in CHARGES:
                key = (p, arm, fee)
                selection = f"profile={p}, arm={arm}, setup={fee:.4f}, budget=16, stride=1"
                if arm == "Q" and fee != CHARGES[-1]:
                    require(key not in by_arm.groups, f"Unexpected tested setting: {selection}")
                    row.append(Cell(DASH, "untested", cycles=0, selector=selection, inputs=CYCLES))
                    continue
                g = by_arm.get_group(key)
                require(len(g) == g.seed.nunique() == 240, f"Incomplete group: {selection}")
                row.append(numeric(g.econ_cost.mean(), 2, "mean(econ_cost)", 240,
                                   selection, CYCLES))
            # Only the last fee supplies the operational outcomes for both tables.
            def value(v, digits, stat, pattern="{}"):
                return numeric(v, digits, stat, len(g), selection, CYCLES, pattern)

            total = g.planned_outage_hours + g.forced_standby_hours
            row += [value(total.mean(), 1, "mean(planned + standby hours)"),
                    value(g.hardware_interlock_trips.sum(), 0, "sum(hardware_interlock_trips)")]
            audit.row(5, p, "policy", row)
            if arm in WEIGHTS:
                audit.row(6, p, "policy", [
                    Cell(WEIGHTS[arm], "weight setting", selector=arm, inputs=CYCLES),
                    value([g.econ_cost.mean(), g.econ_cost.std(ddof=1)], 2,
                          "mean(econ_cost) | sample SD(econ_cost)", "{} ± {}"),
                    value([g.grouped_outage_starts.sum(), g.planned_outage_starts.sum()], 0,
                          "sum(grouped_outage_starts) | sum(planned_outage_starts)", "{} / {}"),
                    value(g.planned_outage_hours.mean(), 1, "mean(planned_outage_hours)"),
                    value(g.forced_standby_hours.mean(), 1, "mean(forced_standby_hours)"),
                    value(total.mean(), 1, "mean(planned + standby hours)"),
                    value(g.derate_batches.mean(), 2, "mean(derate_batches)"),
                ])
    return set(seeds.seed)

def design(folder, base):
    d = read(f"{folder}/design.csv").sort_values(["block", "i"]).reset_index(drop=True)
    require(len(d) == d.seed.nunique() == 720, f"Bad sample size in {folder}")
    require(set(d.block) == set(range(1, 7)), f"Bad block IDs in {folder}")
    for _, block in d.groupby("block"):
        require(block.stratum.value_counts().to_dict() == STRATA and
                block.i.tolist() == list(range(120)), f"Bad block composition in {folder}")
    require((d.seed == base + 100000 * (d.block - 1) + 31 * d.i + 7).all(),
            f"Unexpected seed allocation in {folder}")
    return d


def cohort(folder, d):
    """Return eligibility, the two component tests, and four aligned cycle frames."""
    path = f"{folder}/arm_records.csv"
    decision = f"{folder}/decision_records.csv"
    rows = read(path)
    info = read(decision).set_index("seed", verify_integrity=True)
    require(set(info.index) == set(d.seed) == set(rows.seed), f"Seed mismatch in {folder}")
    info = info.loc[d.seed]
    keys = ["seed", "block", "i", "stratum"]
    labels = d[keys].reset_index(drop=True)
    pd.testing.assert_frame_equal(info.reset_index()[keys], labels, check_dtype=False)
    require(len(rows[keys].drop_duplicates().merge(labels, how="outer")) == len(d),
            f"Sample labels differ in {folder}")
    eligible = info.eligible.eq(1)
    valid_ids = set(info.index[eligible])
    require(rows.eligible.eq(rows.seed.isin(valid_ids).astype(int)).all(),
            f"Eligibility mismatch in {folder}")
    require(set(rows.arm) == {"G", "L", "D"} and rows.native.isin([0, 1]).all(),
            f"Unknown continuation in {folder}")
    require(rows.groupby("seed").native.sum().eq(1).all(), f"Missing native decision in {folder}")
    close(rows.planned_h + rows.standby_h, rows.downtime_h, f"{folder} downtime")
    close(rows.cost, rows.net_cost + rows.charge, f"{folder} costs")
    require(np.isfinite(rows[METRICS]).all().all(), f"Missing cycle outcomes in {folder}")
    frames = {}
    for arm in ("G", "L", "D", "native"):
        selected = rows.native.eq(1) if arm == "native" else rows.arm.eq(arm)
        f = rows.loc[selected].set_index("seed", verify_integrity=True)
        expected = valid_ids if arm in ("L", "D") else set(d.seed)
        require(set(f.index) == expected, f"Missing or extra {arm} seeds in {folder}")
        frames[arm] = f[METRICS].astype(float).reindex(d.seed)

    # G is the unchanged full cycle for ineligible starts. D and L exist only
    # when an opportunity occurs. Never treat G as a joint job outside eligibility.
    used_d = eligible & info.Natural.eq(1)
    close(frames["native"], frames["G"].where(~used_d, frames["D"], axis=0),
          f"{folder} native branch")
    remaining = 46 - info.s
    rh = info[["d1", "d2"]].max(axis=1)
    close(remaining[eligible], info.N[eligible], f"{folder} remaining time")
    close(rh[eligible], info.RH[eligible], f"{folder} reheater loss")
    return frames, eligible, remaining.lt(25), rh.gt(LOSS_CUT), path + " | " + decision


def development(audit):
    d = design("replay_clean", 33170000)
    audit.header(7, ["Initial work and access to funds", "Planned (h)", "Standby (h)",
                     "Total (h)", "Cost"])
    labels = {"G": "Joint cleaning", "L": "LP alone, funds withheld",
              "D": "LP alone, funds available", "native": "Adaptive selection"}
    for p, folder in (("S", "adaptive"), ("H", "adaptiveH")):
        f, valid, _, _, inputs = cohort("replay_clean/" + folder, d)
        n = int(valid.sum())
        audit.panel(7, p, n, inputs)
        for arm, name in labels.items():
            select = "eligible=1, " + ("native=1" if arm == "native" else "arm=" + arm)
            x = f[arm].loc[valid]
            series = [x.planned_h, x.standby_h, x.planned_h + x.standby_h, x.cost]
            names = ["planned_h", "standby_h", "planned_h + standby_h", "cost"]
            costs = [numeric(v.mean(), 2, f"mean({var})", n, select, inputs)
                     for var, v in zip(names, series)]
            audit.row(7, p, "continuation",
                      [Cell(name, "initial action", cycles=n, selector=select, inputs=inputs),
                       *costs])
    return set(d.seed)


def bootstrap(d, differences):
    """Use the same paired seed draws for all eight contrasts.

    The design's block and scenario order fixes the stream of multinomial
    counts. Each stratum is worked on separately to limit memory usage.
    """
    rng = np.random.default_rng(RNG_SEED)
    values = np.zeros((DRAWS, differences.shape[1]))
    for _, group in d.groupby(["block", "stratum"], sort=True):
        n = len(group)
        samples = rng.multinomial(n, np.full(n, 1.0 / n), size=DRAWS)
        values += np.einsum("ij,jk->ik", samples, differences[group.index])
    return np.quantile(values / len(d), [0.025, 0.975], axis=0, method="linear")


def validation(audit):
    d = design("holdout", 37170000)
    for name in ("factorial", "holdout_fixed"):
        pd.testing.assert_frame_equal(d, design(name, 37170000))
    for name in ("holdout", "factorial"):
        rules = json.loads((ROOT / name / "fixed_rules.json").read_text("utf-8"))
        require(rules["Reheater"]["cut"] == LOSS_CUT and rules["Time"]["cut"] == -24.5,
                f"Changed thresholds in {name}")
    control = "holdout_fixed/cycle.csv"
    fixed = read(control)
    require(len(fixed) == 1440 and set(fixed.arm) == {"K"}, "Bad fixed-weight records")
    labels = ["Original adaptive", "Tuned fixed", "Fixed, both conditions", "Always join",
              "Always defer", "Time only", "RH loss only", "Either condition", "Both conditions"]
    selectors = ["native=1", "independent fixed control", "tuned: short AND high",
                 "all eligible", "no eligible joins", "short", "high", "short OR high",
                 "short AND high"]
    results = []
    adaptive_inputs, tuned_inputs = [], []
    for p, suffix in (("S", ""), ("H", "H")):
        af, eligible, short, high, afile = cohort("holdout/adaptive" + suffix, d)
        kf, valid_k, short_k, high_k, kfile = cohort("factorial/tuned" + suffix, d)
        adaptive_inputs.append(afile)
        tuned_inputs.append(kfile)
        independent = fixed.loc[fixed.profile == p].set_index("seed", verify_integrity=True)
        require(set(independent.index) == set(d.seed), f"Bad fixed-weight seeds in {p}")
        independent = independent.loc[d.seed, METRICS]
        close(independent, kf["native"], f"{p} tuned control against factorial run")

        def choose(f, valid, join):
            defer = valid & np.logical_not(join)
            return f["G"].where(~defer, f["D"], axis=0)

        scenarios = [
            af["native"], independent, choose(kf, valid_k, short_k & high_k),
            af["G"], choose(af, eligible, False), choose(af, eligible, short),
            choose(af, eligible, high), choose(af, eligible, short | high),
            choose(af, eligible, short & high),
        ]
        results.append(np.stack([z.to_numpy(dtype=float) for z in scenarios]))

    # Axes: load profile, policy, seed, metric. One seed is one resampling unit.
    values = np.stack(results)
    require(values.shape == (2, 9, 720, 4) and np.isfinite(values).all(), "Bad validation cells")
    costs = values[:, :, :, 0].mean(axis=0)
    difference = (costs[:-1] - costs[-1]).T
    lo, hi = bootstrap(d, difference)
    a_files = " | ".join(adaptive_inputs)
    k_files = " | ".join(tuned_inputs)
    audit.header(8, ["Policy", "Cost", "Difference (95% CI)", "Planned (h)", "Standby (h)", "Trips"])
    for j, name in enumerate(labels):
        source = {1: control, 2: k_files}.get(j, a_files)
        selector = selectors[j] + ", all 720 S/F1 pairs"
        x = values[:, j]
        if j < len(labels) - 1:
            files = list(dict.fromkeys((source + " | " + a_files).split(" | ")))
            files.append("holdout/design.csv")
            contrast = numeric([difference[:, j].mean(), lo[j], hi[j]], 2,
                               "mean paired cost difference | 2.5% | 97.5%", 1440,
                               selector + " minus Both conditions", " | ".join(files),
                               "{} ({}, {})")
        else:
            contrast = Cell(DASH, "reference policy", cycles=1440, selector=selector, inputs=source)
        audit.row(8, "S+F1", "validation", [
            Cell(name, "policy", cycles=1440, selector=selector, inputs=source),
            numeric(x[:, :, 0].mean(), 2, "mean(cost)", 1440, selector, source),
            contrast,
            numeric(x[:, :, 1].mean(), 2, "mean(planned_h)", 1440, selector, source),
            numeric(x[:, :, 2].mean(), 2, "mean(standby_h)", 1440, selector, source),
            numeric(x[:, :, 3].sum(), 0, "sum(trips)", 1440, selector, source),
        ])
    return set(d.seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true",
                        help="replace table_cells.csv only after the manuscript checks pass")
    args = parser.parse_args()
    audit = Audit(MANUSCRIPT.read_text("utf-8-sig"))
    main_ids = main_comparison(audit)
    development_ids = development(audit)
    validation_ids = validation(audit)
    require(len(main_ids | development_ids | validation_ids) == 240 + 720 + 720,
            "Seed overlap across main, development and validation samples")
    audit.finish()
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(audit.records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(audit.records)
    expected = buffer.getvalue()
    if args.write:
        INDEX.write_text(expected, encoding="utf-8-sig", newline="")
        print("Wrote writing/table_cells.csv")
    else:
        stored = INDEX.read_text(encoding="utf-8-sig")
        if stored != expected:
            prior = list(csv.DictReader(io.StringIO(stored)))
            for row, saved in zip(audit.records, prior):
                bad = [k for k, v in row.items() if str(v) != saved.get(k)]
                if bad:
                    raise ValueError(f"Index mismatch at Table {row['table']} R{row['row']}"
                                     f"C{row['column']}, fields: {', '.join(bad)}")
            raise ValueError("Index header, formatting or record count differs from the verified index")
    for t, grid in audit.tables.items():
        print(f"Table {t}: {len(grid)} rows x {len(grid[0])} columns verified")
    print(f"PASS: {len(audit.records)} cells, references [9] and [10], "
          f"eight paired intervals ({DRAWS:,} resamples), and table_cells.csv.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, AssertionError) as exc:
        sys.exit(f"Tables 5–8 verification failed: {exc}")
