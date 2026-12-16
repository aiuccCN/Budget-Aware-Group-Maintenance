"""Recalculate the synthetic policy comparisons and replay selected histories."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

sys.dont_write_bytecode = True
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
T = 48
THRESHOLD = 0.5554141678056632
SETTINGS = {
    "development_fixed": (33170000, 421),
    "development": (33170000, 673),
    "validation": (37170000, 671),
    "validation_tuned": (37170000, 660),
}
LABELS = {
    "A": "Periodic",
    "B": "Corrective",
    "C": "Default fixed weights",
    "D": "Reliability rule",
    "E": "Lifetime grouping",
    "F": "Preset fixed weights",
    "K": "Tuned fixed weights",
    "Q": "Frozen neural weights",
    "G": "Adaptive weights",
    "I": "Interpolation",
    "N": "No load reduction",
    "U": "No grouping",
    "T": "Only terminal weights",
    "W": "Only expenditure weight",
    "V": "No recovery variance increment",
    "J": "Restricted actions",
    "O": "Earlier observation timing and stress",
    "X": "Earlier stress",
    "Y": "Earlier observation timing",
    "Z": "Updated observation timing and stress",
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def close(a, b, tol=1.0e-7):
    np.testing.assert_allclose(
        np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=0, atol=tol, equal_nan=False
    )


def read(path):
    return pd.read_csv(DATA / path, float_precision="round_trip")


@lru_cache(None)
def request(seed):
    """First 48 requested loads, before any derating or maintenance."""
    rng = np.random.default_rng(int(seed))
    phase1, phase2 = rng.uniform(0.0, 2.0 * np.pi, 2)
    t = np.arange(T + 7, dtype=float)
    raw = (
        1.145
        + 0.042 * np.sin(2 * np.pi * t / 6 + phase1)
        + 0.022 * np.sin(2 * np.pi * t / 24 + phase2)
        + rng.normal(0.0, 0.008, len(t))
    )
    return np.clip(raw, 1.08, 1.21)[:T]


def energy(df, column="scheduled_load_h"):
    expected = {s: 72 * request(s).sum() for s in df.seed.unique()}
    close(df.seed.map(expected), df[column])


def verify_assets():
    lines = (HERE / "SHA256SUMS").read_text(encoding="utf8").splitlines()
    for line in lines:
        digest, relative = line.split("  ", 1)
        file = (HERE / relative).resolve()
        require(HERE in file.parents and file.is_file(), f"Missing {relative}")
        require(
            hashlib.sha256(file.read_bytes()).hexdigest() == digest,
            f"Checksum mismatch for {relative}",
        )
    print(f"Verified {len(lines)} local data files.")


def tuning():
    train = read("tuning/train_cycles.csv")
    validation = read("tuning/validation_cycles.csv")
    for data in (train, validation):
        require(data.profile.eq("S").all(), "Unexpected input")
        require(not data.duplicated(["seed", "candidate"]).any(), "Repeated tuning row")
        require(
            data.seed.nunique() == 40 and data.groupby("candidate").size().eq(40).all(),
            "Incomplete weight grid",
        )
        energy(data)
        close(data.cost, data.econ_cost)
        close(
            data.cost,
            data.direct_cost
            + data.interlock_cost
            + data.downtime_cost
            + data.derate_cost
            + data.op_degrad_cost,
        )
    require(not set(train.seed) & set(validation.seed), "Tuning and validation overlap")
    score = (
        train.groupby(["candidate", "price", "w1", "w2", "w3", "w4"])
        .cost.mean()
        .rename("training_cost")
        .reset_index()
    )
    score["validation_cost"] = score.candidate.map(validation.groupby("candidate").cost.mean())
    score = score.sort_values(["training_cost", "candidate"], ignore_index=True)
    require(
        len(score) == 42 and int(score.loc[0, "candidate"]) == 23, "Selected configuration changed"
    )
    close(score.iloc[0][["price", "w1", "w2", "w3", "w4"]], [3.0, 10.0, 10.0, 11.0, 12.0])
    print(
        "Weight selection on 40 synthetic training histories. Two settings were checked on 40 additional histories."
    )
    print(score[score.validation_cost.notna()].round(5).to_string(index=False))
    return set(train.seed) | set(validation.seed)


def check_panel_periods(df):
    """Check all 48 entries of every panel ledger against the matching cycle."""
    lookup = {(r.seed, r.study, r.arm, r.setup, r.budget_max, r.stride): r for r in df.itertuples()}
    require(len(lookup) == len(df), "Repeated panel keys")
    with gzip.open(DATA / "panel/periods.jsonl.gz", "rt", encoding="utf8") as stream:
        for line in stream:
            rec = json.loads(line)
            seed = rec["seed"]
            row = lookup.pop(
                tuple(rec[k] for k in ["seed", "study", "arm", "setup", "budget_max", "stride"])
            )
            require(rec["profile"] == "S" and rec["scenario"] == row.scenario, "Panel label mismatch")
            trace, ledger, windows = rec["trace"], rec["ledger"], rec["observed_mw"]
            require(len(trace) == len(ledger) == len(windows) == T, "Incomplete cycle")
            funds = row.budget_max
            loads = request(seed)
            online = excursions = 0
            for t, (step, costs, w) in enumerate(zip(trace, ledger, windows)):
                index, mode, rh, lp, sensor, mw, cost, balance, exc, active = step
                require(index == t and not (rh == 1 and lp >= 2), "Incompatible job or step")
                price = (
                    (0, 0.85, 4.2, 8.8)[rh]
                    + (0, 0, 5.6, 11.2)[lp]
                    + 0.35 * sensor
                    + row.setup * (mode == "planned_outage_start")
                )
                funds -= price
                require(
                    abs(price - costs[0]) < 1.0e-6
                    and abs(funds - balance) < 0.0001
                    and abs(cost - sum(costs)) < 1.0e-6,
                    "Ledger mismatch",
                )
                if active:
                    require(
                        any(
                            abs(max(1.08, loads[t] * factor) - mw) < 1.0e-6
                            for factor in (1.0, 0.95, 0.9)
                        ),
                        "Synthetic input mismatch",
                    )
                    online += 1
                    excursions += exc
                if t and row.arm not in ("O", "Y"):
                    require(
                        (w is not None) == (trace[t - 1][1] == "in_service" and t % row.stride == 0),
                        "Observation timing changed",
                    )
                    if w is not None:
                        require(abs(w - trace[t - 1][5]) < 1.0e-6, "Observation load changed")
            require(online == row.in_service_steps and excursions == row.exc, "Exposure mismatch")
            expected = [
                row.direct_cost,
                row.interlock_cost,
                row.downtime_cost,
                row.derate_cost,
                row.op_degrad_cost,
            ]
            require(
                all(
                    abs(sum(values) - total) < 1.0e-6 for values, total in zip(zip(*ledger), expected)
                ),
                "Cost component differs",
            )
    require(not lookup, "Missing panel ledgers")
    print(f"Verified {len(df):,} panel cycles and {len(df)*T:,} period ledgers.")


def panel(full):
    x = read("panel/cycles.csv.gz")
    require(len(x) == 14240 and x.profile.eq("S").all(), "Panel scope changed")
    base = np.where(x.study == "diagnostics", 32901000, 32131000)
    close(x.seed, base + 10000 * x.block + 31 * x["index"] + 7)
    energy(x)
    close(
        x.cost, x.direct_cost + x.downtime_cost + x.derate_cost + x.op_degrad_cost + x.interlock_cost
    )
    close(x.direct_cost + x.budget_rem_end, x.budget_max)
    close(x.hours, x.planned_outage_hours + x.forced_standby_hours)
    require(
        (x.budget_rem_end >= -1e-7).all() and x.budget_overrun_attempts.eq(0).all(),
        "Infeasible balance",
    )
    if full:
        check_panel_periods(x)
    core = x[(x.setup == 1.45) & (x.budget_max == 16) & (x.stride == 1) & (x.study != "diagnostics")]
    wide = core.pivot(index="seed", columns="arm", values="cost")
    require(wide.shape == (240, 16) and not wide.isna().any().any(), "Reference panel incomplete")
    close(wide.F, wide.K)
    stats = core.groupby("arm").agg(
        n=("seed", "size"),
        cost=("cost", "mean"),
        sd=("cost", "std"),
        hours=("hours", "mean"),
        excursions=("exc", "sum"),
    )
    stats["minus_adaptive"] = wide.sub(wide.G, axis=0).mean()
    stats.index = stats.index.map(LABELS)
    print("\nPolicy panel. Setup 1.45, budget 16, monitoring every period.")
    print(stats.round(4).to_string())
    print("\nSetup charge sensitivity, same 240 seeds per cell. Mean cycle cost.")
    fees = x[
        (x.budget_max == 16)
        & (x.stride == 1)
        & x.arm.isin(list("ABCDEGK"))
        & x.setup.isin([0.3625, 0.725, 1.0875, 1.45])
    ]
    require(
        fees.groupby(["setup", "arm"]).size().eq(240).all() and len(fees) == 4 * 7 * 240,
        "Incomplete charge grid",
    )
    print(
        fees.pivot_table(index="arm", columns="setup", values="cost")
        .rename(index=LABELS)
        .round(4)
        .to_string()
    )
    return set(x.seed)


def check_periods(name, dec, arms):
    records = read(name + "/executed_periods.csv.gz").sort_values(["seed", "arm", "t"])
    index = ["seed", "arm"]
    table = arms.set_index(index).sort_index()
    require(len(records) == T * len(table), "Period count mismatch")
    require(np.array_equal(records.t.to_numpy(), np.tile(np.arange(T), len(table))), "Missing period")
    totals = records.groupby(index).agg(
        cost=("period_cost", "sum"),
        balance=("ledger_after", "last"),
        charge=("penalty", "sum"),
        active=("active_h", "sum"),
    )
    require(totals.index.equals(table.index), "Wrong trajectories")
    close(totals.cost, table.cost)
    close(totals.charge, table.charge)
    close(totals.balance, 16 - table.direct)
    close(totals.active, T * 72 - table.downtime_h)
    cmd = np.stack([request(s) for s in table.index.get_level_values("seed")]).ravel()
    active = records.active_h.to_numpy() > 0
    require(
        np.isclose(
            records.effective_mw.to_numpy()[active, None],
            np.maximum(1.08, cmd[active, None] * [1.0, 0.95, 0.90]),
            rtol=0,
            atol=1e-8,
        )
        .any(axis=1)
        .all(),
        "Effective load mismatch",
    )
    # The temporary hold changes planning funds only after the first action.
    s = records.seed.map(dec.s)
    bal = records.groupby(index).ledger_after.shift(1, fill_value=16.0)
    hold = (records.arm == "L") & (records.t > s)
    close(records.planner_balance, bal - 4.2 * hold)
    require((records.ledger_after >= -1.0e-7).all(), "Overspent")
    on_start = records[(records.t == s) & records.seed.map(dec.eligible).eq(1)]
    require(
        on_start.lp.eq(2).all() and len(on_start) == 3 * int(dec.eligible.sum()), "Invalid LP action"
    )
    close(on_start.rh, 2 * (on_start.arm == "G"))
    close(on_start.ledger_after, on_start.seed.map(dec.B) - 7.05 - 4.20 * (on_start.arm == "G"))
    planned = records["mode"].str.startswith("planned_outage")
    close(72 * planned.groupby([records.seed, records.arm]).sum(), table.planned_h)
    close(
        (active & records.online_margin.lt(0)).groupby([records.seed, records.arm]).sum(),
        table.online_exc,
    )
    print(f"Verified {name}: {len(arms):,} cycles and {len(records):,} period records.")


def strategies(name, full):
    offset, n = SETTINGS[name]
    dec = read(name + "/decision_records.csv").set_index("seed")
    arms = read(name + "/arm_records.csv")
    require(
        len(dec) == 720 and dec.index.is_unique and len(arms) == 720 + 2 * n,
        "Incomplete matched design",
    )
    close(dec.index, offset + 100000 * (dec.block - 1) + 31 * dec.i + 7)
    eligible = dec.eligible.eq(1)
    require(int(eligible.sum()) == n, "Eligibility mismatch")
    close(dec.loc[eligible, "N"], 46 - dec.loc[eligible, "s"])
    close(dec.loc[eligible, "RH"], dec.loc[eligible, ["d1", "d2"]].max(axis=1))
    require(
        (
            (dec.loc[eligible, "B"] >= 14.10 - 1.0e-8) & (dec.loc[eligible, "B"] < 18.30 - 1.0e-8)
        ).all(),
        "Balance outside screen",
    )
    close(
        arms.cost,
        arms.direct + arms.downtime_cost + arms.derate_cost + arms.degradation_cost + arms.charge,
    )
    close(arms.net_cost, arms.cost - arms.charge)
    close(arms.downtime_h, arms.planned_h + arms.standby_h)
    require(
        arms.overruns.eq(0).all() and not arms.duplicated(["arm", "seed"]).any(), "Invalid branch"
    )
    if full:
        check_periods(name, dec, arms)
    take = [
        "cost",
        "downtime_h",
        "planned_h",
        "standby_h",
        "net_cost",
        "charge",
        "online_exc",
        "online_periods",
    ]

    def path(code):
        return arms.loc[arms.arm == code].set_index("seed")[take].reindex(dec.index)

    j, a, w = map(path, "GDL")
    require(
        j.cost.notna().all() and a.cost.notna().equals(eligible) and w.cost.notna().equals(eligible),
        "Branch coverage mismatch",
    )

    def choose(join):
        out = j.copy()
        defer = eligible & ~join
        out.loc[defer] = a.loc[defer]
        return out

    time = dec.N < 25
    loss = dec[["d1", "d2"]].max(axis=1) > THRESHOLD
    natural = choose(dec.Natural.eq(0))
    close(natural, arms[arms.native == 1].set_index("seed")[take].reindex(dec.index))
    policies = {
        "Native": natural,
        "Joint": j,
        "LP": choose(~eligible),
        "Time": choose(time),
        "Reheater": choose(loss),
        "Either": choose(time | loss),
        "Margin": choose(dec.M < 0.3903647077836985),
        "Combined": choose(time & loss),
    }
    # Eligible cases only. Positive terms are cost savings at the indicated comparison.
    decomposition = pd.DataFrame(
        {
            "Immediate W-J": w.cost - j.cost,
            "Retaining W-A": w.cost - a.cost,
            "Net A-J": a.cost - j.cost,
        }
    ).loc[eligible]
    close(decomposition.iloc[:, 0] - decomposition.iloc[:, 1], decomposition.iloc[:, 2])
    print(
        f"{name}  {n}/720 eligible   "
        + ", ".join(f"{k} {v:.4f}" for k, v in decomposition.mean().items())
    )
    return dec, policies


def bootstrap(design, changes):
    rng = np.random.default_rng(37174201)
    out = np.zeros((20000, changes.shape[1]), dtype=float)
    for _, idx in sorted(design.groupby(["block", "stratum"]).indices.items()):
        m = len(idx)
        counts = rng.multinomial(m, np.full(m, 1.0 / m), len(out))
        out += counts @ changes[idx]
    return np.quantile(out / len(design), [0.025, 0.975], axis=0)


def validation(full):
    results = {name: strategies(name, full) for name in SETTINGS}
    d, policies = results["validation"]
    dt, tuned = results["validation_tuned"]
    fixed = read("validation_tuned/fixed.csv")
    energy(fixed, "requested_mwh")
    require(fixed.profile.eq("S").all() and dt.index.equals(d.index), "Mismatched validation")
    check = fixed.set_index("seed").reindex(d.index)
    close(check.cost, tuned["Native"].cost)
    close(check.hours, tuned["Native"].downtime_h)
    policies["Tuned fixed"] = tuned["Native"]
    policies["Tuned + combined"] = tuned["Combined"]
    names = list(policies)
    diffs = np.column_stack(
        [(policies[k].cost - policies["Combined"].cost).to_numpy() for k in names]
    )
    lo, hi = bootstrap(d, diffs)
    rows = []
    for i, k in enumerate(names):
        diff = diffs[:, i]
        rows.append(
            dict(
                policy=k,
                cost=policies[k].cost.mean(),
                hours=policies[k].downtime_h.mean(),
                difference=diff.mean(),
                low95=lo[i],
                high95=hi[i],
                median=np.median(diff),
                saved=int(sum(diff > 1.0e-7)),
                same=int(sum(abs(diff) <= 1.0e-7)),
                more=int(sum(diff < -1.0e-7)),
            )
        )
    result = pd.DataFrame(rows).set_index("policy")
    print(
        "\nIndependent synthetic validation, 720 histories. Difference = row cost minus combined rule cost."
    )
    print(result.round(5).to_string())
    close(
        result.loc["Native", ["difference", "low95", "high95"]],
        [4.06314434047, 2.95925381573, 5.30124048828],
    )
    close(result.loc["Native", ["saved", "same", "more"]], [153, 476, 91])
    time_saved = policies["Native"].downtime_h - policies["Combined"].downtime_h
    close(time_saved.mean(), 28.1)
    s = set(results["development"][0].index)
    require(not s & set(d.index), "Development overlap")
    return s | set(d.index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick", action="store_true", help="Skip period-level verification and solver replays"
    )
    parser.add_argument(
        "--replay-only", action="store_true", help="Only run the five three-branch examples"
    )
    args = parser.parse_args()
    require(__debug__, "Run with Python assertions enabled.")
    require(not (args.quick and args.replay_only), "Choose a single mode")
    verify_assets()
    if not args.replay_only:
        fit = tuning()
        key = panel(not args.quick)
        runs = validation(not args.quick)
        require(not (fit & key or fit & runs or runs & key), "Seed sets overlap")
    if not args.quick:
        from replay.paired import run

        run()
    print("All requested synthetic checks passed.")


if __name__ == "__main__":
    main()
