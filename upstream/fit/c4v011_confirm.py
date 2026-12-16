"""v011 C4 confirmation core (copied + extended; provenance below).

Provenance (copied verbatim in logic, NOT imported, so v006..v010 stay untouched):
  - confirm_source_rankings, calibrate_confirmation  <- v006/c34/localization.py L110-249
  - build_ranked / apply policy / score_record / summarize <- v009/c4_v009_audit_closure.py
    L102-261 (score/summarize) and L770-836 (apply_relation_weight_and_confirm)
Extensions (v011):
  - calibrate_confirmation_v011: pluggable aggregation of the per-record healthy
    validation statistics [he, max_improvement, margin] (orig group-max+q95-higher,
    pooled per-record quantile, median-of-groups, leave-one-group-out, fixed margin).
  - every decision keeps gate_failure_reasons so rejection causes can be counted.
"""
from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys
_base = str(_Path(__file__).resolve().parents[1])
if _base not in _sys.path:
    _sys.path.insert(0, _base)
import simulation_paths as _sp


import json
from collections import defaultdict
from pathlib import Path

import numpy as np

V6 = _sp.CODE / "relations"
V7 = _sp.local("observations")
V9 = _sp.local("penalties")
V10 = _sp.local("selection")
V11C4 = Path(__file__).resolve().parent

T_151 = np.linspace(0.0, 15000.0, 151)
PHYS_PARAMS = ("RH_heat", "RH_resistance", "LP_eta", "LP_flow")


# ----------------------------------------------------------------------------- data
def load_meta_dedup(meta_path: Path | None = None) -> dict:
    meta_path = meta_path or (V7 / "cache_c4" / "c4_obs_zp_meta_v2.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
    prio = {"C4.localize_propagate_restore": 0, "C4.confirmation_training": 1, "C4.closed_set_extension": 2}
    seen, out = set(), []
    for r in sorted(meta["records"], key=lambda r: prio.get(r.get("block", ""), 9)):
        k = (r["role"], r["manifest"])
        if k in seen:
            continue
        seen.add(k)
        out.append(r)
    meta = dict(meta)
    meta["records"] = out
    return meta


def scenario_group(canon_label: str, stratum: str) -> str:
    if stratum == "hp_extension" or "HP_eta" in canon_label:
        return "HP_unknown"
    if canon_label == "healthy":
        return "healthy"
    if canon_label == "TR":
        return "sensor_bias"
    if "TR" in canon_label and "+" in canon_label:
        return "compound_phys_bias"
    if "+" in canon_label:
        return "dual_phys"
    return "single_phys"


# ----------------------------------------------------------------------------- v006 logic (copied)
def confirm_source_rankings(rankings, check_errors, policy):
    """Copy of v006 localization.confirm_source_rankings (candidate_set_complete=True)."""
    ranked = sorted(rankings, key=lambda row: (row["total_score"], row["id"]))
    best = ranked[0]
    healthy = next((row for row in ranked if not row["sources"]), None)
    th = {k: float(policy[k]) for k in ("absolute_check_nmse", "min_relative_improvement", "min_relative_margin")}
    healthy_error = float(check_errors.get(healthy["id"], np.nan))
    selected_error = float(check_errors.get(best["id"], np.nan))
    if not np.isfinite([healthy_error, selected_error]).all():
        return dict(decision_state="unknown", reported_sources=None, gate_failure_reasons=["invalid_check"],
                    selected_sources=best["sources"], margin=None, improvement=None, selected_check=selected_error)
    floor = float(policy.get("denominator_floor", 1e-12))
    scale = max(float(healthy["total_score"]), floor)
    improvement = (healthy_error - selected_error) / max(healthy_error, floor)
    rivals = [row for row in ranked if set(row["sources"]) != set(best["sources"])]
    margin = (rivals[0]["total_score"] - best["total_score"]) / scale if rivals else float("inf")
    pa = bool(selected_error <= th["absolute_check_nmse"])
    pi = bool(improvement > th["min_relative_improvement"])
    pm = bool(margin > th["min_relative_margin"])
    source_accept = bool(best["sources"] and pa and pi and pm)
    healthy_accept = bool(not source_accept and healthy_error <= th["absolute_check_nmse"]
                          and (not best["sources"] or improvement <= th["min_relative_improvement"]))
    fails = []
    if best["sources"] and not source_accept:
        if not pa:
            fails.append("poor_absolute_fit")
        if not pi:
            fails.append("insufficient_relative_improvement")
        if not pm:
            fails.append("insufficient_competitor_margin")
    if not best["sources"] and not healthy_accept:
        fails.append("healthy_poor_absolute_fit")
    state = "source_confirmed" if source_accept else "healthy" if healthy_accept else "unknown"
    return dict(decision_state=state,
                reported_sources=best["sources"] if source_accept else [] if healthy_accept else None,
                gate_failure_reasons=fails, selected_sources=list(best["sources"]),
                margin=float(margin) if np.isfinite(margin) else None,
                improvement=float(improvement), selected_check=selected_error, healthy_check=healthy_error)


def healthy_record_stats(result: dict) -> np.ndarray | None:
    """Per-record statistic used by v006 calibrate_confirmation: [he, max_improvement, margin]."""
    ranked = result["rankings"]
    healthy = next((row for row in ranked if not row["sources"]), None)
    errors = result["check_errors"]
    if healthy is None or healthy["id"] not in errors:
        return None
    he = float(errors[healthy["id"]])
    hs = max(float(healthy["total_score"]), 1e-12)
    if not np.isfinite(he):
        return None
    source_rows = sorted((row for row in ranked if row["sources"]), key=lambda row: row["total_score"])
    improvements = [max(0., (he - float(errors[row["id"]])) / max(he, 1e-12)) for row in source_rows if row["id"] in errors]
    global_rows = sorted([healthy, *source_rows], key=lambda row: row["total_score"])
    best = global_rows[0]
    rivals = [row for row in global_rows if set(row["sources"]) != set(best["sources"])]
    margin = (max(0., (rivals[0]["total_score"] - best["total_score"]) / hs) if best["sources"] and rivals else 0.)
    return np.array([he, max(improvements, default=0.), margin])


def train_structural_floor(train_results: list[tuple[str, dict]], quantile=0.95, safety_factor=1.25, floor=1e-8) -> float:
    by_g = {}
    for gid, res in train_results:
        ranked = res["rankings"]
        ce = float(res["check_errors"][ranked[0]["id"]])
        if np.isfinite(ce):
            by_g[gid] = max(by_g.get(gid, 0.), ce)
    if not by_g:
        return floor
    return max(floor, float(np.quantile(list(by_g.values()), quantile, method="higher")) * safety_factor)


def aggregate_thresholds(stats: list[tuple[str, np.ndarray]], rule: dict) -> np.ndarray:
    """Turn per-record healthy-validation stats into thresholds [he, imp, margin] under a named rule.

    rule["agg"]:
      group_max_q95   : v006 original (per-group max, then quantile .95 'higher' over groups)
      pooled_q        : per-record pooled quantile rule["q"] (method 'linear')
      group_median    : median over groups of per-group max (not dominated by one group)
      logo_median     : median over leave-one-group-out thresholds of group_max_q95
    rule["margin_fixed"] (optional): overrides margin threshold with a pre-specified constant.
    rule["imp_rule"]/"he_rule": optional separate aggregation for he / improvement (default: same as agg).
    """
    groups = defaultdict(list)
    for gid, s in stats:
        groups[gid].append(s)
    gmax = {g: np.max(np.asarray(v), axis=0) for g, v in groups.items()}

    def _agg(name, col):
        if name == "group_max_q95":
            return float(np.quantile([gmax[g][col] for g in gmax], 0.95, method="higher"))
        if name == "pooled_q":
            return float(np.quantile([s[col] for _, s in stats], rule.get("q", 0.9), method="linear"))
        if name == "group_median":
            return float(np.median([gmax[g][col] for g in gmax]))
        if name == "logo_median":
            vals = []
            for g_out in gmax:
                rest = [gmax[g][col] for g in gmax if g != g_out]
                vals.append(float(np.quantile(rest, 0.95, method="higher")))
            return float(np.median(vals))
        raise ValueError(name)

    he = _agg(rule.get("he_rule", "group_max_q95"), 0)
    imp = _agg(rule.get("imp_rule", "group_max_q95"), 1)
    mar = float(rule["margin_fixed"]) if "margin_fixed" in rule else _agg(rule["agg"], 2)
    return np.array([he, imp, mar])


# ----------------------------------------------------------------------------- pipeline helpers
def build_ranked(rf: dict, w_rel: float) -> dict:
    rks = []
    for row in rf["rankings_base"]:
        rp = w_rel * row["relation_raw_penalty"]
        rks.append({**row, "relation_penalty": rp, "total_score": row["score"] + row["complexity_penalty"] + rp})
    rks.sort(key=lambda r: (r["total_score"], r["id"]))
    return {"rankings": rks, "check_errors": rf["check_errors"], "wall_s": rf.get("wall_s")}


def calibrate_policy(rf_map: dict, records: list[dict], w_rel: float, noise: float, rule: dict,
                     exclude_groups: tuple = (), safety_factor: float = 1.25) -> dict:
    tr = [(r["group_id"], build_ranked(rf_map[r["manifest"]], w_rel)) for r in records
          if r["role"] == "train" and abs(r["noise"]) < 1e-6 and r["stratum"] != "hp_extension" and r["manifest"] in rf_map]
    floor = train_structural_floor(tr, safety_factor=safety_factor)
    stats = []
    for r in records:
        if r["role"] == "validation" and r["canon_label"] == "healthy" and abs(r["noise"] - noise) < 1e-6 \
                and r["group_id"] not in exclude_groups:
            s = healthy_record_stats(build_ranked(rf_map[r["manifest"]], w_rel))
            if s is not None:
                stats.append((r["group_id"], s))
    th = aggregate_thresholds(stats, rule)
    return {"source": "healthy_validation", "rule": rule, "absolute_check_nmse": max(th[0], floor),
            "healthy_validation_check_quantile": float(th[0]), "training_structural_error_floor": floor,
            "min_relative_improvement": float(th[1]), "min_relative_margin": float(th[2]),
            "n_val_healthy_records": len(stats), "val_groups": sorted({g for g, _ in stats}),
            "excluded_groups": list(exclude_groups)}


def decide(rf: dict, w_rel: float, policy: dict) -> dict:
    rk = build_ranked(rf, w_rel)
    conf = confirm_source_rankings(rk["rankings"], rk["check_errors"], policy)
    rep = conf["reported_sources"]
    if rep is None:
        lbl = "unknown"
    elif len(rep) == 0:
        lbl = "healthy"
    else:
        lbl = "+".join(sorted(rep))
    conf["reported"] = lbl
    conf["top"] = rk["rankings"][0]
    return conf


def score(r: dict, conf: dict) -> dict:
    actual = set(r["actual_sources"])
    lbl = conf["reported"]
    accepted = lbl != "unknown"
    rep_set = set() if lbl in ("healthy", "unknown") else set(lbl.split("+"))
    return {
        "manifest": r["manifest"], "role": r["role"], "noise": float(r["noise"]), "seed": str(r["seed"]),
        "group_id": r["group_id"], "family": r["family"], "stratum": r["stratum"], "actual": r["canon_label"],
        "group": scenario_group(r["canon_label"], r["stratum"]),
        "reported": lbl, "accepted": accepted, "exact": bool(accepted and rep_set == actual),
        "selected": "+".join(sorted(conf["selected_sources"])) or "healthy",
        "selected_correct": set(conf["selected_sources"]) == actual,
        "healthy_fa": bool(r["stratum"] == "healthy" and (not accepted or bool(rep_set))),
        "fail_reasons": conf["gate_failure_reasons"], "margin": conf.get("margin"),
        "improvement": conf.get("improvement"), "selected_check": conf.get("selected_check"),
    }


def summarize(decs: list[dict]) -> dict:
    core = [d for d in decs if d["stratum"] != "hp_extension"]
    hp = [d for d in decs if d["stratum"] == "hp_extension"]
    hl = [d for d in core if d["stratum"] == "healthy"]
    known = [d for d in core if d["stratum"] != "healthy"]

    def pct(x):
        return 100.0 * float(np.mean(x)) if len(x) else None
    out = {
        "n_core": len(core), "n_correct": int(sum(d["exact"] for d in core)),
        "exact_match_pct": pct([d["exact"] for d in core]),
        "known_false_reject_pct": pct([not d["accepted"] for d in core]),
        "known_fault_false_reject_pct": pct([not d["accepted"] for d in known]),
        "healthy_fa_pct": pct([d["healthy_fa"] for d in hl]), "n_healthy": len(hl),
        "hp_unknown_reject_pct": pct([not d["accepted"] for d in hp]), "n_hp": len(hp),
        "selected_top1_correct_pct": pct([d["selected_correct"] for d in core]),
    }
    for g in ("single_phys", "dual_phys", "sensor_bias", "compound_phys_bias", "healthy"):
        sub = [d for d in core if d["group"] == g]
        out[f"{g}_pct"] = pct([d["exact"] for d in sub])
    return out


def seed_bootstrap_ci(decs: list[dict], key="exact", n_boot=4000, seed=20_261_117) -> tuple[float, float]:
    by = defaultdict(list)
    for d in decs:
        by[d["seed"]].append(float(d[key]))
    m = np.array([np.mean(v) for v in by.values()])
    rng = np.random.default_rng(seed)
    b = m[rng.integers(0, len(m), size=(n_boot, len(m)))].mean(axis=1)
    return 100.0 * float(np.quantile(b, 0.025)), 100.0 * float(np.quantile(b, 0.975))


def paired_seed_bootstrap(decs_a: list[dict], decs_b: list[dict], n_boot=4000, seed=20_261_117) -> dict:
    """Paired difference a-b in exact-match pct; seed-level (cluster) bootstrap; per-case pairing by manifest."""
    mb = {d["manifest"]: d for d in decs_b}
    by = defaultdict(list)
    for d in decs_a:
        if d["manifest"] in mb:
            by[d["seed"]].append(float(d["exact"]) - float(mb[d["manifest"]]["exact"]))
    keys = sorted(by)
    m = np.array([np.mean(by[k]) for k in keys])
    w = np.array([len(by[k]) for k in keys], float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(m), size=(n_boot, len(m)))
    # weighted by cases per seed so the point estimate equals the case-level mean difference
    b = (m[idx] * w[idx]).sum(axis=1) / w[idx].sum(axis=1)
    point = float((m * w).sum() / w.sum())
    return {"diff_pct_points": 100 * point, "ci95_low": 100 * float(np.quantile(b, 0.025)),
            "ci95_high": 100 * float(np.quantile(b, 0.975)), "n_pairs": int(w.sum()), "n_seeds": len(keys),
            "a_better_seeds": int(np.sum(m > 1e-12)), "b_better_seeds": int(np.sum(m < -1e-12))}
