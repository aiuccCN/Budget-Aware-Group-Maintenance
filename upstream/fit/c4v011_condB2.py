"""v011 C4 Condition B2 core: full [0, 15000] s end-to-end dropout + impulsive spike corruption.

Simulation protocol
  Unlike Condition B1 (which only corrupts fit_rows and reuses clean select/check observations
  and cached clean local-relation penalties), Condition B2 corrupts the ENTIRE [0, 15000] s
  telemetry trajectory (fit, select, AND check):
    1. 3-stage multi-channel dropout across [0, 15000] s (hitting fit, select_4, check_6, check_11);
    2. 4% occurrence probability +-4.5*scale impulsive spikes across ALL [0, 15000] s rows;
    3. Representation (motif / spline / raw) is fitted ONLY on fit_rows & vm_b2;
    4. Local constitutive relations on allowed = (fit_rows | sel_rows) & ~chk_rows are recomputed
       directly from the corrupted/reconstructed observations (ZERO peeking at clean caches);
    5. Candidate selection (sel_rows & vm_b2) and 3-gate check confirmation (chk_rows & vm_b2)
       are evaluated directly against held-out Cond-B2 observations y_b2.
"""
from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys
_base = str(_Path(__file__).resolve().parents[1])
if _base not in _sys.path:
    _sys.path.insert(0, _base)
import simulation_paths as _sp


import time
import numpy as np
from scipy.optimize import least_squares

import c4v011_fit as F
import c4v011_relations_151 as R151


def corrupt_condB2_full(mp: str, y10: np.ndarray, vm10: np.ndarray, sc10: np.ndarray, salt: str = "v011_cond_B2"):
    """Apply dropout_mask_condB and 4% +-4.5*sc10 spikes across ALL 151 steps [0, 15000] s."""
    rng = np.random.default_rng(F.stable_seed_from_manifest(mp, salt))
    vm_b2 = vm10 & F.dropout_mask_condB()
    spike = rng.random((151, 10)) < 0.04
    sign = np.where(rng.random((151, 10)) < 0.5, -1.0, 1.0)
    amp = 4.5 * sc10[None, :] * sign
    y_b2 = y10.copy()
    g = spike & vm_b2
    g[:, 8] = False  # Z_P contrast channel handled consistently with Cond-B1
    y_b2[g] += amp[g]
    return y_b2, vm_b2


def reconstruct_with_rel_view_v011(
    rep_kind: str,
    y_b2: np.ndarray,
    vm_b2: np.ndarray,
    fit_rows: np.ndarray,
    sel_rows: np.ndarray,
    scale_10: np.ndarray,
    design_motif: np.ndarray,
    healthy_10: np.ndarray,
    B_sp: np.ndarray,
    rel_use_curve_on_sel: bool = False,
) -> dict:
    """Fits representation strictly on fit_rows & vm_b2 (identical to F.reconstruct_v011), and
    also produces (rel_y10, rel_vm10) on allowed=(fit_rows|sel_rows) for local-relation evaluation."""
    observed = vm_b2 & fit_rows[:, None]
    f_y = np.where(observed, y_b2, np.nan)
    solver = []
    if rep_kind == "raw":
        return {
            "values": f_y,
            "observed": observed.copy(),
            "imputed": np.zeros_like(observed),
            "fit": observed.copy(),
            "solver": solver,
            "rel_y10": y_b2.copy(),
            "rel_vm10": vm_b2.copy(),
        }

    filled = np.zeros_like(observed)
    curve_151 = y_b2.copy()
    curve_has = vm_b2.copy()
    ref = healthy_10
    dy = y_b2 - ref

    if rep_kind == "spline":
        P = B_sp.shape[1]
        reg = np.r_[0.0, 0.0, np.full(P - 2, 0.08)]
        for j in [0, 1, 2, 3, 4, 5, 6, 7, 9]:
            vj = np.flatnonzero(observed[:, j] & np.isfinite(dy[:, j]))
            if len(vj) >= 4:
                c, info = F.solve_soft_l1_irls(B_sp[vj], dy[vj, j] / scale_10[j], reg, legacy12=False)
                solver.append({"stage": f"spline_ch{j}", **info})
                pred_j = ref[:, j] + (B_sp @ c) * scale_10[j]
                f_y[fit_rows, j] = pred_j[fit_rows]
                filled[fit_rows, j] = True
                curve_151[:, j] = pred_j
                curve_has[:, j] = True
    elif rep_kind == "motif":
        D7 = design_motif
        Pm = D7.shape[2]
        reg_m = np.r_[np.zeros(14), np.full(max(0, Pm - 14), 0.05)]
        rv, cv = np.nonzero(observed[:, :7] & np.isfinite(dy[:, :7]))
        if len(rv) >= 8:
            c_m, info = F.solve_soft_l1_irls(
                D7[rv, cv, :] / scale_10[cv, None], dy[rv, cv] / scale_10[cv], reg_m, legacy12=False
            )
            solver.append({"stage": "motif_heads", **info})
            heads = ref[:, :7] + np.einsum("ndp,p->nd", D7, c_m)
            for j in range(7):
                f_y[fit_rows, j] = heads[fit_rows, j]
                filled[fit_rows, j] = True
                curve_151[:, j] = heads[:, j]
                curve_has[:, j] = True
            for j, drv in ((7, [2, 3, 4]), (9, [5])):
                vj = np.flatnonzero(observed[:, j] & np.isfinite(dy[:, j]))
                H = (heads[:, drv] - ref[:, drv]) / scale_10[drv]
                Bj = np.column_stack([np.ones(151), F.T_151 / 15000.0, H])
                if len(vj) >= Bj.shape[1]:
                    cj, info = F.solve_soft_l1_irls(
                        Bj[vj], dy[vj, j] / scale_10[j], np.full(Bj.shape[1], 0.05), legacy12=False
                    )
                    solver.append({"stage": f"motif_readout_ch{j}", **info})
                    pred_j = ref[:, j] + (Bj @ cj) * scale_10[j]
                    f_y[fit_rows, j] = pred_j[fit_rows]
                    filled[fit_rows, j] = True
                    curve_151[:, j] = pred_j
                    curve_has[:, j] = True
    else:
        raise ValueError(rep_kind)

    imputed = filled & ~observed
    fit = observed | filled

    # Build local-relation view on fit|select: fit_rows always uses reconstructed fit values;
    # sel_rows either keeps raw (y_b2, vm_b2) or uses the fit_rows-fitted curve (never touching chk_rows).
    rel_y10 = y_b2.copy()
    rel_vm10 = vm_b2.copy()
    use_rows = (fit_rows | sel_rows) if rel_use_curve_on_sel else fit_rows
    for j in [0, 1, 2, 3, 4, 5, 6, 7, 9]:
        if curve_has[fit_rows, j].any():
            rel_y10[use_rows, j] = curve_151[use_rows, j]
            rel_vm10[use_rows, j] = True

    return {
        "values": f_y,
        "observed": observed,
        "imputed": imputed,
        "fit": fit,
        "solver": solver,
        "rel_y10": rel_y10,
        "rel_vm10": rel_vm10,
    }


def _eval_res_score(r: np.ndarray, eval_loss: str = "l2", f_scale: float = 1.5) -> float:
    if eval_loss == "l2":
        return float(np.mean(r * r))
    if eval_loss == "soft_l1":
        return float(np.mean(2.0 * (f_scale ** 2) * (np.sqrt(1.0 + (r / f_scale) ** 2) - 1.0)))
    raise ValueError(eval_loss)


def fit_9_candidates_condB2(
    bank: F.FastCollocationBank151,
    y_b2: np.ndarray,
    rec: dict,
    sel_mask: np.ndarray,
    chk_mask: np.ndarray,
    scale_10: np.ndarray,
    rel_pen: dict[str, float],
    w_imp: float = 1.0,
    eval_loss: str = "l2",
    reg_weight: float = 0.01,
    complexity_penalty: float = 0.001,
    onset_grid=F.ONSET_GRID_S,
    bias_grid=F.BIAS_ONSET_GRID_S,
) -> dict:
    """Same candidate inverse search as F.fit_9_candidates_v011, except sel and chk are evaluated
    against held-out Cond-B2 observations y_b2 (on sel_mask & chk_mask) with configurable eval_loss."""
    t0 = time.perf_counter()
    fy = rec["values"]
    w_grid = np.where(rec["observed"], 1.0, np.where(rec["imputed"], float(w_imp), 0.0))
    f_mask = rec["fit"] & np.isfinite(fy) & (w_grid > 0)
    s_mask = sel_mask & np.isfinite(y_b2)
    c_mask = chk_mask & np.isfinite(y_b2)
    sb = np.broadcast_to(scale_10[None, :], (151, 10))
    f_sc, s_sc, c_sc = sb[f_mask], sb[s_mask], sb[c_mask]
    f_w = np.sqrt(w_grid[f_mask])
    f_obs, s_obs, c_obs = fy[f_mask], y_b2[s_mask], y_b2[c_mask]
    s_tr = float(scale_10[1])
    bias_bound = 2.0 * s_tr
    w_tr = w_grid[:, 1]

    def prof_bias(pred):
        best = None
        for bo in bias_grid:
            a = f_mask[:, 1] & (F.T_151 >= bo)
            wa = w_tr[a]
            if wa.sum() > 0:
                # For raw representation under spike corruption, median/Huber or clipped mean? Keep exact v011 formula for fairness!
                b = float(np.sum(wa * (fy[a, 1] - pred[a, 1])) / (wa.sum() + reg_weight))
                b = float(np.clip(b, -bias_bound, bias_bound))
            else:
                b = 0.0
            cur = pred.copy()
            if b != 0.0:
                cur[F.T_151 >= bo, 1] += b
            rr = f_w * (cur[f_mask] - f_obs) / f_sc
            cost = float(np.sum(rr ** 2)) + reg_weight * (b / s_tr) ** 2
            if best is None or cost < best[0]:
                best = (cost, b, bo, cur)
        return best[1], best[2], best[3]

    rankings, check_errors, solver = [], {}, {}
    for cdef in F.CANDIDATE_DEFS:
        cid, phys, has_bias = cdef["id"], cdef["phys"], cdef["bias"]
        n_act = len(phys) + int(has_bias)
        solver[cid] = []
        if not phys and not has_bias:
            yhat, theta, onset = bank.healthy_10, {}, 0.0
        elif not phys:
            b, bo, yhat = prof_bias(bank.healthy_10)
            theta, onset = {"sensor_bias_TR": b, "bias_onset_s": bo}, 0.0
        else:
            lo = np.array([F.PHYS_BOUNDS[p][0] for p in phys])
            hi = np.array([F.PHYS_BOUNDS[p][1] for p in phys])
            best = None
            for ons in onset_grid:
                def res_fn(x):
                    p_phys = bank.predict(dict(zip(phys, map(float, x))), ons)
                    if has_bias:
                        b, _, p_tot = prof_bias(p_phys)
                        return np.r_[f_w * (p_tot[f_mask] - f_obs) / f_sc, np.sqrt(reg_weight) * (x - 1.0), np.sqrt(reg_weight) * (b / s_tr)]
                    return np.r_[f_w * (p_phys[f_mask] - f_obs) / f_sc, np.sqrt(reg_weight) * (x - 1.0)]
                lsq = least_squares(res_fn, np.ones(len(phys)), bounds=(lo, hi), max_nfev=35, ftol=1e-5, xtol=1e-5, gtol=1e-5, diff_step=1e-3)
                th = dict(zip(phys, map(float, lsq.x)))
                p_phys = bank.predict(th, ons)
                if has_bias:
                    b, bo, p_tot = prof_bias(p_phys)
                    th["sensor_bias_TR"] = b
                    th["bias_onset_s"] = bo
                else:
                    p_tot = p_phys
                at_bound = [bool(abs(v - l) < 1e-6 or abs(v - h) < 1e-6) for v, l, h in zip(lsq.x, lo, hi)]
                solver[cid].append({
                    "onset": ons, "status": int(lsq.status), "nfev": int(lsq.nfev), "cost": float(2 * lsq.cost),
                    "optimality": float(lsq.optimality), "tolerance_reached": bool(lsq.status in (1, 2, 3, 4)),
                    "budget_exhausted": bool(lsq.status == 0), "at_bound": at_bound,
                })
                c2 = float(2 * lsq.cost)
                if best is None or c2 < best[0]:
                    best = (c2, th, ons, p_tot)
            _, theta, onset, yhat = best
        sel = _eval_res_score((yhat[s_mask] - s_obs) / s_sc, eval_loss=eval_loss)
        chk = _eval_res_score((yhat[c_mask] - c_obs) / c_sc, eval_loss=eval_loss)
        rankings.append({
            "id": cid, "sources": list(cdef["sources"]), "score": sel,
            "complexity_penalty": complexity_penalty * n_act,
            "relation_raw_penalty": float(rel_pen.get(cid, 0.0)),
            "theta": theta, "onset_s": onset,
        })
        check_errors[cid] = chk
    return {"rankings_base": rankings, "check_errors": check_errors, "wall_s": time.perf_counter() - t0, "solver": solver}
