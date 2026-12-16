"""v011 C4 fit core: representation reconstruction + 9-candidate response-bank inversion.

Provenance (copied, then modified; v006..v010 are never imported or written):
  FastCollocationBank151, build_coupled_motif_and_spline_projectors, fit_9_candidates_on_record
      <- v009/c4_v009_audit_closure.py L267-334, L488-531, L638-767
  reconstruct_fit_zone_unified_v010, _solve_soft_l1_irls, cond-B corruption (_init_c4_3x2_worker/_worker_fit_one_3x2)
      <- v010/c4_v010_unified_ablation_and_pinn_closure.py L72-161, L266-312
Algorithm details
  1. reconstruction returns SEPARATE masks: observed (measured & in fit zone), imputed (fit zone, not measured,
     value produced by the representation), fit = observed | imputed; select / check masks stay raw-observed.
  2. candidate inversion weights imputed points by w_imp (dev-calibrated); w_imp = 1 reproduces v010.
  3. IRLS: stopping on relative objective change and gradient norm with an iteration budget; returns
     converged flag, iterations, final objective, gradient norm (legacy 12-step mode kept for reproduction).
  4. least_squares status / nfev / optimality / active bounds recorded per candidate x onset.
"""
from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys
_base = str(_Path(__file__).resolve().parents[1])
if _base not in _sys.path:
    _sys.path.insert(0, _base)
import simulation_paths as _sp


import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline, PchipInterpolator
from scipy.optimize import least_squares

sys.dont_write_bytecode = True

V5_BASIS = _sp.local("basis")
V7 = _sp.local("observations")
V9 = _sp.local("penalties")
BANK_DIR = _sp.local("banks")


T_151 = np.linspace(0.0, 15000.0, 151)
CANDIDATE_DEFS = [
    {"id": "healthy", "sources": [], "phys": [], "bias": False},
    {"id": "RH_heat", "sources": ["RH_heat"], "phys": ["RH_heat"], "bias": False},
    {"id": "RH_resistance", "sources": ["RH_resistance"], "phys": ["RH_resistance"], "bias": False},
    {"id": "LP_eta", "sources": ["LP_eta"], "phys": ["LP_eta"], "bias": False},
    {"id": "LP_flow", "sources": ["LP_flow"], "phys": ["LP_flow"], "bias": False},
    {"id": "LP_eta+RH_heat", "sources": ["LP_eta", "RH_heat"], "phys": ["LP_eta", "RH_heat"], "bias": False},
    {"id": "LP_eta+LP_flow", "sources": ["LP_eta", "LP_flow"], "phys": ["LP_eta", "LP_flow"], "bias": False},
    {"id": "TR", "sources": ["TR"], "phys": [], "bias": True},
    {"id": "RH_heat+TR", "sources": ["RH_heat", "TR"], "phys": ["RH_heat"], "bias": True},
]
PHYS_BOUNDS = {"RH_heat": (0.60, 1.00), "LP_eta": (0.60, 1.00), "LP_flow": (0.60, 1.00), "RH_resistance": (1.00, 1.40)}
ONSET_GRID_S = (2250.0, 4500.0, 6750.0)
BIAS_ONSET_GRID_S = (0.0, 1800.0, 3600.0, 5400.0, 7200.0, 9000.0, 10800.0, 12600.0)


def blocked_row_roles(t, block_duration_s=1000.0, select_blocks=(4, 9), check_blocks=(6, 11, 13)):
    """Same split as v006 c34.data.blocked_row_roles for the 151 grid (verified against v010 masks in tests)."""
    t = np.asarray(t, float)
    n_blocks = max(int(np.round((t[-1] - t[0]) / block_duration_s)), 1)
    blk = np.clip(np.floor((t - t[0]) / block_duration_s + 1e-12).astype(int), 0, n_blocks - 1)
    sel = np.isin(blk, select_blocks)
    chk = np.isin(blk, check_blocks)
    fit = ~(sel | chk)
    return fit, sel, chk


# ----------------------------------------------------------------------------- data
def load_pack():
    """v007 tensor cache + v009 true Z_P / local-port upgrade (logic copied from v009 L386-482, read-only)."""
    import torch
    pack = torch.load(V7 / "cache_c4" / "c4_obs_zp_dataset_v2.pt", map_location="cpu", weights_only=False)
    meta = json.loads((V7 / "cache_c4" / "c4_obs_zp_meta_v2.json").read_text(encoding="utf-8-sig"))
    z = np.load(V9 / "cache_c4" / "true_zp_and_local_151_v009.npz")
    vals_8, vis_8, zp_scales = z["vals_8"], z["vis_8"], z["zp_scales"]
    x_raw = pack["x_raw"].numpy().astype(np.float64).copy()
    x_int = pack["x_interp"].numpy().astype(np.float64).copy()
    mask = pack["mask"].numpy().copy()
    sc10 = pack["scale_10"].numpy().astype(np.float64).copy()
    gi = np.arange(151)
    for j, sl in enumerate((9, 11, 12, 13, 14, 15, 16, 17)):
        v, m = vals_8[:, :, j], vis_8[:, :, j]
        x_raw[:, :, sl] = np.nan_to_num(v, nan=0.0)
        mask[:, :, sl] = m
        for i in range(len(x_raw)):
            mk = m[i]
            if mk.all():
                x_int[i, :, sl] = v[i]
            elif mk.any():
                x_int[i, :, sl] = np.interp(gi, gi[mk], v[i, mk])
            else:
                x_int[i, :, sl] = 0.0
    sc10[:, 8] = zp_scales
    # float32 round trip as in v009 (keeps bit-compatibility with v010 inputs)
    return {"x_raw": x_raw.astype(np.float32).astype(np.float64), "x_int": x_int.astype(np.float32).astype(np.float64),
            "mask": mask, "scale_10": sc10.astype(np.float32).astype(np.float64), "mp_to_idx": meta["mp_to_idx"]}


def load_rel_pen():
    return json.loads((V9 / "cache_c4" / "compact_fi_penalties_v009.json").read_text(encoding="utf-8"))["rel_pen"]


# ----------------------------------------------------------------------------- bank
class FastCollocationBank151:
    def __init__(self, npz_path: Path):
        with np.load(npz_path) as data:
            h12 = np.asarray(data["healthy"][::10], dtype=np.float64)
            self.healthy_10 = self._to_zp10(h12)
            self.onsets = tuple(float(x) for x in data["onsets"])
            dec_knots = np.asarray(data["decrease_knots"], dtype=np.float64)
            inc_knots = np.asarray(data["increase_knots"], dtype=np.float64)
            self.dual_knots = np.asarray(data["dual_knots"], dtype=np.float64)
            self.pchip_1d, self.pchip_2d_ax0 = {}, {}
            for onset in self.onsets:
                otag = f"o{int(round(onset)):04d}"
                for src in ("RH_heat", "LP_eta", "LP_flow", "RH_resistance"):
                    arr12 = np.asarray(data[f"s1d_{otag}_{src}"][:, ::10, :], dtype=np.float64)
                    arr10 = np.stack([self._to_zp10(arr12[k]) for k in range(len(arr12))], axis=0)
                    knots = inc_knots if src == "RH_resistance" else dec_knots
                    self.pchip_1d[(onset, src)] = PchipInterpolator(knots, arr10, axis=0, extrapolate=True)
                for s1, s2 in (("RH_heat", "LP_eta"), ("LP_flow", "LP_eta")):
                    int12 = np.asarray(data[f"s2d_int_{otag}_{s1}__{s2}"][:, :, ::10, :], dtype=np.float64)
                    n_i = len(self.dual_knots) - 1
                    delta10 = np.zeros((len(self.dual_knots), len(self.dual_knots), 151, 10))
                    y1_at = self.pchip_1d[(onset, s1)](self.dual_knots[:n_i])
                    y2_at = self.pchip_1d[(onset, s2)](self.dual_knots[:n_i])
                    for i in range(n_i):
                        for j in range(n_i):
                            delta10[i, j] = self._to_zp10(int12[i, j]) - y1_at[i] - y2_at[j] + self.healthy_10
                    self.pchip_2d_ax0[(onset, s1, s2)] = PchipInterpolator(self.dual_knots, delta10, axis=0, extrapolate=True)

    @staticmethod
    def _to_zp10(c12):
        zp = c12[:, 10] - _sp.nominal_efficiency() * c12[:, 11]
        return np.column_stack([c12[:, :8], zp, c12[:, 9]])

    def predict(self, theta, onset_s):
        active = {k: float(v) for k, v in theta.items() if k in PHYS_BOUNDS and abs(float(v) - 1.0) > 1e-13}
        if not active:
            return self.healthy_10.copy()
        if len(active) == 1:
            src, val = next(iter(active.items()))
            return self.pchip_1d[(onset_s, src)](val)
        if set(active) == {"RH_heat", "LP_eta"}:
            s1, s2 = "RH_heat", "LP_eta"
        elif set(active) == {"LP_flow", "LP_eta"}:
            s1, s2 = "LP_flow", "LP_eta"
        else:
            raise KeyError(str(active))
        v1, v2 = active[s1], active[s2]
        y1 = self.pchip_1d[(onset_s, s1)](v1)
        y2 = self.pchip_1d[(onset_s, s2)](v2)
        sl0 = self.pchip_2d_ax0[(onset_s, s1, s2)](v1)
        d_int = PchipInterpolator(self.dual_knots, sl0, axis=0, extrapolate=True)(v2)
        return self.healthy_10 + (y1 - self.healthy_10) + (y2 - self.healthy_10) + d_int


def bank_path(fam: str, seed: int, bank_dir: Path = BANK_DIR) -> Path:
    p = bank_dir / f"bank_{fam}_{seed}_hp.npz"
    return p if p.is_file() else bank_dir / f"bank_{fam}_{seed}.npz"


# ----------------------------------------------------------------------------- projectors
def build_projectors():
    bs_npz = np.load(V5_BASIS / "basis.npz")
    bs_meta = json.loads((V5_BASIS / "basis.json").read_text(encoding="utf-8"))
    shapes_12 = np.asarray(bs_npz["shapes"], dtype=np.float64)
    head_scale_7 = np.asarray(bs_npz["latent_scale"], dtype=np.float64)
    horizon = float(bs_meta["spec"]["horizon"])
    int_knots = [float(x) for x in bs_meta["spec"]["interior_knots"]]
    knots = np.r_[np.repeat(0.0, 4), int_knots, np.repeat(horizon, 4)]
    design = {}
    slow_2 = np.column_stack([np.ones(151), T_151 / 15000.0])
    slow_7 = np.einsum("nb,dc->ndbc", slow_2, np.eye(7)).reshape(151, 7, 14)
    for fam, evs in (("constant", np.array([0.0])), ("variable", np.array([0.0, 1600.0, 4480.0, 7360.0, 10240.0, 13120.0]))):
        design[fam] = _motif_design(evs, knots, horizon, shapes_12, slow_7, head_scale_7)
    sp_int = np.linspace(0.0, 15000.0, 7)[1:-1]
    sp_knots = np.r_[np.repeat(0.0, 4), sp_int, np.repeat(15000.0, 4)]
    sp = BSpline.design_matrix(T_151, sp_knots, 3).toarray()[:, 1:]
    sp = sp / np.maximum(np.sqrt(np.mean(sp ** 2, axis=0)), 1e-12)
    return {"design_motif_by_fam": design, "B_spline_1d": np.column_stack([slow_2, sp]),
            "motif_parts": (knots, horizon, shapes_12, slow_7, head_scale_7)}


def _motif_design(evs, knots, horizon, shapes_12, slow_7, head_scale_7):
    lag = T_151[:, None] - evs[None, :]
    b_ev = BSpline.design_matrix(np.clip(lag.ravel(), 0.0, horizon), knots, 3).toarray()[:, 1:]
    b_ev[lag.ravel() < 0.0] = 0.0
    b_ev = b_ev.reshape(151, len(evs), -1)
    extra_7 = np.einsum("nel,kld->ndek", b_ev, shapes_12).reshape(151, 7, -1)
    return np.concatenate([slow_7, extra_7], axis=2) * head_scale_7[None, :, None]


def motif_design_for_events(proj, event_times):
    """Motif design for an arbitrary public event list (needed for new input histories)."""
    knots, horizon, shapes_12, slow_7, head_scale_7 = proj["motif_parts"]
    return _motif_design(np.asarray(event_times, float), knots, horizon, shapes_12, slow_7, head_scale_7)


# ----------------------------------------------------------------------------- IRLS
def solve_soft_l1_irls(X, y, reg_vec, f_scale=1.5, max_iter=200, rtol_obj=1e-10, gtol=1e-8, legacy12=False):
    """IRLS for min sum rho(r_i) with rho = 2 f^2 (sqrt(1+(r/f)^2)-1), r = [Xc - y; reg*c].
    legacy12=True reproduces v010 exactly (12 iterations, coefficient-change stop at 1e-8)."""
    P = X.shape[1]
    reg_sq = reg_vec * reg_vec
    inv_s2 = 1.0 / (f_scale * f_scale)

    def obj(c):
        r = np.r_[X @ c - y, reg_vec * c]
        return float(np.sum(2.0 * f_scale ** 2 * (np.sqrt(1.0 + r * r * inv_s2) - 1.0)))

    def grad(c):
        rd = X @ c - y
        rr = reg_vec * c
        return 2.0 * (X.T @ (rd / np.sqrt(1.0 + rd * rd * inv_s2)) + reg_vec * rr / np.sqrt(1.0 + rr * rr * inv_s2))

    c = np.linalg.solve(X.T @ X + np.diag(reg_sq + 1e-11), X.T @ y)
    budget = 12 if legacy12 else max_iter
    f_prev = obj(c)
    reason, it = "budget_exhausted", 0
    for it in range(1, budget + 1):
        rd = X @ c - y
        rr = reg_vec * c
        wd = 1.0 / np.sqrt(1.0 + rd * rd * inv_s2)
        wr = 1.0 / np.sqrt(1.0 + rr * rr * inv_s2)
        lhs = (X.T * wd) @ X
        lhs.flat[:: P + 1] += wr * reg_sq + 1e-11
        c_next = np.linalg.solve(lhs, (X.T * wd) @ y)
        if legacy12:
            if np.max(np.abs(c_next - c)) < 1e-8:
                c = c_next
                reason = "coef_change"
                break
            c = c_next
            continue
        c = c_next
        f_new = obj(c)
        g = np.linalg.norm(grad(c)) / max(1.0, np.sqrt(len(y)))
        if abs(f_prev - f_new) <= rtol_obj * max(1.0, abs(f_prev)) or g <= gtol:
            reason = "objective_change" if abs(f_prev - f_new) <= rtol_obj * max(1.0, abs(f_prev)) else "gradient"
            f_prev = f_new
            break
        f_prev = f_new
    gnorm = float(np.linalg.norm(grad(c)) / max(1.0, np.sqrt(len(y))))
    info = {"iters": it, "reason": reason, "objective": obj(c), "grad_norm": gnorm,
            "converged": reason in ("objective_change", "gradient", "coef_change") and (legacy12 or gnorm < 1e-4)}
    return c, info


# ----------------------------------------------------------------------------- reconstruction
def reconstruct_v011(rep_kind, y_10, vis_mask_10, fit_rows, scale_10, design_motif, healthy_10, B_sp,
                     legacy12=False, local_residual_spline=False):
    """Returns dict(values, observed, imputed, fit, solver) on the 151x10 grid. Never touches sel/chk rows or Z_P (col 8).

    local_residual_spline (step-6 variant, dev only): after the shared motif fit of heads 0..6, a per-channel
    regularised spline is fitted to the motif residual on observed points of each head."""
    observed = vis_mask_10 & fit_rows[:, None]
    f_y = np.where(observed, y_10, np.nan)
    solver = []
    if rep_kind == "raw":
        return {"values": f_y, "observed": observed.copy(), "imputed": np.zeros_like(observed), "fit": observed.copy(), "solver": solver}
    filled = np.zeros_like(observed)
    ref = healthy_10
    dy = y_10 - ref
    if rep_kind == "spline":
        P = B_sp.shape[1]
        reg = np.r_[0.0, 0.0, np.full(P - 2, 0.08)]
        for j in [0, 1, 2, 3, 4, 5, 6, 7, 9]:
            vj = np.flatnonzero(observed[:, j] & np.isfinite(dy[:, j]))
            if len(vj) >= 4:
                c, info = solve_soft_l1_irls(B_sp[vj], dy[vj, j] / scale_10[j], reg, legacy12=legacy12)
                solver.append({"stage": f"spline_ch{j}", **info})
                f_y[fit_rows, j] = (ref[:, j] + (B_sp @ c) * scale_10[j])[fit_rows]
                filled[fit_rows, j] = True
    elif rep_kind == "motif":
        D7 = design_motif
        Pm = D7.shape[2]
        reg_m = np.r_[np.zeros(14), np.full(max(0, Pm - 14), 0.05)]
        rv, cv = np.nonzero(observed[:, :7] & np.isfinite(dy[:, :7]))
        if len(rv) >= 8:
            c_m, info = solve_soft_l1_irls(D7[rv, cv, :] / scale_10[cv, None], dy[rv, cv] / scale_10[cv], reg_m, legacy12=legacy12)
            solver.append({"stage": "motif_heads", **info})
            heads = ref[:, :7] + np.einsum("ndp,p->nd", D7, c_m)
            if local_residual_spline:
                P = B_sp.shape[1]
                reg = np.r_[0.0, 0.0, np.full(P - 2, 0.30)]
                for j in range(7):
                    vj = np.flatnonzero(observed[:, j] & np.isfinite(y_10[:, j]))
                    if len(vj) >= 6:
                        rj = (y_10[vj, j] - heads[vj, j]) / scale_10[j]
                        cr, info = solve_soft_l1_irls(B_sp[vj], rj, reg, legacy12=legacy12)
                        solver.append({"stage": f"motif_resid_spline_ch{j}", **info})
                        heads[:, j] += (B_sp @ cr) * scale_10[j]
            for j in range(7):
                f_y[fit_rows, j] = heads[fit_rows, j]
                filled[fit_rows, j] = True
            for j, drv in ((7, [2, 3, 4]), (9, [5])):
                vj = np.flatnonzero(observed[:, j] & np.isfinite(dy[:, j]))
                H = (heads[:, drv] - ref[:, drv]) / scale_10[drv]
                Bj = np.column_stack([np.ones(151), T_151 / 15000.0, H])
                if len(vj) >= Bj.shape[1]:
                    cj, info = solve_soft_l1_irls(Bj[vj], dy[vj, j] / scale_10[j], np.full(Bj.shape[1], 0.05), legacy12=legacy12)
                    solver.append({"stage": f"motif_readout_ch{j}", **info})
                    f_y[fit_rows, j] = ref[fit_rows, j] + (Bj[fit_rows] @ cj) * scale_10[j]
                    filled[fit_rows, j] = True
    else:
        raise ValueError(rep_kind)
    imputed = filled & ~observed
    fit = observed | filled
    return {"values": f_y, "observed": observed, "imputed": imputed, "fit": fit, "solver": solver}


# ----------------------------------------------------------------------------- inversion
def fit_9_candidates_v011(bank, y_full, rec, sel_mask, chk_mask, scale_10, rel_pen, w_imp=1.0,
                          reg_weight=0.01, complexity_penalty=0.001, onset_grid=ONSET_GRID_S, bias_grid=BIAS_ONSET_GRID_S):
    """Weighted mirror of v009 fit_9_candidates_on_record. Point weights: observed 1, imputed w_imp."""
    t0 = time.perf_counter()
    fy = rec["values"]
    w_grid = np.where(rec["observed"], 1.0, np.where(rec["imputed"], float(w_imp), 0.0))
    f_mask = rec["fit"] & np.isfinite(fy) & (w_grid > 0)
    s_mask = sel_mask & np.isfinite(y_full)
    c_mask = chk_mask & np.isfinite(y_full)
    sb = np.broadcast_to(scale_10[None, :], (151, 10))
    f_sc, s_sc, c_sc = sb[f_mask], sb[s_mask], sb[c_mask]
    f_w = np.sqrt(w_grid[f_mask])
    f_obs, s_obs, c_obs = fy[f_mask], y_full[s_mask], y_full[c_mask]
    s_tr = float(scale_10[1])
    bias_bound = 2.0 * s_tr
    w_tr = w_grid[:, 1]

    def prof_bias(pred):
        best = None
        for bo in bias_grid:
            a = f_mask[:, 1] & (T_151 >= bo)
            wa = w_tr[a]
            if wa.sum() > 0:
                b = float(np.sum(wa * (fy[a, 1] - pred[a, 1])) / (wa.sum() + reg_weight))
                b = float(np.clip(b, -bias_bound, bias_bound))
            else:
                b = 0.0
            cur = pred.copy()
            if b != 0.0:
                cur[T_151 >= bo, 1] += b
            rr = f_w * (cur[f_mask] - f_obs) / f_sc
            cost = float(np.sum(rr ** 2)) + reg_weight * (b / s_tr) ** 2
            if best is None or cost < best[0]:
                best = (cost, b, bo, cur)
        return best[1], best[2], best[3]

    rankings, check_errors, solver = [], {}, {}
    for cdef in CANDIDATE_DEFS:
        cid, phys, has_bias = cdef["id"], cdef["phys"], cdef["bias"]
        n_act = len(phys) + int(has_bias)
        solver[cid] = []
        if not phys and not has_bias:
            yhat, theta, onset = bank.healthy_10, {}, 0.0
        elif not phys:
            b, bo, yhat = prof_bias(bank.healthy_10)
            theta, onset = {"sensor_bias_TR": b, "bias_onset_s": bo}, 0.0
        else:
            lo = np.array([PHYS_BOUNDS[p][0] for p in phys])
            hi = np.array([PHYS_BOUNDS[p][1] for p in phys])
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
                solver[cid].append({"onset": ons, "status": int(lsq.status), "nfev": int(lsq.nfev), "cost": float(2 * lsq.cost),
                                    "optimality": float(lsq.optimality), "tolerance_reached": bool(lsq.status in (1, 2, 3, 4)),
                                    "budget_exhausted": bool(lsq.status == 0), "at_bound": at_bound})
                c2 = float(2 * lsq.cost)
                if best is None or c2 < best[0]:
                    best = (c2, th, ons, p_tot)
            _, theta, onset, yhat = best
        sel = float(np.mean(((yhat[s_mask] - s_obs) / s_sc) ** 2))
        chk = float(np.mean(((yhat[c_mask] - c_obs) / c_sc) ** 2))
        rankings.append({"id": cid, "sources": list(cdef["sources"]), "score": sel, "complexity_penalty": complexity_penalty * n_act,
                         "relation_raw_penalty": float(rel_pen.get(cid, 0.0)), "theta": theta, "onset_s": onset})
        check_errors[cid] = chk
    return {"rankings_base": rankings, "check_errors": check_errors, "wall_s": time.perf_counter() - t0, "solver": solver}


# ----------------------------------------------------------------------------- condition B corruption (copied from v010)
def stable_seed_from_manifest(mp: str, salt: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{salt}|{mp}".encode("utf-8")).digest()[:8], "little") % (2 ** 31 - 1)


def dropout_mask_condB():
    dm = np.ones((151, 10), dtype=bool)
    for (a, b), cols in (((2000.0, 4200.0), (0, 1, 3)), ((6200.0, 8800.0), (2, 4, 7)), ((10500.0, 12800.0), (1, 5, 9))):
        for c in cols:
            dm[(T_151 >= a) & (T_151 <= b), c] = False
    return dm


def corrupt_condB(mp, y10, vm10, sc10, fit_rows, salt="v010_cond_B"):
    rng = np.random.default_rng(stable_seed_from_manifest(mp, salt))
    vm_fit = vm10 & dropout_mask_condB()
    spike = rng.random((151, 10)) < 0.04
    sign = np.where(rng.random((151, 10)) < 0.5, -1.0, 1.0)
    amp = 4.5 * sc10[None, :] * sign
    y_in = y10.copy()
    g = spike & fit_rows[:, None] & vm_fit
    g[:, 8] = False
    y_in[g] += amp[g]
    return y_in, vm_fit


def compact_solver_summary(rec_solver: list, fit_solver: dict) -> dict:
    irls = rec_solver
    lsq = [s for v in fit_solver.values() for s in v]
    return {"irls_n": len(irls), "irls_all_converged": all(s["converged"] for s in irls) if irls else None,
            "irls_max_iters": max((s["iters"] for s in irls), default=0),
            "irls_max_grad": max((s["grad_norm"] for s in irls), default=0.0),
            "lsq_n": len(lsq), "lsq_budget_exhausted": int(sum(s["budget_exhausted"] for s in lsq)),
            "lsq_tolerance_reached": int(sum(s["tolerance_reached"] for s in lsq)),
            "lsq_at_bound": int(sum(any(s["at_bound"]) for s in lsq))}
