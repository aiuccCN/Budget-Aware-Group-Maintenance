"""Chapter 4 v014 Physics-Constrained Cross-Condition Neural Propagation Operator.

Implements:
  1. HealthyOperatorNO0: Steady-state-anchored + admission-valve-saturation-aware causal Laguerre/EMA
     zero-bias neural operator mapping pure external load command u(<=t) -> y0_hat(t) on T_151
     (exact constant-load steady-state preservation, zero fault leakage, 0 Simscape runs).
  2. ResidualBranchNet & CrossConditionOperatorSuite:
     Source-dedicated Branch-Trunk neural operators (4 single physical sources + 2 dual interaction pairs)
     decomposed as Kronecker-Ridge linear base + C^inf SiLU residual neural branch in float64,
     paired with 5-knot (1D) and 9-knot (2D) Horner-accelerated shape-preserving cardinal PCHIP trunks.
     Hard physical constraints satisfied identically:
       - Exact Zero-Health: d_s = 0 => Delta y_hat == 0 (cardinal trunk vanishes identically at d=0).
       - Exact Nested Dual Consistency: d_1 = 0 or d_2 = 0 => Delta y_int == 0 identically.
       - Exact Causality: t <= t_0 => Delta y_hat(t) == 0 identically (multiplicative causal gate 1_{t > t_0}
         and causal physical-time post-onset forcing filters phi_fault(t; t_0)).
  3. Fast Precomputed Branch-Trunk Inversion (fit_9_candidates_fast_bt):
     Evaluates all Branch matrices ONCE per (operating condition, onset grid) in a single batched GPU pass,
     reducing 9-candidate nonlinear least squares + exact analytical Jacobians to microsecond L1-cached
     matrix-vector products + pure-Horner cubic trunk evaluation.
  4. Same-Information Non-Neural Controls:
       - MG-ACT-LinOp1: Exact same causal operating/forcing features & cardinal trunk, Ridge linear readout.
       - MG-ACT-NearestBank1: Nearest training template (by u(t) L2 distance) PCHIP perturbation transfer.
"""
from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys
_base = str(_Path(__file__).resolve().parents[2])
if _base not in _sys.path:
    _sys.path.insert(0, _base)
import simulation_paths as _sp


import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares, minimize
import torch
import torch.nn as nn

sys.dont_write_bytecode = True

V014_ROOT = _sp.CODE / "operator"
V11C4 = _sp.CODE / "fit"
if str(V014_ROOT) not in sys.path:
    sys.path.insert(0, str(V014_ROOT))
if str(V11C4) not in sys.path:
    sys.path.insert(0, str(V11C4))

from v014_common.guard import assert_v014_writable  # noqa: E402
import c4v011_fit as Fit  # noqa: E402

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
T_151 = Fit.T_151.copy()
PHYS_SOURCES = ("RH_heat", "LP_eta", "LP_flow", "RH_resistance")
DUAL_PAIRS = (("RH_heat", "LP_eta"), ("LP_flow", "LP_eta"))
SEEDS_DEFAULT = (17, 29, 43)

ONSET_GRID_3 = (2250.0, 4500.0, 6750.0)
ONSET_GRID_7 = (1500.0, 3000.0, 4500.0, 6000.0, 7500.0, 9000.0, 10500.0)

# Canonical normalized severity grids matching Simscape collocation knots:
# Decrease knots [0.64, 0.712, 0.784, 0.856, 0.928, 1.0] -> d = (1 - theta)/0.4 = [0.90, 0.72, 0.54, 0.36, 0.18, 0.0]
# Increase knots [1.0, 1.072, 1.144, 1.216, 1.288, 1.36] -> d = (theta - 1)/0.4 = [0.0, 0.18, 0.36, 0.54, 0.72, 0.90]
D_KNOTS_1D_ASC = np.array([0.0, 0.18, 0.36, 0.54, 0.72, 0.90], dtype=np.float64)
D_KNOTS_2D_ASC = np.array([0.0, 0.30, 0.60, 0.90], dtype=np.float64)

_P1D_VEC = PchipInterpolator(D_KNOTS_1D_ASC, np.eye(6, dtype=np.float64)[:, 1:], axis=0, extrapolate=True)
_C1D = np.transpose(_P1D_VEC.c, (1, 0, 2)).copy()  # (5_intervals, 4_deg, 5_basis)

_P2D_VEC = PchipInterpolator(D_KNOTS_2D_ASC, np.eye(4, dtype=np.float64)[:, 1:], axis=0, extrapolate=True)
_C2D = np.transpose(_P2D_VEC.c, (1, 0, 2)).copy()  # (3_intervals, 4_deg, 3_basis)


# ==============================================================================
# 1. Exact Horner-Accelerated Shape-Preserving Cardinal Trunk Basis
# ==============================================================================
def trunk_1d_horner(d: float) -> tuple[np.ndarray, np.ndarray]:
    """Returns (T_1d(d) [5], dT_1d/dd(d) [5]); T_1d(0.0) == 0 identically."""
    i = 0 if d < 0.18 else (1 if d < 0.36 else (2 if d < 0.54 else (3 if d < 0.72 else 4)))
    s = d - D_KNOTS_1D_ASC[i]
    c0, c1, c2, c3 = _C1D[i]
    val = ((c0 * s + c1) * s + c2) * s + c3
    der = (3.0 * c0 * s + 2.0 * c1) * s + c2
    return val, der


def trunk_2d_horner(d1: float, d2: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (T_2d(d1, d2) [9], dT_2d/dd1 [9], dT_2d/dd2 [9]); identically 0 if d1==0 or d2==0."""
    i1 = 0 if d1 < 0.30 else (1 if d1 < 0.60 else 2)
    s1 = d1 - D_KNOTS_2D_ASC[i1]
    a0, a1, a2, a3 = _C2D[i1]
    v1 = ((a0 * s1 + a1) * s1 + a2) * s1 + a3
    dv1 = (3.0 * a0 * s1 + 2.0 * a1) * s1 + a2

    i2 = 0 if d2 < 0.30 else (1 if d2 < 0.60 else 2)
    s2 = d2 - D_KNOTS_2D_ASC[i2]
    b0, b1, b2, b3 = _C2D[i2]
    v2 = ((b0 * s2 + b1) * s2 + b2) * s2 + b3
    dv2 = (3.0 * b0 * s2 + 2.0 * b1) * s2 + b2

    val = (v1[:, None] * v2[None, :]).ravel()
    dt_d1 = (dv1[:, None] * v2[None, :]).ravel()
    dt_d2 = (v1[:, None] * dv2[None, :]).ravel()
    return val, dt_d1, dt_d2


def theta_to_d(src: str, theta_val: float) -> float:
    return (theta_val - 1.0) / 0.40 if src == "RH_resistance" else (1.0 - theta_val) / 0.40


def dtheta_dd_sign(src: str) -> float:
    return +2.5 if src == "RH_resistance" else -2.5


# ==============================================================================
# 2. Causal Operating & Post-Onset Physical Forcing Features
# ==============================================================================
def smoothstep_profile(t: np.ndarray, onset_s: float, end_s: float = 15000.0) -> tuple[np.ndarray, np.ndarray]:
    dur = max(end_s - float(onset_s), 100.0)
    xi = np.clip((t - float(onset_s)) / dur, 0.0, 1.0)
    r = 3.0 * xi * xi - 2.0 * xi * xi * xi
    dr = np.where((t > float(onset_s)) & (t < end_s), 6.0 * xi * (1.0 - xi) * (10000.0 / dur), 0.0)
    return r, dr


def fault_forcing_features(onset_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Causal physical-time post-onset forcing encoding phi_fault(t; t_0) in R^{151 x 9} and gate 1_{t > t_0}."""
    r, dr = smoothstep_profile(T_151, onset_s)
    r_col = r[:, None]
    cols = [r_col, (r ** 2)[:, None], dr[:, None]]
    for tau in (60.0, 180.0, 500.0, 1400.0, 3500.0, 7500.0):
        em = np.zeros_like(r_col)
        a = float(np.exp(-100.0 / tau))
        for t in range(1, 151):
            em[t] = a * em[t - 1] + (1.0 - a) * r_col[t]
        cols.append(em)
    gate = (T_151 > float(onset_s) + 1e-9).astype(np.float64)[:, None]
    return np.concatenate(cols, axis=-1) * gate, gate


def build_u_only_features(u_batch: np.ndarray, u_sat: float) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal transient feature bank on external load command u(t); identically 0 for any constant u(t)."""
    ut = np.minimum(u_batch, u_sat)
    B, T = ut.shape
    du = np.zeros_like(ut)
    du[:, 1:] = np.diff(ut, axis=1)
    hps = [du * 20.0]
    for tau in (40.0, 90.0, 200.0, 450.0, 1000.0, 2200.0, 5000.0):
        a = float(np.exp(-100.0 / tau))
        em1 = np.empty_like(ut); em1[:, 0] = ut[:, 0]
        for t in range(1, T):
            em1[:, t] = a * em1[:, t - 1] + (1.0 - a) * ut[:, t]
        em2 = np.empty_like(ut); em2[:, 0] = ut[:, 0]
        for t in range(1, T):
            em2[:, t] = a * em2[:, t - 1] + (1.0 - a) * em1[:, t]
        hps.append((ut - em1) * 20.0)
        hps.append((em1 - em2) * 20.0)
    H = np.stack(hps, axis=-1)  # (B, 151, 15)
    lvl = (ut - 1.15)[:, :, None] * 10.0
    sat_prox = np.maximum(0.0, ut - 1.14)[:, :, None] * 20.0
    return ut, np.concatenate([H, H * lvl, H * sat_prox], axis=-1)  # (B, 151, 45)


def build_h_op(u_151: np.ndarray, y0_151: np.ndarray, op_cal: dict) -> np.ndarray:
    """Strictly causal operating-state trajectory features h_op(t) in R^{151 x 17} from (u(<=t), y0(<=t))."""
    u_sat = float(op_cal["u_sat"])
    sc0 = np.asarray(op_cal["sc0"], dtype=np.float64)
    W_ss = np.asarray(op_cal["W_ss"], dtype=np.float64)
    y0_mean = np.asarray(op_cal["y0_mean"], dtype=np.float64)
    y0_std = np.asarray(op_cal["y0_std"], dtype=np.float64)

    ut = np.minimum(u_151, u_sat)
    du_lvl = (ut - 1.15) * 10.0
    headroom_static = (u_sat - ut) * 15.0
    excess_sat = np.maximum(0.0, u_151 - u_sat) * 20.0
    u_emas = []
    for tau in (100.0, 400.0, 1600.0):
        a = float(np.exp(-100.0 / tau))
        em = np.empty_like(ut); em[0] = ut[0]
        for t in range(1, 151):
            em[t] = a * em[t - 1] + (1.0 - a) * ut[t]
        u_emas.append((ut - em) * 15.0)
    y0_n = y0_151 / sc0[None, :]
    y0_z = (y0_n - y0_mean[None, :]) / y0_std[None, :]
    ss_n = np.stack([np.ones_like(ut), ut - 1.15, (ut - 1.15) ** 2], axis=-1) @ W_ss
    dyn_dev = (y0_n - ss_n) / y0_std[None, :]
    return np.column_stack([
        du_lvl, du_lvl ** 2, headroom_static, excess_sat,
        *u_emas, y0_z[:, [0, 1, 4, 6, 7, 8]], dyn_dev[:, [0, 1, 7, 8]]
    ])


# ==============================================================================
# 3. Neural Network Modules & Adam + SciPy L-BFGS-B Numerical Optimizer
# ==============================================================================
class ZeroBiasHealthyNet(nn.Module):
    """Maps causal transient features X_u -> dynamic residual y_dyn(t) in R^10; zero bias => f(0) == 0 identically."""
    def __init__(self, d_in: int, hid: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hid, bias=False, dtype=torch.float64),
            nn.Tanh(),
            nn.Linear(hid, hid, bias=False, dtype=torch.float64),
            nn.Tanh(),
            nn.Linear(hid, 10, bias=False, dtype=torch.float64),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualBranchNet(nn.Module):
    """Kronecker-Ridge Linear Base + C^inf SiLU Residual MLP Branch in float64."""
    def __init__(self, d_in: int, m_knots: int, W_lin_init: np.ndarray, hid: int = 48):
        super().__init__()
        self.m_knots = m_knots
        self.hid = hid
        self.register_buffer("W_lin", torch.tensor(W_lin_init.reshape(1 + d_in, m_knots * 10), dtype=torch.float64))
        self.mlp = nn.Sequential(
            nn.Linear(d_in, hid, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(hid, hid, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(hid, m_knots * 10, dtype=torch.float64),
        )
        nn.init.normal_(self.mlp[-1].weight, mean=0.0, std=1e-4)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x_in: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        x_aug = torch.cat([gate, x_in], dim=-1)
        out = x_aug @ self.W_lin + self.mlp(x_in) * gate
        return out.view(*x_in.shape[:-1], self.m_knots, 10)


def _flatten_params(params: list[nn.Parameter]) -> np.ndarray:
    return np.concatenate([p.detach().cpu().numpy().ravel() for p in params]).astype(np.float64, copy=True)


def _assign_params(params: list[nn.Parameter], flat: np.ndarray) -> None:
    offset = 0
    for p in params:
        n = p.numel()
        chunk = torch.from_numpy(flat[offset:offset + n].reshape(p.shape)).to(device=p.device, dtype=p.dtype)
        p.data.copy_(chunk)
        offset += n


def _flatten_grads(params: list[nn.Parameter]) -> np.ndarray:
    return np.concatenate([
        (p.grad.detach().cpu().numpy().ravel() if p.grad is not None else np.zeros(p.numel(), dtype=np.float64))
        for p in params
    ]).astype(np.float64, copy=True)


def optimize_adam_then_scipy_lbfgs(
    model: nn.Module,
    params: list[nn.Parameter],
    data_loss_fn,
    val_metric_fn,
    wd_per_param: float,
    adam_epochs: int = 350,
    adam_lr: float = 2.5e-3,
    lbfgs_maxiter: int = 500,
    log_every: int = 25,
) -> tuple[dict[str, Any], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Minimizes exact smooth C^inf regularized objective:
         J(psi) = data_loss_fn() + 0.5 * wd_per_param * ||psi||_2^2
    using Adam + CosineAnnealingLR warmup followed by SciPy L-BFGS-B (gtol=1e-11, ftol=0.0) in float64.
    Logs full optimization trajectory and returns (audit_dict, adam_best_state, lbfgs_final_state).
    """
    t0 = time.perf_counter()
    n_params = int(sum(p.numel() for p in params))

    def reg_obj():
        reg = sum(p.square().sum() for p in params)
        return data_loss_fn() + 0.5 * wd_per_param * reg

    # Initial diagnostics
    model.zero_grad()
    l_init = reg_obj()
    l_init.backward()
    init_obj = float(l_init.item())
    init_grad_l2 = float(np.linalg.norm(_flatten_grads(params)))

    opt = torch.optim.Adam(params, lr=adam_lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=adam_epochs, eta_min=1e-4)

    curve = []
    best_adam_val = 1e18
    best_adam_ep = 0
    best_adam_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for ep in range(1, adam_epochs + 1):
        model.train()
        opt.zero_grad()
        loss = reg_obj()
        loss.backward()
        g_norm = float(np.linalg.norm(_flatten_grads(params))) if (ep % log_every == 0 or ep == 1 or ep == adam_epochs) else None
        opt.step()
        sch.step()
        if ep % log_every == 0 or ep == 1 or ep == adam_epochs:
            model.eval()
            with torch.no_grad():
                d_loss = float(data_loss_fn().item())
                v_met = float(val_metric_fn())
            curve.append({
                "stage": "adam", "step": ep, "reg_obj": float(loss.item()),
                "data_loss": d_loss, "val_metric": v_met, "grad_l2": g_norm,
            })
            if v_met < best_adam_val:
                best_adam_val = v_met
                best_adam_ep = ep
                best_adam_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    x_after_adam = _flatten_params(params)
    model.zero_grad()
    la = reg_obj(); la.backward()
    adam_end_obj = float(la.item())
    adam_end_grad = float(np.linalg.norm(_flatten_grads(params)))

    # Stage 2: SciPy L-BFGS-B polish in IEEE-754 float64
    lbfgs_steps = [0]

    def fun_and_grad(x_flat: np.ndarray) -> tuple[float, np.ndarray]:
        _assign_params(params, x_flat)
        model.train()
        model.zero_grad()
        l_val = reg_obj()
        l_val.backward()
        g_flat = _flatten_grads(params)
        return float(l_val.item()), g_flat

    def lbfgs_callback(xk: np.ndarray):
        lbfgs_steps[0] += 1
        if lbfgs_steps[0] % 25 == 0:
            _assign_params(params, xk)
            model.zero_grad()
            lv = reg_obj(); lv.backward()
            gn = float(np.linalg.norm(_flatten_grads(params)))
            model.eval()
            with torch.no_grad():
                dl = float(data_loss_fn().item())
                vm = float(val_metric_fn())
            curve.append({
                "stage": "lbfgs", "step": adam_epochs + lbfgs_steps[0],
                "reg_obj": float(lv.item()), "data_loss": dl, "val_metric": vm, "grad_l2": gn,
            })

    res_opt = minimize(
        fun_and_grad,
        x_after_adam,
        method="L-BFGS-B",
        jac=True,
        callback=lbfgs_callback,
        options={"gtol": 1e-11, "ftol": 0.0, "maxiter": lbfgs_maxiter, "maxfun": lbfgs_maxiter * 3, "maxcor": 50},
    )
    _assign_params(params, res_opt.x)
    model.zero_grad()
    lf = reg_obj(); lf.backward()
    final_grad_vec = _flatten_grads(params)
    final_grad_l2 = float(np.linalg.norm(final_grad_vec))
    final_grad_inf = float(np.max(np.abs(final_grad_vec)))
    final_obj = float(lf.item())
    rel_param_change = float(np.linalg.norm(res_opt.x - x_after_adam) / max(np.linalg.norm(res_opt.x), 1e-12))

    model.eval()
    with torch.no_grad():
        final_data_loss = float(data_loss_fn().item())
        final_val_metric = float(val_metric_fn())

    curve.append({
        "stage": "lbfgs_final", "step": adam_epochs + int(res_opt.nit),
        "reg_obj": final_obj, "data_loss": final_data_loss, "val_metric": final_val_metric, "grad_l2": final_grad_l2,
    })
    lbfgs_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    audit = {
        "n_params": n_params,
        "wd_per_param": float(wd_per_param),
        "init_reg_obj": init_obj,
        "init_grad_l2": init_grad_l2,
        "adam_epochs": adam_epochs,
        "adam_end_reg_obj": adam_end_obj,
        "adam_end_grad_l2": adam_end_grad,
        "adam_best_epoch": best_adam_ep,
        "adam_best_val_metric": best_adam_val,
        "lbfgs_nit": int(res_opt.nit),
        "lbfgs_nfev": int(res_opt.nfev),
        "lbfgs_status": int(res_opt.status),
        "lbfgs_message": str(res_opt.message),
        "lbfgs_rel_param_step_from_adam": rel_param_change,
        "final_reg_obj": final_obj,
        "final_data_loss": final_data_loss,
        "final_grad_l2": final_grad_l2,
        "final_grad_inf": final_grad_inf,
        "stationary_grad_l2_le_1e5": bool(final_grad_l2 <= 1e-5),
        "final_val_metric": final_val_metric,
        "elapsed_s": time.perf_counter() - t0,
        "curve": curve,
    }
    return audit, best_adam_state, lbfgs_state


# ==============================================================================
# 4. Precomputed Condition Surrogate Banks & Fast Analytical-Jacobian Inversion
# ==============================================================================
class CardinalBranchTrunkBank:
    """Drop-in bank evaluator backed by precomputed Branch tensors B1 (151, 10, 5) & B2 (151, 10, 9)."""
    def __init__(self, healthy_10: np.ndarray, B1: dict, B2: dict, onsets: tuple[float, ...], precompute_s: float = 0.0):
        self.healthy_10 = np.asarray(healthy_10, dtype=np.float64)
        self.B1 = B1
        self.B2 = B2
        self.onsets = tuple(float(x) for x in onsets)
        self.precompute_s = float(precompute_s)

    def predict(self, theta: dict, onset_s: float) -> np.ndarray:
        active = {k: float(v) for k, v in theta.items() if k in Fit.PHYS_BOUNDS and abs(float(v) - 1.0) > 1e-13}
        if not active:
            return self.healthy_10.copy()
        if len(active) == 1:
            src, val = next(iter(active.items()))
            t_vec, _ = trunk_1d_horner(theta_to_d(src, val))
            return self.healthy_10 + (self.B1[(onset_s, src)] @ t_vec)
        if set(active) == {"RH_heat", "LP_eta"}:
            s1, s2 = "RH_heat", "LP_eta"
        elif set(active) == {"LP_flow", "LP_eta"}:
            s1, s2 = "LP_flow", "LP_eta"
        else:
            raise KeyError(str(active))
        d1 = theta_to_d(s1, active[s1])
        d2 = theta_to_d(s2, active[s2])
        v1, _ = trunk_1d_horner(d1)
        v2, _ = trunk_1d_horner(d2)
        v12, _, _ = trunk_2d_horner(d1, d2)
        return self.healthy_10 + (self.B1[(onset_s, s1)] @ v1) + (self.B1[(onset_s, s2)] @ v2) + (self.B2[(onset_s, s1, s2)] @ v12)


class NearestTransferBank:
    """Static nearest-training-template PCHIP perturbation transfer control onto target healthy_10."""
    def __init__(self, healthy_10: np.ndarray, ref_fb: Fit.FastCollocationBank151, nearest_key: tuple[str, int]):
        self.healthy_10 = np.asarray(healthy_10, dtype=np.float64)
        self.ref_fb = ref_fb
        self.nearest_key = nearest_key
        self.onsets = ref_fb.onsets
        self.precompute_s = 0.0

    def predict(self, theta: dict, onset_s: float) -> np.ndarray:
        return self.healthy_10 + (self.ref_fb.predict(theta, onset_s) - self.ref_fb.healthy_10)


def predict_healthy_no0(u_151: np.ndarray, healthy_bundle: dict, device: torch.device = DEVICE) -> tuple[np.ndarray, float]:
    """Predicts y0_hat(t) [151, 10] purely from external command u(t) [151] using the 3-seed NO0 ensemble."""
    t0 = time.perf_counter()
    u_sat = float(healthy_bundle["u_sat"])
    W_ss = np.asarray(healthy_bundle["W_ss"], dtype=np.float64)
    sc0 = np.asarray(healthy_bundle["sc0"], dtype=np.float64)
    hid = int(healthy_bundle["hid"])
    ut, X_u = build_u_only_features(u_151[None, :], u_sat)
    ss = (np.stack([np.ones_like(ut), ut - 1.15, (ut - 1.15) ** 2], axis=-1) @ W_ss)[0]

    Xt = torch.tensor(X_u, dtype=torch.float64, device=device)
    preds = []
    with torch.no_grad():
        for st in healthy_bundle["seed_states"]:
            net = ZeroBiasHealthyNet(X_u.shape[-1], hid=hid).to(device)
            net.load_state_dict({k: v.to(device=device, dtype=torch.float64) for k, v in st.items()})
            net.eval()
            preds.append(net(Xt).cpu().numpy()[0])
    y0_hat = (ss + np.mean(preds, axis=0)) * sc0[None, :]
    return y0_hat, time.perf_counter() - t0


def build_surrogate_bank_from_bundle(
    bundle: dict,
    u_151: np.ndarray,
    y0_151: np.ndarray,
    mode: str,
    onsets: tuple[float, ...] = ONSET_GRID_3,
    device: torch.device = DEVICE,
    extra_precompute_s: float = 0.0,
) -> CardinalBranchTrunkBank:
    """Evaluates Branch tensors B1 and B2 across all onsets in a single batched pass."""
    t0 = time.perf_counter()
    op_cal = bundle["op_cal"]
    sc0 = np.asarray(op_cal["sc0"], dtype=np.float64)
    x_mean = np.asarray(bundle["x_mean"], dtype=np.float64)
    x_std = np.asarray(bundle["x_std"], dtype=np.float64)
    hop = build_h_op(u_151, y0_151, op_cal)

    Xl, Gl = [], []
    for ons in onsets:
        phi, gate = fault_forcing_features(ons)
        Xl.append(((np.concatenate([hop, phi], axis=-1) - x_mean[None, :]) / x_std[None, :]) * gate)
        Gl.append(gate)
    X_all = np.stack(Xl)  # (O, 151, d_in)
    G_all = np.stack(Gl)  # (O, 151, 1)
    d_in = X_all.shape[-1]

    B1, B2 = {}, {}
    if mode == "neural":
        Xt = torch.tensor(X_all, dtype=torch.float64, device=device)
        Gt = torch.tensor(G_all, dtype=torch.float64, device=device)
        with torch.no_grad():
            for src in PHYS_SOURCES:
                spec = bundle["sub_1d"][src]
                sig = float(spec["sigma_s"])
                W_lin = np.asarray(spec["lin_W"], dtype=np.float64)
                hid = int(spec["hid"])
                preds = []
                for st in spec["seed_states"]:
                    net = ResidualBranchNet(d_in, 5, W_lin, hid=hid).to(device)
                    net.load_state_dict({k: v.to(device=device, dtype=torch.float64) for k, v in st.items()})
                    net.eval()
                    preds.append(net(Xt, Gt).cpu().numpy())
                ens_phys = np.transpose(np.mean(preds, axis=0) * sig, (0, 1, 3, 2)) * sc0[None, None, :, None]
                for oi, ons in enumerate(onsets):
                    B1[(float(ons), src)] = ens_phys[oi]
            for s1, s2 in DUAL_PAIRS:
                pkey = f"{s1}__{s2}"
                spec = bundle["sub_2d"][pkey]
                sig = float(spec["sigma_s"])
                W_lin = np.asarray(spec["lin_W"], dtype=np.float64)
                hid = int(spec["hid"])
                preds = []
                for st in spec["seed_states"]:
                    net = ResidualBranchNet(d_in, 9, W_lin, hid=hid).to(device)
                    net.load_state_dict({k: v.to(device=device, dtype=torch.float64) for k, v in st.items()})
                    net.eval()
                    preds.append(net(Xt, Gt).cpu().numpy())
                ens_phys = np.transpose(np.mean(preds, axis=0) * sig, (0, 1, 3, 2)) * sc0[None, None, :, None]
                for oi, ons in enumerate(onsets):
                    B2[(float(ons), s1, s2)] = ens_phys[oi]
    elif mode == "linear":
        X_aug = np.concatenate([G_all, X_all], axis=-1)
        for src in PHYS_SOURCES:
            spec = bundle["sub_1d"][src]
            sig = float(spec["sigma_s"])
            W_lin = np.asarray(spec["lin_W"], dtype=np.float64)  # (1+d_in, 5, 10)
            p = np.einsum("otd,dmc->otcm", X_aug, W_lin) * sig * sc0[None, None, :, None]
            for oi, ons in enumerate(onsets):
                B1[(float(ons), src)] = p[oi]
        for s1, s2 in DUAL_PAIRS:
            pkey = f"{s1}__{s2}"
            spec = bundle["sub_2d"][pkey]
            sig = float(spec["sigma_s"])
            W_lin = np.asarray(spec["lin_W"], dtype=np.float64)  # (1+d_in, 9, 10)
            p = np.einsum("otd,dmc->otcm", X_aug, W_lin) * sig * sc0[None, None, :, None]
            for oi, ons in enumerate(onsets):
                B2[(float(ons), s1, s2)] = p[oi]
    else:
        raise ValueError(f"Unsupported surrogate mode: {mode}")

    dt = (time.perf_counter() - t0) + float(extra_precompute_s)
    return CardinalBranchTrunkBank(y0_151, B1, B2, onsets, precompute_s=dt)


def fit_9_candidates_fast_bt(
    bank: CardinalBranchTrunkBank,
    y_full: np.ndarray,
    rec: dict,
    sel_mask: np.ndarray,
    chk_mask: np.ndarray,
    scale_10: np.ndarray,
    rel_pen: dict,
    w_imp: float = 1.0,
    reg_weight: float = 0.01,
    complexity_penalty: float = 0.001,
    onset_grid: tuple[float, ...] = ONSET_GRID_3,
    bias_grid: tuple[float, ...] = Fit.BIAS_ONSET_GRID_S,
    eval_loss: str = "l2",
    f_scale_eval: float = 1.5,
) -> dict:
    """Fast analytical-Jacobian 9-candidate inversion for CardinalBranchTrunkBank.
    Supports both standard L2 select/check NMSE (Cond-A / Cond-B1) and Huber/soft_l1 select/check loss (Cond-B2).
    """
    t0 = time.perf_counter()
    fy = rec["values"]
    w_grid = np.where(rec["observed"], 1.0, np.where(rec["imputed"], float(w_imp), 0.0))
    f_mask = rec["fit"] & np.isfinite(fy) & (w_grid > 0)
    s_mask = sel_mask & np.isfinite(y_full)
    c_mask = chk_mask & np.isfinite(y_full)
    sb = np.broadcast_to(scale_10[None, :], (151, 10))
    f_sc, s_sc, c_sc = sb[f_mask], sb[s_mask], sb[c_mask]
    f_w = np.sqrt(w_grid[f_mask])
    f_scale_inv = f_w / f_sc
    f_obs, s_obs, c_obs = fy[f_mask], y_full[s_mask], y_full[c_mask]
    r0_f = (bank.healthy_10[f_mask] - f_obs) * f_scale_inv
    s_tr = float(scale_10[1])
    bias_bound = 2.0 * s_tr
    w_tr = w_grid[:, 1]
    sqrt_reg = float(np.sqrt(reg_weight))

    B1_w = {(float(ons), src): bank.B1[(float(ons), src)][f_mask] * f_scale_inv[:, None] for ons in onset_grid for src in PHYS_SOURCES}
    B2_w = {(float(ons), s1, s2): bank.B2[(float(ons), s1, s2)][f_mask] * f_scale_inv[:, None] for ons in onset_grid for s1, s2 in DUAL_PAIRS}

    def prof_bias(pred):
        best = None
        for bo in bias_grid:
            a = f_mask[:, 1] & (T_151 >= bo)
            wa = w_tr[a]
            if wa.sum() > 0:
                b = float(np.clip(np.sum(wa * (fy[a, 1] - pred[a, 1])) / (wa.sum() + reg_weight), -bias_bound, bias_bound))
            else:
                b = 0.0
            cur = pred.copy()
            if b != 0.0:
                cur[T_151 >= bo, 1] += b
            rr = (cur[f_mask] - f_obs) * f_scale_inv
            cost = float(np.sum(rr ** 2)) + reg_weight * (b / s_tr) ** 2
            if best is None or cost < best[0]:
                best = (cost, b, bo, cur)
        return best[1], best[2], best[3]

    def _eval_err(res_norm: np.ndarray) -> float:
        if len(res_norm) == 0:
            return float("nan")
        if eval_loss == "l2":
            return float(np.mean(res_norm ** 2))
        if eval_loss == "soft_l1":
            inv_s2 = 1.0 / (f_scale_eval * f_scale_eval)
            return float(np.mean(2.0 * (f_scale_eval ** 2) * (np.sqrt(1.0 + (res_norm ** 2) * inv_s2) - 1.0)))
        raise ValueError(eval_loss)

    rankings, check_errors, solver = [], {}, {}
    for cdef in Fit.CANDIDATE_DEFS:
        cid, phys, has_bias = cdef["id"], cdef["phys"], cdef["bias"]
        n_act = len(phys) + int(has_bias)
        solver[cid] = []
        if not phys and not has_bias:
            yhat, theta, onset = bank.healthy_10, {}, 0.0
        elif not phys:
            b, bo, yhat = prof_bias(bank.healthy_10)
            theta, onset = {"sensor_bias_TR": b, "bias_onset_s": bo}, 0.0
        else:
            lo = np.array([Fit.PHYS_BOUNDS[p][0] for p in phys])
            hi = np.array([Fit.PHYS_BOUNDS[p][1] for p in phys])
            best = None
            for ons in onset_grid:
                ons = float(ons)
                if len(phys) == 1 and not has_bias:
                    p0 = phys[0]
                    Bw = B1_w[(ons, p0)]
                    sgn = dtheta_dd_sign(p0)

                    def res_1d(x):
                        v, _ = trunk_1d_horner(theta_to_d(p0, float(x[0])))
                        return np.r_[r0_f + Bw @ v, sqrt_reg * (x - 1.0)]

                    def jac_1d(x):
                        _, dv = trunk_1d_horner(theta_to_d(p0, float(x[0])))
                        return np.r_[(Bw @ dv) * sgn, sqrt_reg][:, None]

                    lsq = least_squares(res_1d, np.ones(1), jac=jac_1d, bounds=(lo, hi), max_nfev=35, ftol=1e-5, xtol=1e-5, gtol=1e-5)
                elif len(phys) == 2 and not has_bias:
                    p_a, p_b = phys[0], phys[1]  # p_a == "LP_eta", p_b == "RH_heat" or "LP_flow"
                    s1, s2 = p_b, p_a
                    Bw_a = B1_w[(ons, p_a)]
                    Bw_b = B1_w[(ons, p_b)]
                    Bw_int = B2_w[(ons, s1, s2)]
                    sgn_a, sgn_b = dtheta_dd_sign(p_a), dtheta_dd_sign(p_b)

                    def res_2d(x):
                        da = theta_to_d(p_a, float(x[0]))
                        db = theta_to_d(p_b, float(x[1]))
                        va, _ = trunk_1d_horner(da)
                        vb, _ = trunk_1d_horner(db)
                        v12, _, _ = trunk_2d_horner(db, da)
                        return np.r_[r0_f + (Bw_a @ va) + (Bw_b @ vb) + (Bw_int @ v12), sqrt_reg * (x - 1.0)]

                    def jac_2d(x):
                        da = theta_to_d(p_a, float(x[0]))
                        db = theta_to_d(p_b, float(x[1]))
                        _, dva = trunk_1d_horner(da)
                        _, dvb = trunk_1d_horner(db)
                        _, dt_db, dt_da = trunk_2d_horner(db, da)
                        ga = (Bw_a @ dva + Bw_int @ dt_da) * sgn_a
                        gb = (Bw_b @ dvb + Bw_int @ dt_db) * sgn_b
                        J = np.empty((len(r0_f) + 2, 2), dtype=np.float64)
                        J[:-2, 0] = ga; J[:-2, 1] = gb
                        J[-2:, 0] = (sqrt_reg, 0.0); J[-2:, 1] = (0.0, sqrt_reg)
                        return J

                    lsq = least_squares(res_2d, np.ones(2), jac=jac_2d, bounds=(lo, hi), max_nfev=35, ftol=1e-5, xtol=1e-5, gtol=1e-5)
                else:
                    p0 = phys[0]

                    def res_bias(x):
                        p_phys = bank.predict({p0: float(x[0])}, ons)
                        b, _, p_tot = prof_bias(p_phys)
                        return np.r_[(p_tot[f_mask] - f_obs) * f_scale_inv, sqrt_reg * (x - 1.0), sqrt_reg * (b / s_tr)]

                    lsq = least_squares(res_bias, np.ones(1), bounds=(lo, hi), max_nfev=35, ftol=1e-5, xtol=1e-5, gtol=1e-5, diff_step=1e-3)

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
        sel = _eval_err((yhat[s_mask] - s_obs) / s_sc)
        chk = _eval_err((yhat[c_mask] - c_obs) / c_sc)
        rankings.append({
            "id": cid, "sources": list(cdef["sources"]), "score": sel,
            "complexity_penalty": complexity_penalty * n_act,
            "relation_raw_penalty": float(rel_pen.get(cid, 0.0)),
            "theta": theta, "onset_s": onset,
        })
        check_errors[cid] = chk
    return {"rankings_base": rankings, "check_errors": check_errors, "wall_s": time.perf_counter() - t0, "solver": solver}
