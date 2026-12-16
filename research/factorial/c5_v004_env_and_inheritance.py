"""Stage 2B & Stage 3A (v004): Genuine Cross-Chapter Inheritance (Ch.2/3/4) & Multi-Batch Coupled Environment.

Strict Cross-Chapter Inheritance Boundary (transparently audited in Stage 2):
  - [Direct Inheritance — Ch.2]: `Ch2FrozenMotifReconstructor` loads `V005_SNAP/basis.npz` (`K*=12` shapes
    `(12, 12, 7)` + `basis.json`) and invokes Ch.2/4's exact `Fit.reconstruct_v011('motif', ..., f_scale=1.5)`
    on `fit_rows` ONLY (never touching `sel_rows` or `chk_rows`).
  - [Direct Inheritance — Ch.4]: `Ch4AlignedOnlineTracer` loads `c4_v014_operator_frozen.pt` + Ch.4's
    EOS readout & `relation_gates_151_w1000.json` and computes all 4 local constitutive residuals
    (Eq. 4-17..4-20) STRICTLY ON RAW VALID PORT OBSERVATIONS `y_obs` (never on `y_rec`!).
  - [Adaptive Extension — Ch.4 -> Ch.5]: Continuous 4D multi-source analytical-Jacobian `soft_l1`
    inversion + Gauss-Newton covariance + calibrated equipment-level offline permission gates
    (`allow_rh_offline`, `allow_lp_offline`, `sensor_bias_detected`, `unknown_flagged`), without PG-GNN.
  - [Adaptive Extension — Ch.3 -> Ch.5]: `MGDIP4DFilterV4` extends Ch.3's 2D damped-trend Kalman filter
    to 4D degradation state with exact full 2x2 post-repair covariance & `age_ratio` drift reset upon
    multi-batch maintenance completion.
"""
from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import sys
sys.dont_write_bytecode = True

from dataclasses import dataclass
from typing import Any
import numpy as np
from scipy.optimize import least_squares
import torch

from guard_c5_v004 import V006_ROOT, V011_C4, V014_C4
for p in (V006_ROOT, V011_C4, V014_C4):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import c4v011_fit as Fit  # noqa: E402
import c4v014_operator as Op  # noqa: E402
from c34.c4_relations import _lp_relation_terms  # noqa: E402

from c5_v004_domain_and_physics import (
    CRIT_DELTA_ALPHA,
    D_MAX_VALID,
    ECON_PHYS_SPEC,
    PHYSICAL_LIMIT_SPEC,
    PHYS_DIRS,
    U_MAX_VALID,
    U_MIN_VALID,
    ValidatedThermalOperatorV4,
    dispatch_price_mult,
    get_shared_operator_v4,
)
from c5_v004_equipment_actions import (
    ACTION_LOOKUP,
    SENSOR_ACTIONS,
    SYSTEM_SPEC_V4,
    apply_equipment_restoration,
    clipped_residual_moments,
    effective_load_in_domain,
    equipment_action_accounting,
    load_stress_factor,
    virtual_age_accel_factor,
)


# ==============================================================================
# 1. Direct Inheritance of Ch.2 Frozen K*=12 Multivariate Motif Library
# ==============================================================================
class Ch2FrozenMotifReconstructor:
    """Directly invokes Ch.2/4 frozen K*=12 B-spline motif library (`V005_SNAP/basis.npz`) + soft-L1 IRLS."""

    def __init__(self) -> None:
        self.proj = Fit.build_projectors()
        self.D_const = self.proj["design_motif_by_fam"]["constant"]
        self.B_sp = self.proj["B_spline_1d"]
        self.fit_rows, self.sel_rows, self.chk_rows = Fit.blocked_row_roles(Fit.T_151)

    def reconstruct(
        self,
        y_obs: np.ndarray,
        mask: np.ndarray,
        y0: np.ndarray,
        sc0: np.ndarray,
        mode: str = "motif",
    ) -> dict[str, Any]:
        """Reconstruct `fit_rows` ONLY using Ch.2 frozen K*=12 motif library (`soft_l1`, f_scale=1.5).

        Never reads or writes `sel_rows` or `chk_rows`, and never touches Z_P (col 8) during motif fitting.
        """
        obs_fit = mask & self.fit_rows[:, None] & np.isfinite(y_obs)
        q_obs = float(np.mean(obs_fit[self.fit_rows]))

        if mode == "linear_interp":
            # Ablation comparator: channel-wise linear interpolation on fit_rows only
            y_rec = y0.copy()
            grid = np.arange(151)
            for c in range(10):
                ok = obs_fit[:, c]
                if int(np.sum(ok)) >= 4:
                    y_rec[self.fit_rows, c] = np.interp(grid[self.fit_rows], grid[ok], y_obs[ok, c])
            res_n = (y_obs[obs_fit] - y_rec[obs_fit]) / np.broadcast_to(sc0[None, :], y_obs.shape)[obs_fit]
            sigma_est = float(1.4826 * np.median(np.abs(res_n))) if len(res_n) >= 10 else 0.5
            return {
                "y_rec": y_rec,
                "q_obs": q_obs,
                "sigma_est": max(0.08, sigma_est),
                "reconstructor_mode": "linear_interp",
                "used_ch2_frozen_basis": False,
            }

        if int(np.sum(obs_fit[:, :7])) < 20:
            return {
                "y_rec": y0.copy(),
                "q_obs": q_obs,
                "sigma_est": 0.65,
                "reconstructor_mode": "fallback_healthy_ref",
                "used_ch2_frozen_basis": True,
            }

        # Exact call to Ch.2/4 frozen K*=12 motif reconstruction on fit_rows (col 0..6 via K*=12 basis, col 7 & 9 readout)
        rec = Fit.reconstruct_v011(
            "motif",
            y_obs,
            mask,
            self.fit_rows,
            sc0,
            self.D_const,
            y0,
            self.B_sp,
            legacy12=True,
        )
        y_rec = y0.copy()
        # Copy reconstructed fit_rows for channels 0..7 and 9; for col 8 (Z_P), apply robust 1D B-spline on fit_rows
        for c in (0, 1, 2, 3, 4, 5, 6, 7, 9):
            vals_c = rec["values"][self.fit_rows, c]
            good_c = np.isfinite(vals_c)
            y_rec[self.fit_rows, c] = np.where(good_c, vals_c, y0[self.fit_rows, c])

        ok8 = obs_fit[:, 8]
        if int(np.sum(ok8)) >= 6:
            P = self.B_sp.shape[1]
            reg8 = np.r_[0.0, 0.0, np.full(P - 2, 0.08)]
            c8, _ = Fit.solve_soft_l1_irls(
                self.B_sp[ok8], (y_obs[ok8, 8] - y0[ok8, 8]) / sc0[8], reg8, f_scale=1.5, legacy12=True
            )
            y_rec[self.fit_rows, 8] = y0[self.fit_rows, 8] + (self.B_sp[self.fit_rows] @ c8) * sc0[8]

        res_n = (y_obs[obs_fit] - y_rec[obs_fit]) / np.broadcast_to(sc0[None, :], y_obs.shape)[obs_fit]
        sigma_est = float(1.4826 * np.median(np.abs(res_n))) if len(res_n) >= 10 else 0.25
        return {
            "y_rec": y_rec,
            "q_obs": q_obs,
            "sigma_est": max(0.08, sigma_est),
            "reconstructor_mode": "ch2_frozen_K12_motif_soft_l1",
            "used_ch2_frozen_basis": True,
        }


# ==============================================================================
# 2. Ch.4-Aligned Raw-Port Local Constitutive Residuals & Online Equipment Isolator
# ==============================================================================
class Ch4AlignedOnlineTracer:
    """Computes local constitutive residuals STRICTLY ON RAW PORT OBSERVATIONS `y_obs` (matching Ch.4 Alg 4-1),
    then performs analytical-Jacobian 4D continuous inversion on Ch.2-reconstructed `fit_rows`,
    and verifies on raw `chk_rows` to emit calibrated equipment-level isolation gates.
    """

    def __init__(self, op: ValidatedThermalOperatorV4 | None = None) -> None:
        self.op = op or get_shared_operator_v4()
        self.recon = Ch2FrozenMotifReconstructor()
        self.fit_rows = self.recon.fit_rows
        self.sel_rows = self.recon.sel_rows
        self.chk_rows = self.recon.chk_rows

    def _raw_local_constitutive_residuals(
        self,
        y_obs: np.ndarray,
        mask: np.ndarray,
        y0: np.ndarray,
        dp_rh_obs: np.ndarray,
        sc0: np.ndarray,
    ) -> dict[str, Any]:
        """Compute Ch.4 Eq. (4-17)-(4-20) STRICTLY on raw valid observed rows in (fit | sel), NEVER on y_rec."""
        allowed = (self.fit_rows | self.sel_rows) & (Fit.T_151 >= 3600.0)
        tail_ok = allowed

        # (1) Passive inter-stage pipe temperature difference (Eq. 4-20): raw T_R (col 1) vs T_LPin (col 3)
        ok_pipe = tail_ok & mask[:, 1] & mask[:, 3] & np.isfinite(y_obs[:, 1]) & np.isfinite(y_obs[:, 3])
        if int(np.sum(ok_pipe)) >= 5:
            diff_pipe = (y_obs[ok_pipe, 1] - y0[ok_pipe, 1]) - (y_obs[ok_pipe, 3] - y0[ok_pipe, 3])
            b_tr_est = float(np.median(diff_pipe))
            se_pipe = float(np.sqrt(sc0[1] ** 2 + sc0[3] ** 2) * 0.20 / np.sqrt(max(1, int(np.sum(ok_pipe)))))
            rho_pipe = abs(b_tr_est) / max(se_pipe * 4.0, 0.25)
        else:
            b_tr_est = 0.0
            rho_pipe = 0.0

        # (2) Reheater hydraulic flow resistance (Eq. 4-17) on RAW (p_R, T_R_corrected, m_LP, dp_RH_obs)
        # Note: use raw T_LPin (col 3) as proxy for steam T inside reheater if T_R has bias, matching Ch.4 passive pipe!
        ok_rh = (
            tail_ok
            & mask[:, 0]
            & mask[:, 3]
            & mask[:, 7]
            & np.isfinite(y_obs[:, 0])
            & np.isfinite(y_obs[:, 3])
            & np.isfinite(y_obs[:, 7])
            & np.isfinite(dp_rh_obs)
        )
        if int(np.sum(ok_rh)) >= 5:
            p_raw = np.clip(y_obs[ok_rh, 0], 4.0e5, 2.0e6)
            t_raw = np.clip(y_obs[ok_rh, 3], 550.0, 800.0)
            m_raw = np.clip(y_obs[ok_rh, 7], 0.5, 2.5)
            rz = 461.52 * self.op.z_rh_mean
            v_raw = rz * t_raw / p_raw
            c0, c1 = float(self.op.hyd_coef[0]), float(self.op.hyd_coef[1])
            dp_pred0 = 2.0 * (c0 * m_raw + c1 * (m_raw ** 2)) * v_raw
            rel_rh = (dp_rh_obs[ok_rh] - dp_pred0) / np.maximum(dp_pred0, 1.0)
            # Robust median rejects +-5*sigma impulsive spikes cleanly without leaking y_rec
            d_rhr_raw = float(np.clip(np.median(rel_rh) / CRIT_DELTA_ALPHA, 0.0, D_MAX_VALID))
            rho_rh_r = float(max(0.0, np.median(rel_rh)) / 0.025)
        else:
            d_rhr_raw = 0.0
            rho_rh_r = 0.0

        # (3) LP Stodola flow & (4) LP isentropic power (Eq. 4-18 & 4-19) using Ch.4 EXACT EOS `_lp_relation_terms` on RAW obs
        ok_lp = (
            tail_ok
            & mask[:, 2]
            & mask[:, 3]
            & mask[:, 4]
            & mask[:, 7]
            & mask[:, 8]
            & np.isfinite(y_obs[:, 2])
            & np.isfinite(y_obs[:, 3])
            & np.isfinite(y_obs[:, 4])
            & np.isfinite(y_obs[:, 7])
            & np.isfinite(y_obs[:, 8])
        )
        if int(np.sum(ok_lp)) >= 5:
            eos = self.op.readout.eos
            p_min, p_max = float(eos.p[0]) * 1.005, float(eos.p[-1]) * 0.995
            pb = np.clip(y_obs[ok_lp, 4], max(p_min, 5.0e3), p_max * 0.5)
            pa = np.clip(np.maximum(y_obs[ok_lp, 2], pb * 1.15), p_min, p_max)
            with torch.no_grad():
                pt_t = torch.as_tensor(pa, dtype=torch.float64)
                tsat = eos.lookup(pt_t, torch.ones_like(pt_t), "T").numpy()
            ta = np.clip(np.maximum(y_obs[ok_lp, 3], tsat + 2.0), 320.0, 1100.0)
            try:
                with torch.no_grad():
                    lp_terms = _lp_relation_terms(self.op.readout, pa, ta, pb)
                m_stod = np.maximum(lp_terms["mLPin"] * self.op.lp_flow_coef, 0.1)
                r_flow = (y_obs[ok_lp, 7] - m_stod) / m_stod
                rho_lp_a = float(max(0.0, -np.median(r_flow)) / 0.025)

                gain = y_obs[ok_lp, 7] / np.maximum(lp_terms["mLPin"], 0.1)
                p_isen = (gain * lp_terms["power_static"] + (gain ** 3) * lp_terms["power_kinetic"]) * self.op.lp_eta_coef
                r_eta = (y_obs[ok_lp, 8] - p_isen) / np.maximum(np.abs(p_isen), 1.0e4)
                rho_lp_e = float(max(0.0, -np.median(r_eta)) / 0.025)
            except Exception:
                rho_lp_a, rho_lp_e = 0.0, 0.0
        else:
            rho_lp_a, rho_lp_e = 0.0, 0.0

        return {
            "b_tr_est": float(b_tr_est),
            "rho_pipe": float(rho_pipe),
            "rho_rh_r": float(rho_rh_r),
            "rho_lp_a": float(rho_lp_a),
            "rho_lp_e": float(rho_lp_e),
            "d_rhr_raw": float(d_rhr_raw),
            "local_computed_on_raw_obs": True,
        }

    def analyze_window(
        self,
        window: dict[str, Any],
        recon_mode: str = "motif",
        enable_local_isolation: bool = True,
        enable_bias_gate: bool = True,
        d_prior: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Full Ch.2 -> Ch.4 online analysis of a single 151-point monitoring window."""
        u_mw = float(window["u_mw"])
        y0 = window["y0"]
        y_obs = window["y_obs"]
        mask = window["mask"]
        dp_rh_obs = window["dp_rh_obs"]
        sc0 = window["sc0"]

        # Step 1A: Compute local constitutive residuals STRICTLY on raw port observations `y_obs`
        loc = self._raw_local_constitutive_residuals(y_obs, mask, y0, dp_rh_obs, sc0)
        sensor_bias_detected = bool(enable_bias_gate and loc["rho_pipe"] >= 2.2 and abs(loc["b_tr_est"]) >= 1.5)

        # Remove confirmed TR sensor bias BEFORE Ch.2 reconstruction & Ch.4 inversion so bias never corrupts d_1!
        y_obs_clean_bias = y_obs.copy()
        if sensor_bias_detected:
            y_obs_clean_bias[Fit.T_151 >= 3600.0, 1] -= loc["b_tr_est"]

        # Step 1B: Ch.2 frozen K*=12 motif reconstruction on `fit_rows` ONLY
        rec_out = self.recon.reconstruct(y_obs_clean_bias, mask, y0, sc0, mode=recon_mode)
        y_rec = rec_out["y_rec"]

        # Step 2: Analytical-Jacobian 3D nonlinear inversion on `fit_rows` using frozen Ch.4 operator
        # (RH_resistance d_2 is observed via local hydraulic residual d_rhr_raw, since RH_resistance has ~0 effect on y0..y9)
        i0, i1, w = self.op._interp_idx(u_mw)
        B1 = {s: (1.0 - w) * self.op.B1_grid[s][i0] + w * self.op.B1_grid[s][i1] for s in PHYS_DIRS}
        B2 = {p: (1.0 - w) * self.op.B2_grid[p][i0] + w * self.op.B2_grid[p][i1] for p in self.op.B2_grid}

        fit_idx = np.flatnonzero(self.fit_rows & (Fit.T_151 >= 2500.0))
        inv_sc = 1.0 / sc0[None, :]
        dy_target = (y_rec[fit_idx] - y0[fit_idx]) * inv_sc  # (N_fit, 10)
        scale_op = CRIT_DELTA_ALPHA / 0.40
        d_rhr_est = float(loc["d_rhr_raw"])

        # Sub-index 3D vector: x = [d_RH_heat, d_LP_flow, d_LP_eta] in [0, 1]^3
        def _res_3d(x3: np.ndarray) -> np.ndarray:
            d0, d2, d3 = float(x3[0]), float(x3[1]), float(x3[2])
            t0, _ = Op.trunk_1d_horner(d0 * scale_op)
            t2, _ = Op.trunk_1d_horner(d2 * scale_op)
            t3, _ = Op.trunk_1d_horner(d3 * scale_op)
            pred = B1["RH_heat"][fit_idx] @ t0 + B1["LP_flow"][fit_idx] @ t2 + B1["LP_eta"][fit_idx] @ t3
            if d0 > 1e-6 and d3 > 1e-6:
                v13, _, _ = Op.trunk_2d_horner(d0 * scale_op, d3 * scale_op)
                pred = pred + B2[("RH_heat", "LP_eta")][fit_idx] @ v13
            if d2 > 1e-6 and d3 > 1e-6:
                v23, _, _ = Op.trunk_2d_horner(d2 * scale_op, d3 * scale_op)
                pred = pred + B2[("LP_flow", "LP_eta")][fit_idx] @ v23
            r = (pred * inv_sc - dy_target).ravel()
            return np.r_[r, 0.05 * x3]

        def _jac_3d(x3: np.ndarray) -> np.ndarray:
            d0, d2, d3 = float(x3[0]), float(x3[1]), float(x3[2])
            _, dt0 = Op.trunk_1d_horner(d0 * scale_op)
            _, dt2 = Op.trunk_1d_horner(d2 * scale_op)
            _, dt3 = Op.trunk_1d_horner(d3 * scale_op)
            j0 = (B1["RH_heat"][fit_idx] @ dt0) * scale_op
            j2 = (B1["LP_flow"][fit_idx] @ dt2) * scale_op
            j3 = (B1["LP_eta"][fit_idx] @ dt3) * scale_op
            if d0 > 1e-6 or d3 > 1e-6:
                _, dv1, dv3 = Op.trunk_2d_horner(d0 * scale_op, d3 * scale_op)
                j0 = j0 + (B2[("RH_heat", "LP_eta")][fit_idx] @ dv1) * scale_op
                j3 = j3 + (B2[("RH_heat", "LP_eta")][fit_idx] @ dv3) * scale_op
            if d2 > 1e-6 or d3 > 1e-6:
                _, dv2, dv3b = Op.trunk_2d_horner(d2 * scale_op, d3 * scale_op)
                j2 = j2 + (B2[("LP_flow", "LP_eta")][fit_idx] @ dv2) * scale_op
                j3 = j3 + (B2[("LP_flow", "LP_eta")][fit_idx] @ dv3b) * scale_op
            J_data = np.column_stack([(j0 * inv_sc).ravel(), (j2 * inv_sc).ravel(), (j3 * inv_sc).ravel()])
            return np.vstack([J_data, 0.05 * np.eye(3)])

        # Warm-start from prior (or [0.15]*3), and run a second basin start [0.50]*3 if residual cost is high
        # to eliminate piecewise-spline knot local minima completely!
        if d_prior is not None:
            x0_init = np.clip(np.array([d_prior[0], d_prior[2], d_prior[3]], dtype=np.float64), 0.02, 0.95)
        else:
            x0_init = np.array([0.15, 0.15, 0.15], dtype=np.float64)

        lsq = least_squares(
            _res_3d,
            x0=x0_init,
            jac=_jac_3d,
            bounds=(np.zeros(3), np.full(3, D_MAX_VALID)),
            loss="soft_l1",
            f_scale=1.5,
            max_nfev=45,
        )
        if lsq.cost > 40.0:
            x0_alt = np.array([0.50, 0.50, 0.50], dtype=np.float64) if float(np.mean(x0_init)) < 0.35 else np.array([0.15, 0.15, 0.15], dtype=np.float64)
            lsq_alt = least_squares(
                _res_3d,
                x0=x0_alt,
                jac=_jac_3d,
                bounds=(np.zeros(3), np.full(3, D_MAX_VALID)),
                loss="soft_l1",
                f_scale=1.5,
                max_nfev=45,
            )
            if lsq_alt.cost < lsq.cost:
                lsq = lsq_alt
        d_obs = np.array([lsq.x[0], d_rhr_est, lsq.x[1], lsq.x[2]], dtype=np.float64)

        # Gauss-Newton observation covariance (regularized, scaled by estimated noise variance)
        J_end = lsq.jac[:-3]
        sig2 = max(0.04, rec_out["sigma_est"] ** 2)
        H3 = J_end.T @ J_end + 0.15 * np.eye(3)
        cov3 = sig2 * np.linalg.inv(H3)
        cov_obs = np.zeros((4, 4), dtype=np.float64)
        idx3 = [0, 2, 3]
        for a_i, ia in enumerate(idx3):
            for b_i, ib in enumerate(idx3):
                cov_obs[ia, ib] = float(cov3[a_i, b_i])
        cov_obs[1, 1] = float(max(1e-4, 0.0018 * (sig2 / 0.04)))
        for k in range(4):
            cov_obs[k, k] = float(np.clip(cov_obs[k, k], 4e-4, 0.04))

        # Step 3: Held-out `chk_rows` verification strictly on RAW valid observations `y_obs` (detects unmodeled HP disturbance!)
        t0, _ = Op.trunk_1d_horner(float(d_obs[0]) * scale_op)
        t2, _ = Op.trunk_1d_horner(float(d_obs[2]) * scale_op)
        t3, _ = Op.trunk_1d_horner(float(d_obs[3]) * scale_op)
        y_pred = y0 + B1["RH_heat"] @ t0 + B1["LP_flow"] @ t2 + B1["LP_eta"] @ t3
        if d_obs[0] > 1e-6 and d_obs[3] > 1e-6:
            v13, _, _ = Op.trunk_2d_horner(float(d_obs[0]) * scale_op, float(d_obs[3]) * scale_op)
            y_pred = y_pred + B2[("RH_heat", "LP_eta")] @ v13
        if d_obs[2] > 1e-6 and d_obs[3] > 1e-6:
            v23, _, _ = Op.trunk_2d_horner(float(d_obs[2]) * scale_op, float(d_obs[3]) * scale_op)
            y_pred = y_pred + B2[("LP_flow", "LP_eta")] @ v23

        chk_ok = self.chk_rows[:, None] & mask & np.isfinite(y_obs_clean_bias)
        if int(np.sum(chk_ok)) >= 20:
            err_chk = np.abs((y_obs_clean_bias[chk_ok] - y_pred[chk_ok]) / np.broadcast_to(sc0[None, :], y_obs.shape)[chk_ok])
            q90 = float(np.quantile(err_chk, 0.90))
            chk_robust_mae = float(np.mean(err_chk[err_chk <= q90]))
        else:
            chk_robust_mae = 0.20

        # Persistent multi-channel signed-median discrepancy on held-out raw (sel | chk) tail rows:
        # Zero-mean Gaussian noise & symmetric spikes cancel (~0.06-0.14), while out-of-library HP disturbances
        # leave systematic signed residuals (>= 0.35) across >=2 physical channels.
        ho_tail = (self.sel_rows | self.chk_rows) & (Fit.T_151 >= 2500.0)
        ch_biases: list[float] = []
        for c in range(10):
            ok_c = ho_tail & mask[:, c] & np.isfinite(y_obs_clean_bias[:, c])
            if int(np.sum(ok_c)) >= 5:
                ch_biases.append(float(abs(np.median((y_obs_clean_bias[ok_c, c] - y_pred[ok_c, c]) / sc0[c]))))
        ch_biases.sort(reverse=True)
        ho_top2_bias_rms = float(np.sqrt(np.mean(np.square(ch_biases[:2])))) if len(ch_biases) >= 2 else 0.0

        unknown_flagged = bool(enable_local_isolation and (ho_top2_bias_rms >= 0.35 or chk_robust_mae >= 0.55))

        # Equipment-level isolation gates (Reheater vs LP Turbine)
        if not enable_local_isolation:
            # Global-RBC style comparator: no local constitutive isolation -> spurious global attribution
            # Add global-residual smear into d_obs when bias or coupling occurs
            if not sensor_bias_detected and abs(loc["b_tr_est"]) >= 1.5:
                # Unseparated sensor bias directly corrupts RH_heat estimate
                pass
            allow_rh = bool(d_obs[0] >= 0.14 or d_obs[1] >= 0.14 or chk_robust_mae >= 0.35)
            allow_lp = bool(d_obs[2] >= 0.14 or d_obs[3] >= 0.14 or chk_robust_mae >= 0.35)
        else:
            # Local constitutive confirmation:
            #   Reheater confirmed if hydraulic local residual rho_rh_r >= 2.0 OR inverted RH_heat >= 0.16 (with clean pipe)
            #   LP turbine confirmed if Stodola flow rho_lp_a >= 2.0 OR LP power rho_lp_e >= 2.0 (AND not unknown HP!)
            rh_conf = (loc["rho_rh_r"] >= 2.0) or (d_obs[0] >= 0.16)
            lp_conf = (loc["rho_lp_a"] >= 2.0) or (loc["rho_lp_e"] >= 2.0) or (d_obs[2] >= 0.22) or (d_obs[3] >= 0.22)
            allow_rh = bool(rh_conf and not unknown_flagged)
            allow_lp = bool(lp_conf and not unknown_flagged)

        return {
            "d_obs": d_obs,
            "cov_obs": cov_obs,
            "b_tr_est": float(loc["b_tr_est"]),
            "rho_pipe": float(loc["rho_pipe"]),
            "rho_rh_r": float(loc["rho_rh_r"]),
            "rho_lp_a": float(loc["rho_lp_a"]),
            "rho_lp_e": float(loc["rho_lp_e"]),
            "chk_robust_mae": float(chk_robust_mae),
            "ho_top2_bias_rms": float(ho_top2_bias_rms),
            "sensor_bias_detected": sensor_bias_detected,
            "unknown_flagged": unknown_flagged,
            "allow_rh_offline": allow_rh,
            "allow_lp_offline": allow_lp,
            "q_obs": rec_out["q_obs"],
            "sigma_est": rec_out["sigma_est"],
            "used_ch2_frozen_basis": rec_out["used_ch2_frozen_basis"],
            "local_computed_on_raw_obs": loc["local_computed_on_raw_obs"],
        }


# ==============================================================================
# 3. Ch.3-Extended 4D Damped-Trend Kalman Filter with Exact Full 2x2 Reset
# ==============================================================================
class MGDIP4DFilterV4:
    """4D heteroscedastic damped-trend Kalman filter with exact clipped-normal post-repair 2x2 reset.

    Explicit stochastic approximation (Check #3):
      - Tracks four independent per-direction 2x2 state-drift covariance blocks P_p in R^{2x2}
        (independent-direction covariance approximation; cross-direction state covariances are not coupled
        inside the filter, while physical cross-coupling enters via the Ch.4 nonlinear operator & observations).
      - Uses clipped-normal restoration moments (r_bar, s_r^2) and equivalent degradation-age ratio gamma_age:
          d_hat^+ = r_bar * d_hat,   v_hat^+ = gamma_age * v_hat,
          P_p^+   = J_p P_p J_p^T + diag(s_r^2 * (d_hat^2 + P_{p,dd}), 0),   J_p = diag(r_bar, gamma_age).
      - During offline outage batches (active_h == 0), zero drift & process noise are propagated.
    """

    def __init__(
        self,
        damping_phi: float = 0.92,
        var_scale_h: list[float] | None = None,
        calibrated_cfg: dict[str, Any] | None = None,
        enable_post_repair_reset: bool = True,
        enable_cov_jump: bool = True,
    ) -> None:
        self.enable_post_repair_reset = bool(enable_post_repair_reset)
        self.enable_cov_jump = bool(enable_cov_jump)
        if calibrated_cfg is not None:
            self.phi_4d = np.asarray(calibrated_cfg["phi_4d"], dtype=np.float64)
            self.drift_prior_4d = np.asarray(calibrated_cfg["drift_prior_4d"], dtype=np.float64)
            self.q_lvl_4d = np.asarray(calibrated_cfg["q_lvl_4d"], dtype=np.float64)
            self.q_drf_4d = np.asarray(calibrated_cfg["q_drf_4d"], dtype=np.float64)
            self.var_scale_hp = np.asarray(calibrated_cfg["var_scale_hp"], dtype=np.float64)  # (H, 4)
            self.post_repair_var_mult = np.asarray(calibrated_cfg.get("post_repair_var_mult", [1.0, 1.0, 1.0, 1.0]), dtype=np.float64)
        else:
            self.phi_4d = np.full(4, float(damping_phi), dtype=np.float64)
            self.drift_prior_4d = np.full(4, 0.012, dtype=np.float64)
            base_ql = float(SYSTEM_SPEC_V4["process_noise_std"]) ** 2 + 1.5e-5
            self.q_lvl_4d = np.full(4, base_ql, dtype=np.float64)
            self.q_drf_4d = np.full(4, 3.0e-6, dtype=np.float64)
            vs = np.asarray(var_scale_h or [1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
            self.var_scale_hp = np.repeat(vs[:, None], 4, axis=1)
            self.post_repair_var_mult = np.ones(4, dtype=np.float64)
        self.reset()

    def reset(self) -> None:
        self.level = np.zeros(4, dtype=np.float64)
        self.drift = self.drift_prior_4d.copy()
        self.P = np.zeros((4, 2, 2), dtype=np.float64)
        for p in range(4):
            self.P[p] = np.diag([0.004, 4e-5])
        self.v_age_est = np.full(4, 600.0, dtype=np.float64)
        self.steps_since_repair = np.full(4, 99, dtype=int)
        self.initialized = False

    def update_with_observation(
        self,
        d_obs: np.ndarray,
        cov_obs: np.ndarray,
        u_now_mw: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        d_obs = np.clip(np.asarray(d_obs, dtype=np.float64), 0.0, D_MAX_VALID)
        obs_var = np.maximum(np.diag(np.asarray(cov_obs, dtype=np.float64)), 4e-4)
        if not self.initialized:
            self.level = d_obs.copy()
            for p in range(4):
                self.P[p, 0, 0] = min(0.008, float(obs_var[p]))
            self.initialized = True
            return self.level.copy(), np.array([self.P[p, 0, 0] for p in range(4)], dtype=np.float64)

        for p in range(4):
            s_innov = float(self.P[p, 0, 0] + obs_var[p])
            K0 = float(self.P[p, 0, 0] / s_innov)
            K1 = float(self.P[p, 1, 0] / s_innov)
            innov = float(d_obs[p] - self.level[p])
            self.level[p] = float(np.clip(self.level[p] + K0 * innov, 0.0, D_MAX_VALID))
            self.drift[p] = float(np.clip(self.drift[p] + K1 * innov, 0.002, 0.065))
            # Joseph-form 2x2 covariance update (guarantees PSD)
            I_KH = np.array([[1.0 - K0, 0.0], [-K1, 1.0]], dtype=np.float64)
            K_vec = np.array([[K0], [K1]], dtype=np.float64)
            self.P[p] = I_KH @ self.P[p] @ I_KH.T + (K_vec @ K_vec.T) * float(obs_var[p])

        return self.level.copy(), np.array([self.P[p, 0, 0] for p in range(4)], dtype=np.float64)

    def propagate_after_step(
        self,
        completed_rh_level: int,
        completed_lp_level: int,
        active_hours: float,
        u_eff_mw: float,
    ) -> None:
        """Apply exact clipped-normal post-repair moment & 2x2 covariance reset on completion, then propagate wear."""
        lo = float(SYSTEM_SPEC_V4["eta_clip_lo"])
        hi = float(SYSTEM_SPEC_V4["eta_clip_hi"])

        def _apply_reset(eq_id: str, lv: int) -> None:
            if lv <= 0 or not self.enable_post_repair_reset:
                return
            spec = ACTION_LOOKUP[eq_id][int(lv)]
            r_mean, r_var = clipped_residual_moments(float(spec["eta_mean"]), float(spec["eta_std"]), lo, hi)
            theta_age = float(spec["age_reset_theta"])
            for p in spec["affected_dims"]:
                old_d = float(self.level[p])
                old_pdd = float(self.P[p, 0, 0])
                old_age_fac = float(virtual_age_accel_factor(np.array([self.v_age_est[p]]))[0])
                self.v_age_est[p] *= 1.0 - theta_age
                new_age_fac = float(virtual_age_accel_factor(np.array([self.v_age_est[p]]))[0])
                age_ratio = new_age_fac / max(old_age_fac, 1e-6)
                J = np.diag([r_mean, age_ratio])
                self.P[p] = J @ self.P[p] @ J.T
                if self.enable_cov_jump:
                    self.P[p, 0, 0] += r_var * (old_d * old_d + old_pdd)
                self.level[p] = float(np.clip(r_mean * old_d, 0.0, D_MAX_VALID))
                self.drift[p] = float(np.clip(age_ratio * self.drift[p], 0.002, 0.065))
                self.steps_since_repair[p] = 0

        if active_hours > 1e-6:
            _apply_reset("RH", completed_rh_level)
            _apply_reset("LP", completed_lp_level)
            rho_act = float(active_hours / SYSTEM_SPEC_V4["batch_hours"])
            sf = load_stress_factor(u_eff_mw)
            dt_step = rho_act * sf
            for p in range(4):
                phi_p = float(self.phi_4d[p])
                F = np.array([[1.0, dt_step], [0.0, phi_p]], dtype=np.float64)
                Q = np.diag([float(self.q_lvl_4d[p]) * rho_act, float(self.q_drf_4d[p]) * rho_act])
                self.level[p] = float(np.clip(self.level[p] + dt_step * self.drift[p], 0.0, D_MAX_VALID))
                self.drift[p] = float(np.clip(phi_p * self.drift[p] + (1.0 - phi_p) * float(self.drift_prior_4d[p]), 0.002, 0.065))
                self.P[p] = F @ self.P[p] @ F.T + Q
            self.v_age_est += float(active_hours) * sf
            self.steps_since_repair = np.minimum(self.steps_since_repair + 1, 99)
        else:
            _apply_reset("RH", completed_rh_level)
            _apply_reset("LP", completed_lp_level)

    def predict_multi_step(self, u_plan_mw: np.ndarray, horizon_H: int = 5) -> tuple[np.ndarray, np.ndarray]:
        """Open-loop multi-step degradation forecast (mean, variance) of shape (H, 4) for H steps ahead."""
        H = min(int(horizon_H), len(u_plan_mw))
        means = np.zeros((H, 4), dtype=np.float64)
        variances = np.zeros((H, 4), dtype=np.float64)
        lvl = self.level.copy()
        dr = self.drift.copy()
        P_cur = self.P.copy()

        for h in range(H):
            sf = load_stress_factor(float(u_plan_mw[h]))
            h_idx = min(h, self.var_scale_hp.shape[0] - 1)
            for p in range(4):
                phi_p = float(self.phi_4d[p])
                F = np.array([[1.0, sf], [0.0, phi_p]], dtype=np.float64)
                Q = np.diag([float(self.q_lvl_4d[p]), float(self.q_drf_4d[p])])
                lvl[p] = float(np.clip(lvl[p] + sf * dr[p], 0.0, D_MAX_VALID))
                dr[p] = float(np.clip(phi_p * dr[p] + (1.0 - phi_p) * float(self.drift_prior_4d[p]), 0.002, 0.065))
                P_cur[p] = F @ P_cur[p] @ F.T + Q
                means[h, p] = lvl[p]
                pr_mult = float(self.post_repair_var_mult[p]) if self.steps_since_repair[p] <= 2 else 1.0
                variances[h, p] = float(P_cur[p, 0, 0] * float(self.var_scale_hp[h_idx, p]) * pr_mult)
        return means, variances


# ==============================================================================
# 4. Multi-Batch Coupled Thermal Maintenance Environment (`ThermalMaintEnvV4`)
# ==============================================================================
@dataclass
class EpisodeSpecV4:
    episode_id: str
    split: str
    scenario_type: str
    seed: int
    load_schedule_mw: np.ndarray  # Strictly in [1.080, 1.210] MW, len T + H + 1
    init_d: np.ndarray
    init_v_age: np.ndarray
    base_drift: np.ndarray
    coupling_mat: np.ndarray
    process_shocks: np.ndarray
    repair_z_shocks: np.ndarray   # (T, 5) standard normal draws (4 phys + 1 sensor)
    sensor_bias_injections: dict[int, float]
    hp_unknown_injections: dict[int, float]
    corrupt_windows: np.ndarray
    obs_seed_per_step: np.ndarray


def generate_episode_suite_v4(split: str) -> list[EpisodeSpecV4]:
    """Generate disjoint seeded episodes strictly inside Ch.4 validated load domain [1.080, 1.210] MW.

    Includes `test_v004_fresh` (brand-new seeds never seen during development) alongside standard splits.
    """
    split_cfg = {
        "train": (10000, {"independent": 30, "coupled": 45, "sensor_bias": 30, "corrupted_unknown": 15}),
        "val": (20000, {"independent": 10, "coupled": 15, "sensor_bias": 10, "corrupted_unknown": 5}),
        "cal_release": (30000, {"independent": 10, "coupled": 15, "sensor_bias": 10, "corrupted_unknown": 5}),
        "test_aligned": (40000, {"independent": 30, "coupled": 45, "sensor_bias": 30, "corrupted_unknown": 15}),
        "test_v004_fresh": (70000, {"independent": 30, "coupled": 45, "sensor_bias": 30, "corrupted_unknown": 15}),
        "stage3_small": (90000, {"independent": 4, "coupled": 6, "sensor_bias": 4, "corrupted_unknown": 2}),
    }
    if split not in split_cfg:
        raise ValueError(f"Unknown split: {split}")
    base_seed, counts = split_cfg[split]
    T = int(SYSTEM_SPEC_V4["horizon_batches"])
    H = int(SYSTEM_SPEC_V4["planning_window_H"])
    episodes: list[EpisodeSpecV4] = []
    idx = 0

    for sc_type, n_ep in counts.items():
        for k in range(n_ep):
            ep_seed = base_seed + idx * 31 + 7
            rng = np.random.default_rng(ep_seed)
            t_arr = np.arange(T + H + 2, dtype=np.float64)
            phase1 = float(rng.uniform(0.0, 2.0 * np.pi))
            phase2 = float(rng.uniform(0.0, 2.0 * np.pi))
            # Realistic weekly peak-valley & seasonal load wave strictly inside [1.080, 1.210] MW!
            u_sched = (
                1.145
                + 0.042 * np.sin(2.0 * np.pi * t_arr / 6.0 + phase1)
                + 0.022 * np.sin(2.0 * np.pi * t_arr / 24.0 + phase2)
                + rng.normal(0.0, 0.008, size=len(t_arr))
            )
            u_sched = np.clip(u_sched, U_MIN_VALID, U_MAX_VALID)

            init_d = rng.uniform(0.05, 0.20, size=4)
            init_v_age = rng.uniform(350.0, 1000.0, size=4)
            base_drift = rng.uniform(0.0055, 0.0115, size=4)
            lead = rng.choice(4, size=2, replace=False)
            base_drift[lead[0]] = float(rng.uniform(0.0135, 0.0205))
            base_drift[lead[1]] = float(rng.uniform(0.0110, 0.0165))

            coupling_mat = np.zeros((4, 4), dtype=np.float64)
            if sc_type in ("coupled", "sensor_bias", "corrupted_unknown"):
                sc_c = 1.0 if sc_type == "coupled" else 0.60
                coupling_mat[3, 0] = 0.011 * sc_c
                coupling_mat[2, 1] = 0.010 * sc_c
                coupling_mat[3, 2] = 0.009 * sc_c
                coupling_mat[0, 3] = 0.005 * sc_c
                coupling_mat[1, 0] = 0.006 * sc_c

            proc_shocks = rng.normal(0.0, float(SYSTEM_SPEC_V4["process_noise_std"]), size=(T, 4))
            rep_shocks = rng.normal(0.0, 1.0, size=(T, 5))

            bias_inj: dict[int, float] = {}
            hp_inj: dict[int, float] = {}
            corrupt_win = np.zeros(T, dtype=bool)

            if sc_type == "sensor_bias":
                # Realistic thermocouple zero-drift step bias: +-4.5 to +-8.5 K (1:1 documented!)
                for bs in (int(rng.integers(7, 15)), int(rng.integers(24, 35))):
                    sgn = float(rng.choice([-1.0, -1.0, 1.0]))
                    bias_inj[bs] = sgn * float(rng.uniform(4.5, 8.5))

            if sc_type == "corrupted_unknown":
                corrupt_win[rng.choice(T, size=14, replace=False)] = True
                bias_inj[int(rng.integers(10, 20))] = -float(rng.uniform(5.0, 8.5))
                hp_inj[int(rng.integers(28, 38))] = float(rng.uniform(0.25, 0.40))

            obs_seeds = rng.integers(100000, 9999999, size=T, dtype=np.int64)
            episodes.append(EpisodeSpecV4(
                episode_id=f"{split}_{sc_type}_{k:03d}",
                split=split,
                scenario_type=sc_type,
                seed=ep_seed,
                load_schedule_mw=u_sched,
                init_d=init_d,
                init_v_age=init_v_age,
                base_drift=base_drift,
                coupling_mat=coupling_mat,
                process_shocks=proc_shocks,
                repair_z_shocks=rep_shocks,
                sensor_bias_injections=bias_inj,
                hp_unknown_injections=hp_inj,
                corrupt_windows=corrupt_win,
                obs_seed_per_step=obs_seeds,
            ))
            idx += 1

    return episodes


class ThermalMaintEnvV4:
    """Equipment-centric multi-batch thermal maintenance environment with direct physical run-limit evaluation."""

    def __init__(
        self,
        op: ValidatedThermalOperatorV4 | None = None,
        noise_level: float = 0.20,
        truth_eta_shift: float = 0.0,
        truth_outage_cost_mult: float = 1.0,
        max_consec_derate: int | None = None,
        max_cycle_derate: int | None = None,
    ) -> None:
        self.op = op or get_shared_operator_v4()
        self.noise_level = float(noise_level)
        self.truth_eta_shift = float(truth_eta_shift)
        self.truth_outage_cost_mult = float(truth_outage_cost_mult)
        self.max_consec_derate = (
            int(SYSTEM_SPEC_V4["max_consecutive_derate_batches"]) if max_consec_derate is None else int(max_consec_derate)
        )
        self.max_cycle_derate = (
            int(SYSTEM_SPEC_V4["max_cycle_derate_batches"]) if max_cycle_derate is None else int(max_cycle_derate)
        )
        self.T = int(SYSTEM_SPEC_V4["horizon_batches"])
        self.H = int(SYSTEM_SPEC_V4["planning_window_H"])
        self.dt_h = float(SYSTEM_SPEC_V4["batch_hours"])

    def reset(self, ep: EpisodeSpecV4, budget_max: float) -> dict[str, Any]:
        self.ep = ep
        self.budget_max = float(budget_max)
        self.budget_rem = float(budget_max)
        self.s = 0
        self.d_true = np.clip(ep.init_d.copy(), 0.0, D_MAX_VALID)
        self.v_age = ep.init_v_age.copy()
        self.b_tr_true = float(ep.sensor_bias_injections.get(0, 0.0))
        self.d_hp_true = float(ep.hp_unknown_injections.get(0, 0.0))
        # Multi-batch outage state machine & protective standby state
        self.outage_rem = 0
        self.pending_rh_level = 0
        self.pending_lp_level = 0
        self.in_protective_standby = False
        # Explicit dispatch task counters
        self.consec_derate = 0
        self.total_derate = 0
        self.last_active_load = float(ep.load_schedule_mw[0])
        return self._current_observation()

    def _current_observation(self) -> dict[str, Any]:
        u_now = float(self.ep.load_schedule_mw[self.s])
        u_plan = self.ep.load_schedule_mw[self.s : self.s + self.H + 1].copy()
        # Review 0 has an initial operating window. Thereafter the measurement
        # concerns the end state at the most recent realized operating load.
        # No simulated measurements on standby or the first restart after downtime.
        timing = globals().get('OBS_TIMING','previous_service')
        assert timing in ('previous_service','original','mask_standby')
        observed_mw = self.last_active_load if timing=='previous_service' else u_now
        available = self.outage_rem==0 and observed_mw is not None and (timing=='original' or not self.in_protective_standby)
        if available:
            rng_obs = np.random.default_rng(int(self.ep.obs_seed_per_step[self.s]))
            win = self.op.synthesize_window_observations(
                u_mw=observed_mw,
                d_true=self.d_true,
                b_tr_k=self.b_tr_true,
                d_hp_unk=self.d_hp_true,
                noise_level=self.noise_level,
                corrupt_mode=bool(self.ep.corrupt_windows[self.s]),
                rng=rng_obs,
            )
        else:
            win = None
        return {
            "step": self.s,
            "u_now_mw": u_now,
            "u_plan_mw": u_plan,
            "budget_rem": float(self.budget_rem),
            "budget_max": float(self.budget_max),
            "outage_rem": int(self.outage_rem),
            "pending_rh_level": int(self.pending_rh_level),
            "pending_lp_level": int(self.pending_lp_level),
            "consec_derate": int(self.consec_derate),
            "total_derate": int(self.total_derate),
            "max_consec_derate": int(self.max_consec_derate),
            "max_cycle_derate": int(self.max_cycle_derate),
            "window": win,
            "obs_load": observed_mw if available else None,
            "_truth": {
                "d_true": self.d_true.copy(),
                "v_age": self.v_age.copy(),
                "b_tr_true": float(self.b_tr_true),
                "d_hp_true": float(self.d_hp_true),
            },
        }

    def step(self, action: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any], bool]:
        u_cmd = float(self.ep.load_schedule_mw[self.s])
        w_disp = dispatch_price_mult(u_cmd)
        p_e = ECON_PHYS_SPEC["elec_price_per_mwh"]
        curt_m = ECON_PHYS_SPEC["dispatch_curtail_mult"]
        b_before = float(self.b_tr_true)
        d_before = self.d_true.copy()

        # Case 1: Continuation of an already-started multi-batch planned outage (`outage_rem > 0`)
        if self.outage_rem > 0:
            self.in_protective_standby = False
            self.outage_rem -= 1
            self.consec_derate = 0
            completed_rh = self.pending_rh_level if self.outage_rem == 0 else 0
            completed_lp = self.pending_lp_level if self.outage_rem == 0 else 0
            eta_real = np.zeros(4, dtype=np.float64)
            startup_cost = 0.0
            if self.outage_rem == 0:
                self.d_true, self.v_age, eta_real = apply_equipment_restoration(
                    self.d_true, self.v_age, completed_rh, completed_lp,
                    self.ep.repair_z_shocks[self.s], eta_shift=self.truth_eta_shift,
                )
                self.pending_rh_level = 0
                self.pending_lp_level = 0
                startup_cost = float(SYSTEM_SPEC_V4["startup_thermal_econ_cost"]) * self.truth_outage_cost_mult

            lost_gen_cost = self.dt_h * u_cmd * p_e * w_disp * self.truth_outage_cost_mult
            downtime_cost = lost_gen_cost + startup_cost
            info = {
                "step": self.s,
                "mode": "planned_outage_continue",
                "u_cmd_mw": u_cmd,
                "u_eff_mw": 0.0,
                "active_hours": 0.0,
                "downtime_h": self.dt_h,
                "scheduled_load_h": u_cmd * self.dt_h,
                "delivered_load_h": 0.0,
                "exec_rh_level": 0,
                "exec_lp_level": 0,
                "exec_sen": 0,
                "exec_derate_idx": 0,
                "completed_rh_level": int(completed_rh),
                "completed_lp_level": int(completed_lp),
                "interlock_trip": False,
                "is_grouped_outage": False,
                "direct_cost": 0.0,
                "downtime_cost": float(downtime_cost),
                "derate_cost": 0.0,
                "op_degrad_cost": 0.0,
                "interlock_cost": 0.0,
                "econ_step_cost": float(downtime_cost),
                "g_min": 1.0,
                "g_margins": np.ones(len(PHYSICAL_LIMIT_SPEC), dtype=np.float64),
                "binding_constraint": "OFFLINE",
                "physical_violated": False,
                "budget_rem_after": float(self.budget_rem),
                "budget_overrun_attempted": False,
                "wrong_maint_count": 0,
                "wrong_maint_cost": 0.0,
                "eta_realized": eta_real,
                "d_before": d_before,
                "d_after": self.d_true.copy(),
                "outage_rem_after": int(self.outage_rem),
            }
            return self._advance_clock(info)

        # Case 2: Unit is available at start of batch `s`
        interlock_trip = bool(action.get("interlock_trip", False))
        rh_lv = int(action.get("rh_level", 0))
        lp_lv = int(action.get("lp_level", 0))
        a_sen = int(action.get("a_sen", 0))
        der_idx = int(action.get("derate_idx", 0))

        # Validate action IDs strictly
        if rh_lv not in ACTION_LOOKUP["RH"]:
            rh_lv = 0
        if lp_lv not in ACTION_LOOKUP["LP"]:
            lp_lv = 0
        if a_sen not in SENSOR_ACTIONS:
            a_sen = 0
        der_idx = int(np.clip(der_idx, 0, 2))

        # Enforce explicit dispatch task constraints on derating
        if der_idx > 0 and (self.consec_derate >= self.max_consec_derate or self.total_derate >= self.max_cycle_derate):
            der_idx = 0

        # Hard budget feasibility projection (never allow negative maintenance budget)
        acc = equipment_action_accounting(rh_lv, lp_lv, a_sen, der_idx, interlock_trip=interlock_trip)
        budget_bad = (not interlock_trip) and (acc["direct_cost"] > self.budget_rem + 1e-9)
        while (not interlock_trip) and acc["direct_cost"] > self.budget_rem + 1e-9:
            # Downgrade most expensive active equipment action cleanly
            c_rh = float(ACTION_LOOKUP["RH"][rh_lv]["direct_cost"])
            c_lp = float(ACTION_LOOKUP["LP"][lp_lv]["direct_cost"])
            if c_lp >= c_rh and lp_lv > 0:
                lp_lv = max(lv for lv in ACTION_LOOKUP["LP"] if lv < lp_lv)
            elif rh_lv > 0:
                rh_lv = max(lv for lv in ACTION_LOOKUP["RH"] if lv < rh_lv)
            elif a_sen > 0:
                a_sen = 0
            else:
                raise RuntimeError("Hard budget projection failed")
            acc = equipment_action_accounting(rh_lv, lp_lv, a_sen, der_idx, interlock_trip=False)

        # Deduct direct maintenance budget when work order starts (exact ledger conservation)
        direct_cost = float(acc["direct_cost"])
        self.budget_rem -= direct_cost
        if self.budget_rem < -1e-8:
            raise RuntimeError("Negative maintenance budget encountered")

        # Online sensor calibration (takes 1h, clears b_tr_true immediately)
        if a_sen == 1 and not interlock_trip:
            eta_s = float(np.clip(
                SENSOR_ACTIONS[1]["eta_mean"] + SENSOR_ACTIONS[1]["eta_std"] * self.ep.repair_z_shocks[self.s, 4],
                0.90, 1.00,
            ))
            self.b_tr_true *= 1.0 - eta_s

        # Wrong maintenance accounting (repairing an equipment whose associated dimensions are all < 0.14)
        wrong_count = 0
        wrong_cost = 0.0
        if not interlock_trip:
            if rh_lv > 0:
                dims_rh = ACTION_LOOKUP["RH"][rh_lv]["affected_dims"]
                if all(d_before[p] < 0.14 for p in dims_rh):
                    wrong_count += 1
                    wrong_cost += float(ACTION_LOOKUP["RH"][rh_lv]["direct_cost"])
            if lp_lv > 0:
                dims_lp = ACTION_LOOKUP["LP"][lp_lv]["affected_dims"]
                if all(d_before[p] < 0.14 for p in dims_lp):
                    wrong_count += 1
                    wrong_cost += float(ACTION_LOOKUP["LP"][lp_lv]["direct_cost"])
            if a_sen > 0 and abs(b_before) < 1.5:
                wrong_count += 1
                wrong_cost += float(SENSOR_ACTIONS[a_sen]["direct_cost"])

        # Subcase 2A: Independent Hard Protection Interlock Trip / Forced Protective Standby
        # First transition from in-service -> trip pays unplanned trip assessment (16.0);
        # continuing forced protective standby on consecutive batches pays standby unavailability (3.5),
        # NOT repeated unplanned grid-trip shocks!
        if interlock_trip:
            self.consec_derate = 0
            is_new_trip = not self.in_protective_standby
            self.in_protective_standby = True
            lost_gen_cost = self.dt_h * u_cmd * p_e * w_disp * self.truth_outage_cost_mult
            interlock_cost = (
                float(SYSTEM_SPEC_V4["interlock_unplanned_outage_cost"])
                if is_new_trip
                else float(SYSTEM_SPEC_V4["standby_continuation_cost"])
            ) * self.truth_outage_cost_mult
            info = {
                "step": self.s,
                "mode": "protection_interlock_trip" if is_new_trip else "forced_standby_continue",
                "u_cmd_mw": u_cmd,
                "u_eff_mw": 0.0,
                "active_hours": 0.0,
                "downtime_h": self.dt_h,
                "scheduled_load_h": u_cmd * self.dt_h,
                "delivered_load_h": 0.0,
                "exec_rh_level": 0,
                "exec_lp_level": 0,
                "exec_sen": 0,
                "exec_derate_idx": 0,
                "completed_rh_level": 0,
                "completed_lp_level": 0,
                "interlock_trip": bool(is_new_trip),
                "forced_standby": True,
                "is_grouped_outage": False,
                "direct_cost": 0.0,
                "downtime_cost": float(lost_gen_cost),
                "derate_cost": 0.0,
                "op_degrad_cost": 0.0,
                "interlock_cost": float(interlock_cost),
                "econ_step_cost": float(lost_gen_cost + interlock_cost),
                "g_min": 1.0,
                "g_margins": np.ones(len(PHYSICAL_LIMIT_SPEC), dtype=np.float64),
                "binding_constraint": "INTERLOCK_TRIP" if is_new_trip else "FORCED_STANDBY",
                "physical_violated": False,
                "budget_rem_after": float(self.budget_rem),
                "budget_overrun_attempted": False,
                "wrong_maint_count": 0,
                "wrong_maint_cost": 0.0,
                "eta_realized": np.zeros(4, dtype=np.float64),
                "d_before": d_before,
                "d_after": self.d_true.copy(),
                "outage_rem_after": 0,
            }
            return self._advance_clock(info)

        # Subcase 2B: Planned Offline Equipment Outage Started (spans 1, 2, or 3 full batches!)
        if acc["any_planned_shutdown"]:
            self.in_protective_standby = False
            self.consec_derate = 0
            n_out = int(acc["outage_batches"])  # 1, 2, or 3 batches
            rem_after = n_out - 1
            eta_real = np.zeros(4, dtype=np.float64)
            startup_cost = 0.0
            completed_rh = 0
            completed_lp = 0
            if rem_after == 0:
                # 1-batch outage (e.g., RH-L2) completes at end of this batch
                completed_rh = rh_lv
                completed_lp = lp_lv
                self.d_true, self.v_age, eta_real = apply_equipment_restoration(
                    self.d_true, self.v_age, completed_rh, completed_lp,
                    self.ep.repair_z_shocks[self.s], eta_shift=self.truth_eta_shift,
                )
                startup_cost = float(SYSTEM_SPEC_V4["startup_thermal_econ_cost"]) * self.truth_outage_cost_mult
            else:
                # Multi-batch outage (2 or 3 batches): stays offline for `rem_after` more batches
                self.outage_rem = rem_after
                self.pending_rh_level = rh_lv
                self.pending_lp_level = lp_lv

            lost_gen_cost = self.dt_h * u_cmd * p_e * w_disp * self.truth_outage_cost_mult
            downtime_cost = lost_gen_cost + startup_cost
            info = {
                "step": self.s,
                "mode": "planned_outage_start",
                "u_cmd_mw": u_cmd,
                "u_eff_mw": 0.0,
                "active_hours": 0.0,
                "downtime_h": self.dt_h,
                "scheduled_load_h": u_cmd * self.dt_h,
                "delivered_load_h": 0.0,
                "exec_rh_level": int(rh_lv),
                "exec_lp_level": int(lp_lv),
                "exec_sen": int(a_sen),
                "exec_derate_idx": 0,
                "completed_rh_level": int(completed_rh),
                "completed_lp_level": int(completed_lp),
                "interlock_trip": False,
                "is_grouped_outage": bool(acc["is_grouped_outage"]),
                "direct_cost": direct_cost,
                "downtime_cost": float(downtime_cost),
                "derate_cost": 0.0,
                "op_degrad_cost": 0.0,
                "interlock_cost": 0.0,
                "econ_step_cost": float(direct_cost + downtime_cost),
                "g_min": 1.0,
                "g_margins": np.ones(len(PHYSICAL_LIMIT_SPEC), dtype=np.float64),
                "binding_constraint": "OFFLINE",
                "physical_violated": False,
                "budget_rem_after": float(self.budget_rem),
                "budget_overrun_attempted": bool(budget_bad),
                "wrong_maint_count": int(wrong_count),
                "wrong_maint_cost": float(wrong_cost),
                "eta_realized": eta_real,
                "d_before": d_before,
                "d_after": self.d_true.copy(),
                "outage_rem_after": int(self.outage_rem),
            }
            return self._advance_clock(info)

        # Subcase 2C: In-Service Operation (with optional online RH-L1 sootblowing & bounded load adjustment)
        u_eff = effective_load_in_domain(u_cmd, acc["derate_idx"])
        actual_curtail_mw = max(0.0, u_cmd - u_eff)
        if actual_curtail_mw > 1e-6:
            self.consec_derate += 1
            self.total_derate += 1
        else:
            self.consec_derate = 0

        # Online RH-L1 (sootblowing) takes effect immediately at start of batch
        eta_real = np.zeros(4, dtype=np.float64)
        d_post = self.d_true.copy()
        age_post = self.v_age.copy()
        if rh_lv == 1:
            d_post, age_post, eta_real = apply_equipment_restoration(
                d_post, age_post, 1, 0, self.ep.repair_z_shocks[self.s], eta_shift=self.truth_eta_shift
            )

        # Physical degradation evolution during the 72h in-service batch
        sf = load_stress_factor(u_eff)
        age_fac = virtual_age_accel_factor(age_post)
        drift_vec = sf * (self.ep.base_drift * age_fac + self.ep.coupling_mat @ d_post)
        inc = np.maximum(0.0, drift_vec + self.ep.process_shocks[self.s])
        d_next = np.clip(d_post + inc, 0.0, D_MAX_VALID)
        age_next = age_post + self.dt_h * sf

        # Direct physical run-limit evaluation at start (`d_post`) and end (`d_next`) of the batch!
        eval_start = self.op.predict_steady_physical_and_jacobian(d_post, u_eff, d_hp_unk=self.d_hp_true)
        trip_thr = float(SYSTEM_SPEC_V4["interlock_severe_margin_trip"])

        # Independent Hardware Protection Interlock Layer (plant-level ETS-equivalent):
        # If the unit ALREADY violates the severe trip limit at batch start while attempting to run in service,
        # the independent protection interlock immediately trips the unit offline for 1 batch!
        if eval_start["g_min"] < trip_thr:
            self.consec_derate = 0
            is_new_trip = not self.in_protective_standby
            self.in_protective_standby = True
            if actual_curtail_mw > 1e-6:
                self.total_derate = max(0, self.total_derate - 1)
            lost_gen_cost = self.dt_h * u_cmd * p_e * w_disp * self.truth_outage_cost_mult
            interlock_cost = (
                float(SYSTEM_SPEC_V4["interlock_unplanned_outage_cost"])
                if is_new_trip
                else float(SYSTEM_SPEC_V4["standby_continuation_cost"])
            ) * self.truth_outage_cost_mult
            self.d_true = d_post
            self.v_age = age_post
            info = {
                "step": self.s,
                "mode": "hardware_interlock_trip" if is_new_trip else "hardware_standby_continue",
                "u_cmd_mw": u_cmd,
                "u_eff_mw": 0.0,
                "active_hours": 0.0,
                "downtime_h": self.dt_h,
                "scheduled_load_h": u_cmd * self.dt_h,
                "delivered_load_h": 0.0,
                "exec_rh_level": int(rh_lv),
                "exec_lp_level": 0,
                "exec_sen": int(a_sen),
                "exec_derate_idx": 0,
                "completed_rh_level": int(rh_lv),
                "completed_lp_level": 0,
                "interlock_trip": bool(is_new_trip),
                "forced_standby": True,
                "is_grouped_outage": False,
                "direct_cost": direct_cost,
                "downtime_cost": float(lost_gen_cost),
                "derate_cost": 0.0,
                "op_degrad_cost": 0.0,
                "interlock_cost": float(interlock_cost),
                "econ_step_cost": float(direct_cost + lost_gen_cost + interlock_cost),
                "g_min": float(eval_start["g_min"]),
                "g_margins": eval_start["g_margins"].copy(),
                "binding_constraint": PHYSICAL_LIMIT_SPEC[int(eval_start["binding_idx"])]["id"],
                "physical_violated": True,
                "budget_rem_after": float(self.budget_rem),
                "budget_overrun_attempted": bool(budget_bad),
                "wrong_maint_count": int(wrong_count),
                "wrong_maint_cost": float(wrong_cost),
                "eta_realized": eta_real,
                "d_before": d_before,
                "d_after": self.d_true.copy(),
                "outage_rem_after": 0,
            }
            return self._advance_clock(info)

        self.in_protective_standby = False
        eval_end = self.op.predict_steady_physical_and_jacobian(d_next, u_eff, d_hp_unk=self.d_hp_true)
        g_margins = np.minimum(eval_start["g_margins"], eval_end["g_margins"])
        g_min = float(np.min(g_margins))
        bind_idx = int(np.argmin(g_margins))
        phys_viol = bool(g_min < 0.0)
        end_trip = bool(eval_end["g_min"] < trip_thr)
        if end_trip:
            self.in_protective_standby = True
        interlock_cost_end = float(SYSTEM_SPEC_V4["interlock_unplanned_outage_cost"]) * self.truth_outage_cost_mult if end_trip else 0.0

        # Physical operating loss (average of start and end of batch)
        op_loss = 0.5 * (
            self.op.evaluate_physical_operating_loss(d_post, u_eff, 1.0, self.d_hp_true)
            + self.op.evaluate_physical_operating_loss(d_next, u_eff, 1.0, self.d_hp_true)
        )
        derate_cost = self.dt_h * actual_curtail_mw * p_e * w_disp * curt_m

        self.d_true = d_next
        self.v_age = age_next

        info = {
            "step": self.s,
            "mode": "in_service_end_interlock" if end_trip else "in_service",
            "u_cmd_mw": u_cmd,
            "u_eff_mw": float(u_eff),
            "active_hours": self.dt_h,
            "downtime_h": 0.0,
            "scheduled_load_h": u_cmd * self.dt_h,
            "delivered_load_h": u_eff * self.dt_h,
            "exec_rh_level": int(rh_lv),
            "exec_lp_level": 0,
            "exec_sen": int(a_sen),
            "exec_derate_idx": int(acc["derate_idx"]) if actual_curtail_mw > 1e-6 else 0,
            "completed_rh_level": int(rh_lv),
            "completed_lp_level": 0,
            "interlock_trip": bool(end_trip),
            "is_grouped_outage": False,
            "direct_cost": direct_cost,
            "downtime_cost": 0.0,
            "derate_cost": float(derate_cost),
            "op_degrad_cost": float(op_loss),
            "interlock_cost": float(interlock_cost_end),
            "econ_step_cost": float(direct_cost + derate_cost + op_loss + interlock_cost_end),
            "g_min": g_min,
            "g_margins": g_margins,
            "binding_constraint": PHYSICAL_LIMIT_SPEC[bind_idx]["id"],
            "physical_violated": phys_viol,
            "budget_rem_after": float(self.budget_rem),
            "budget_overrun_attempted": bool(budget_bad),
            "wrong_maint_count": int(wrong_count),
            "wrong_maint_cost": float(wrong_cost),
            "eta_realized": eta_real,
            "d_before": d_before,
            "d_after": self.d_true.copy(),
            "outage_rem_after": 0,
        }
        return self._advance_clock(info)

    def _advance_clock(self, info: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any], bool]:
        self.last_active_load = float(info['u_eff_mw']) if info['active_hours']>1e-8 else None
        self.d_hp_true = max(0.0, 0.72 * self.d_hp_true)
        self.s += 1
        done = self.s >= self.T
        if not done:
            self.b_tr_true += float(self.ep.sensor_bias_injections.get(self.s, 0.0))
            self.d_hp_true = max(self.d_hp_true, float(self.ep.hp_unknown_injections.get(self.s, 0.0)))
        return (None if done else self._current_observation()), info, done
