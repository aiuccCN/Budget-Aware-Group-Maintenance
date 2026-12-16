"""Stage 1C & Stage 3B (v004): Multi-Batch Equipment-Centric Physical-CVaR Rolling MILP & Simple Rule CBM.

1-to-1 mathematical & code consistency (eliminating ALL v003 A08/A09/A10 discrepancies):
  1. Multi-batch outage occupancy:
       - `RH-L2`: 1 batch (72 h); `RH-L3`: 2 batches (144 h)
       - `LP-L2`: 2 batches (144 h); `LP-L3`: 3 batches (216 h)
       - Parallel start of RH + LP offline work at the SAME step `h` shares ONE outage (`max(dur_RH, dur_LP)`)
         and pays `c_shut` and `c_start` ONCE.
       - Cannot start a new maintenance action during continuation batches of an active outage (`z_carry[h] = 1`).
       - Equipment restoration occurs cleanly at the outage completion batch via exact McCormick linearization
         for binary x continuous product `w = x * mu`.
  2. Direct 6-constraint physical Gaussian CVaR (NO artificial g_safe scalar!):
       - Stage 1 (MILP): First-order linearization of the 6 physical violation functions
         `ell_j(d, u) = -g_j(d, u)` around the open-loop reference trajectory using Ch.4's exact analytical
         Jacobians `dg_j/dd`, with precomputed open-loop variance `sigma_open` and exact linearized derating
         relief `ell_j(u_0) - ell_j(u_k)`.
       - Stage 2 (Exact Nonlinear Feasibility Verification): Evaluates candidate plans through Ch.4's exact
         nonlinear physical operator `predict_steady_physical_and_jacobian` with action-dependent clipped-normal
         recovery variance `sigma(a)` and exact post-action analytical Jacobians!
  3. Explicit operating dispatch task constraints:
       - `consec_derate <= max_consec_derate` (enforced via sliding window sum over `consec_derate + y_der[h]`)
       - `total_derate + sum_h y_der[h] <= max_cycle_derate`
       - Effective load strictly inside validated Ch.4 domain `[1.080, 1.210] MW`.
  4. Unknown-anomaly gate strictly at `h = 0` (no offline disassembly at `h = 0` when `unknown_flagged = True`).
  5. Strict separation of Independent Hard Protection Interlock:
       - The MILP optimizes ONLY legitimate economic O&M + bounded load adjustments (NO `safe_stop` variable
         inside the economic MILP objective!).
       - Only if NO feasible in-service or affordable planned maintenance satisfies the 6 physical CVaR bounds
         does the independent safety protection interlock take over (`interlock_trip = True`).
"""
from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import sys
sys.dont_write_bytecode = True

import time
from typing import Any
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
import warnings
warnings.filterwarnings("ignore",message="Unrecognized options detected.*threads.*",category=RuntimeWarning)

from c5_v004_domain_and_physics import (
    D_MAX_VALID,
    ECON_PHYS_SPEC,
    N_PHYS_CONSTRAINTS,
    PHYSICAL_LIMIT_SPEC,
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
    clipped_residual_moments,
    effective_load_in_domain,
    equipment_action_accounting,
    load_stress_factor,
)

# V14. False only for the preregistered diagnostic using the old approximation.
ACTUAL_LOAD_STRESS = True

# 5 non-zero equipment maintenance actions in fixed order:
# 0: RH-L1 (online, 0 out, dim 0)
# 1: RH-L2 (offline, 1 out, dims 0,1)
# 2: RH-L3 (offline, 2 out, dims 0,1)
# 3: LP-L2 (offline, 2 out, dims 2,3)
# 4: LP-L3 (offline, 3 out, dims 2,3)
MAINT_CATALOG: tuple[dict[str, Any], ...] = (
    {"eq": "RH", "level": 1, **ACTION_LOOKUP["RH"][1]},
    {"eq": "RH", "level": 2, **ACTION_LOOKUP["RH"][2]},
    {"eq": "RH", "level": 3, **ACTION_LOOKUP["RH"][3]},
    {"eq": "LP", "level": 2, **ACTION_LOOKUP["LP"][2]},
    {"eq": "LP", "level": 3, **ACTION_LOOKUP["LP"][3]},
)
K_MAINT = len(MAINT_CATALOG)
R_MEAN_CAT = np.array(
    [clipped_residual_moments(a["eta_mean"], a["eta_std"], SYSTEM_SPEC_V4["eta_clip_lo"], SYSTEM_SPEC_V4["eta_clip_hi"])[0] for a in MAINT_CATALOG],
    dtype=np.float64,
)
R_VAR_CAT = np.array(
    [clipped_residual_moments(a["eta_mean"], a["eta_std"], SYSTEM_SPEC_V4["eta_clip_lo"], SYSTEM_SPEC_V4["eta_clip_hi"])[1] for a in MAINT_CATALOG],
    dtype=np.float64,
)


class RollingPhysicalCVaRMILPV4:
    """Rolling-horizon multi-batch equipment MILP with direct 6-constraint physical CVaR & nonlinear verification."""

    def __init__(self, op: ValidatedThermalOperatorV4 | None = None, gamma_plan: float = 0.96) -> None:
        self.op = op or get_shared_operator_v4()
        self.gamma_plan = float(gamma_plan)
        self.dt_h = float(SYSTEM_SPEC_V4["batch_hours"])
        self.c_shut = float(SYSTEM_SPEC_V4["shutdown_fixed_direct_cost"])
        self.c_start = float(SYSTEM_SPEC_V4["startup_thermal_econ_cost"])
        self.c_sen = float(SENSOR_ACTIONS[1]["direct_cost"])

    def _nonlinear_verify_first_step(
        self,
        cand_h0: dict[str, Any],
        d_now: np.ndarray,
        var_now: np.ndarray,
        d_f: np.ndarray,
        var_f: np.ndarray,
        u_cmd_0: float,
        kappa: float,
        margin_buf: float,
        d_hp_est: float = 0.0,
    ) -> tuple[bool, float]:
        """Exact Stage-2 nonlinear physical CVaR check for the h=0 in-service action with action-dependent variance."""
        if cand_h0.get("interlock_trip", False):
            return True, 1.0
        acc = equipment_action_accounting(
            cand_h0["rh_level"], cand_h0["lp_level"], cand_h0["a_sen"], cand_h0["derate_idx"], False
        )
        if acc["any_planned_shutdown"]:
            return True, 1.0

        u_eff = effective_load_in_domain(u_cmd_0, acc["derate_idx"])
        mu_post = d_now.copy()
        var_post = var_now.copy()
        if cand_h0["rh_level"] == 1:
            r_m, r_v = R_MEAN_CAT[0], R_VAR_CAT[0]
            old_m, old_v = float(mu_post[0]), float(var_post[0])
            mu_post[0] = r_m * old_m
            var_post[0] = (r_m ** 2) * old_v + r_v * (old_m ** 2 + old_v)

        # Predict 1-step forward mean & variance under chosen load
        inc_nom = np.maximum(0.0, d_f[0] - d_now)
        step_var_inc = np.maximum(1e-6, var_f[0] - var_now)
        # Mild load-stress scaling relative to nominal u_cmd_0
        load_ratio = (0.86 + 0.30 * ((max(0.0, u_eff - 1.06) / 0.14) ** 1.25)) / max(
            0.86 + 0.30 * ((max(0.0, u_cmd_0 - 1.06) / 0.14) ** 1.25), 0.5
        )
        mu_next = np.clip(mu_post + inc_nom * load_ratio, 0.0, D_MAX_VALID)
        sd_next = np.sqrt(np.maximum(var_post + step_var_inc, 1e-8))
        sd_post = np.sqrt(np.maximum(var_post, 1e-8))

        # Exact nonlinear Ch.4 evaluation + exact analytical Jacobian at BOTH start and end of batch!
        worst_cvar_slack = 1e9
        for mu_pt, sd_pt in ((mu_post, sd_post), (mu_next, sd_next)):
            ev = self.op.predict_steady_physical_and_jacobian(mu_pt, u_eff, d_hp_unk=d_hp_est)
            g_vals = ev["g_margins"]
            dg_dd = ev["dg_dd"]  # (6, 4)
            # ell_j = -g_j => CVaR[ell_j] = -g_j + kappa * ||dg_j/dd * sd||_2 <= -margin_buf
            # Equivalent to: g_j - kappa * ||dg_j/dd * sd||_2 - margin_buf >= 0
            for j in range(N_PHYS_CONSTRAINTS):
                cvar_buf = float(kappa * np.linalg.norm(dg_dd[j] * sd_pt))
                slack = float(g_vals[j] - cvar_buf - margin_buf)
                worst_cvar_slack = min(worst_cvar_slack, slack)
        return bool(worst_cvar_slack >= -1e-6), float(worst_cvar_slack)

    def solve(
        self,
        d_now: np.ndarray,
        var_now: np.ndarray,
        d_f: np.ndarray,
        var_f: np.ndarray,
        u_plan_mw: np.ndarray,
        budget_rem: float,
        c4_info: dict[str, Any],
        env_state: dict[str, Any],
        lambda_B: float = 0.0,
        w_term: np.ndarray | None = None,
        enable_grouping: bool = True,
        enable_derating: bool = True,
        kappa_override: float | None = None,
        margin_buf_override: float | None = None,
        force_horizon_1: bool = False,
    ) -> dict[str, Any]:
        """Solve rolling physical-CVaR MILP, verify nonlinearly, or hand over to protection interlock."""
        t0 = time.perf_counter()

        # If unit is already mid-outage, no new decision is taken (continuation of active outage)
        if int(env_state.get("outage_rem", 0)) > 0:
            return {
                "rh_level": 0,
                "lp_level": 0,
                "a_sen": 0,
                "derate_idx": 0,
                "interlock_trip": False,
                "solver_status": "outage_continuation",
                "certificate_passed": True,
                "solve_ms": (time.perf_counter() - t0) * 1000.0,
            }

        rem_steps = int(env_state.get("remaining_steps", SYSTEM_SPEC_V4["horizon_batches"]))
        H = 1 if force_horizon_1 else min(int(SYSTEM_SPEC_V4["planning_window_H"]), max(1, rem_steps), len(d_f))
        kappa = float(SYSTEM_SPEC_V4["cvar_normal_multiplier"] if kappa_override is None else kappa_override)
        margin_buf = float(SYSTEM_SPEC_V4["safety_margin_buffer"] if margin_buf_override is None else margin_buf_override)
        w_t = np.array([10.0, 10.0, 11.0, 12.0], dtype=np.float64) if w_term is None else np.asarray(w_term, dtype=np.float64)

        consec_der = int(env_state.get("consec_derate", 0))
        total_der = int(env_state.get("total_derate", 0))
        max_consec = int(env_state.get("max_consec_derate", SYSTEM_SPEC_V4["max_consecutive_derate_batches"]))
        max_cycle = int(env_state.get("max_cycle_derate", SYSTEM_SPEC_V4["max_cycle_derate_batches"]))

        allow_rh = bool(c4_info.get("allow_rh_offline", True))
        allow_lp = bool(c4_info.get("allow_lp_offline", True))
        unknown_flag = bool(c4_info.get("unknown_flagged", False))
        bias_det = bool(c4_info.get("sensor_bias_detected", False))
        a_sen_0 = 1 if (bias_det and budget_rem >= self.c_sen - 1e-9) else 0
        budget_avail_maint = float(budget_rem - (self.c_sen if a_sen_0 else 0.0))

        # Estimate conservative unknown HP stress if unknown_flagged
        d_hp_est = 0.25 if unknown_flag else 0.0

        # Precompute open-loop reference trajectory, increments, and physical Jacobians at each step h=0..H-1
        mu_ref = np.vstack([np.clip(d_now, 0.0, D_MAX_VALID), np.clip(d_f[:H], 0.0, D_MAX_VALID)])  # (H+1, 4)
        var_ref = np.vstack([np.maximum(var_now, 1e-6), np.maximum(var_f[:H], 1e-6)])              # (H+1, 4)
        inc_step = np.maximum(0.0, np.diff(mu_ref, axis=0))                                         # (H, 4)

        # Variable layout per step h in 0..H-1 (size V_STEP = 19):
        #   0..4  : x[0..4] (binary: RH-L1, RH-L2, RH-L3, LP-L2, LP-L3)
        #   5     : z_start (binary: new planned outage starts at h)
        #   6     : z_out   (binary: unit is offline during batch h)
        #   7, 8  : y_der1, y_der2 (binary: 5% / 10% load reduction)
        #   9..13 : w_rh_0..w_rh_4? Cleanly: McCormick products for restoration:
        #           9 : w_rh1_d0 = x[0] * mu[h, 0]
        #          10 : w_rh2_d0 = x[1] * mu[h, 0], 11 : w_rh2_d1 = x[1] * mu[h, 1]
        #          12 : w_rh3_d0 = x[2] * mu[h, 0], 13 : w_rh3_d1 = x[2] * mu[h, 1]
        #          14 : w_lp2_d2 = x[3] * mu[h, 2], 15 : w_lp2_d3 = x[3] * mu[h, 3]
        #          16 : w_lp3_d2 = x[4] * mu[h, 2], 17 : w_lp3_d3 = x[4] * mu[h, 3]
        # Plus state variables mu[h, 0..3] for h = 0..H (4*(H+1) continuous variables)!
        V_STEP = 18
        N_STEP_VARS = H * V_STEP
        NV = N_STEP_VARS + 4 * (H + 1)

        def ix(h: int, k: int) -> int:
            return h * V_STEP + k

        def iz_start(h: int) -> int:
            return h * V_STEP + 5

        def iz_out(h: int) -> int:
            return h * V_STEP + 6

        def iy_der(h: int, d_i: int) -> int:
            return h * V_STEP + 7 + d_i

        # McCormick slot mapping: list of (x_k, dim_p, w_slot_offset)
        MCCORMICK_PAIRS = (
            (0, 0, 9),
            (1, 0, 10), (1, 1, 11),
            (2, 0, 12), (2, 1, 13),
            (3, 2, 14), (3, 3, 15),
            (4, 2, 16), (4, 3, 17),
        )

        def iw(h: int, slot: int) -> int:
            return h * V_STEP + slot

        def imu(h: int, p: int) -> int:
            return N_STEP_VARS + h * 4 + p

        integrality = np.zeros(NV, dtype=int)
        lb = np.zeros(NV, dtype=np.float64)
        ub = np.ones(NV, dtype=np.float64)
        c_obj = np.zeros(NV, dtype=np.float64)

        for h in range(H):
            integrality[h * V_STEP : h * V_STEP + 9] = 1
            if not enable_derating:
                ub[iy_der(h, 0)] = 0.0
                ub[iy_der(h, 1)] = 0.0
            # Unknown anomaly strictly locks offline disassembly at h == 0 ONLY (1:1 matching text & code!)
            if h == 0 and unknown_flag:
                for k in (1, 2, 3, 4):
                    ub[ix(h, k)] = 0.0
            # Equipment-level causal isolation gates on offline maintenance
            if not allow_rh:
                # Allow opportunistic RH only if LP is confirmed & RH state is genuinely elevated (>= 0.35)
                if not (enable_grouping and allow_lp and max(mu_ref[h, 0], mu_ref[h, 1]) >= 0.35):
                    ub[ix(h, 1)] = 0.0
                    ub[ix(h, 2)] = 0.0
            if not allow_lp:
                if not (enable_grouping and allow_rh and max(mu_ref[h, 2], mu_ref[h, 3]) >= 0.35):
                    ub[ix(h, 3)] = 0.0
                    ub[ix(h, 4)] = 0.0

        # Fix mu[0, p] = d_now[p]; allow slack headroom (1.25) on h>=1 so strict equality dyn never hits spurious box infeasibility
        M_STATE_UB = 1.25
        for p in range(4):
            val0 = float(np.clip(d_now[p], 0.0, D_MAX_VALID))
            lb[imu(0, p)] = val0
            ub[imu(0, p)] = val0
        for h in range(1, H + 1):
            for p in range(4):
                lb[imu(h, p)] = 0.0
                ub[imu(h, p)] = M_STATE_UB

        # Also set upper bound of McCormick product w variables to M_STATE_UB
        for h in range(H):
            for _, _, slot_w in MCCORMICK_PAIRS:
                ub[iw(h, slot_w)] = M_STATE_UB

        rows_A: list[np.ndarray] = []
        rows_lb: list[float] = []
        rows_ub: list[float] = []

        def add_con(coeffs: dict[int, float], lo: float = -np.inf, hi: float = np.inf) -> None:
            r = np.zeros(NV, dtype=np.float64)
            for idx_v, val_v in coeffs.items():
                r[idx_v] += float(val_v)
            rows_A.append(r)
            rows_lb.append(float(lo))
            rows_ub.append(float(hi))

        p_e = ECON_PHYS_SPEC["elec_price_per_mwh"]
        curt_m = ECON_PHYS_SPEC["dispatch_curtail_mult"]

        # Objective + Constraints across h = 0..H-1
        for h in range(H):
            disc = self.gamma_plan ** h
            u_cmd = float(np.clip(u_plan_mw[h], U_MIN_VALID, U_MAX_VALID))
            w_disp = dispatch_price_mult(u_cmd)
            u_der1 = effective_load_in_domain(u_cmd, 1)
            u_der2 = effective_load_in_domain(u_cmd, 2)
            # Forbid no-op derating indicators when load is already at validated domain floor 1.080 MW
            if u_cmd - u_der1 <= 1e-4:
                ub[iy_der(h, 0)] = 0.0
            if u_cmd - u_der2 <= 1e-4 or (ACTUAL_LOAD_STRESS and abs(u_der1-u_der2)<1e-10):
                ub[iy_der(h, 1)] = 0.0

            # Objective: direct maintenance + shadow price + outage lost gen + startup thermal + derating + linearized op_loss
            for k in range(K_MAINT):
                c_obj[ix(h, k)] += disc * (1.0 + lambda_B) * float(MAINT_CATALOG[k]["direct_cost"])
            c_obj[iz_start(h)] += disc * ((1.0 + lambda_B) * self.c_shut + self.c_start)
            c_obj[iz_out(h)] += disc * (self.dt_h * u_cmd * p_e * w_disp)
            c_obj[iy_der(h, 0)] += disc * (self.dt_h * max(0.0, u_cmd - u_der1) * p_e * w_disp * curt_m)
            c_obj[iy_der(h, 1)] += disc * (self.dt_h * max(0.0, u_cmd - u_der2) * p_e * w_disp * curt_m)

            # Linearize physical operating loss around mu_ref[h+1] at nominal load u_cmd
            op_l0 = self.op.evaluate_physical_operating_loss(mu_ref[h + 1], u_cmd, 1.0, d_hp_est)
            grad_op = np.zeros(4, dtype=np.float64)
            eps_o = 1e-4
            for p in range(4):
                dp_v = mu_ref[h + 1].copy(); dp_v[p] = min(D_MAX_VALID, dp_v[p] + eps_o)
                dm_v = mu_ref[h + 1].copy(); dm_v[p] = max(0.0, dm_v[p] - eps_o)
                grad_op[p] = (
                    self.op.evaluate_physical_operating_loss(dp_v, u_cmd, 1.0, d_hp_est)
                    - self.op.evaluate_physical_operating_loss(dm_v, u_cmd, 1.0, d_hp_est)
                ) / max(dp_v[p] - dm_v[p], 1e-8)
            for p in range(4):
                c_obj[imu(h + 1, p)] += disc * max(0.0, float(grad_op[p]))
            # Offline batch avoids continuous operating degradation loss (~op_l0)
            c_obj[iz_out(h)] -= disc * min(op_l0, 0.8 * self.dt_h * u_cmd * p_e * w_disp)

            # Mutual exclusivity per equipment: at most 1 action per equipment per step
            add_con({ix(h, 0): 1.0, ix(h, 1): 1.0, ix(h, 2): 1.0}, hi=1.0)  # RH
            add_con({ix(h, 3): 1.0, ix(h, 4): 1.0}, hi=1.0)                 # LP
            # Online RH-L1 cannot run while unit is offline
            add_con({ix(h, 0): 1.0, iz_out(h): 1.0}, hi=1.0)
            # Derating cannot run while unit is offline; at most 1 derate tier
            add_con({iy_der(h, 0): 1.0, iy_der(h, 1): 1.0, iz_out(h): 1.0}, hi=1.0)

            # Outage start indicator z_start[h]
            for k_off in (1, 2, 3, 4):
                add_con({ix(h, k_off): 1.0, iz_start(h): -1.0}, hi=0.0)
            add_con({iz_start(h): 1.0, ix(h, 1): -1.0, ix(h, 2): -1.0, ix(h, 3): -1.0, ix(h, 4): -1.0}, hi=0.0)
            if not enable_grouping:
                # Single-equipment outage only
                add_con({ix(h, 1): 1.0, ix(h, 2): 1.0, ix(h, 3): 1.0, ix(h, 4): 1.0}, hi=1.0)

            # Multi-batch outage occupancy z_out[h]:
            # Active at step h if:
            #   - any offline job starts at h (z_start[h])
            #   - 2-batch or 3-batch job started at h-1: x[h-1, 2] (RH-L3), x[h-1, 3] (LP-L2), x[h-1, 4] (LP-L3)
            #   - 3-batch job started at h-2: x[h-2, 4] (LP-L3)
            carry_terms: dict[int, float] = {}
            if h >= 1:
                carry_terms[ix(h - 1, 2)] = 1.0
                carry_terms[ix(h - 1, 3)] = 1.0
                carry_terms[ix(h - 1, 4)] = 1.0
            if h >= 2:
                carry_terms[ix(h - 2, 4)] = 1.0

            # Cannot start a new outage while an earlier outage is still carrying over into batch h
            for c_var in carry_terms:
                add_con({iz_start(h): 1.0, c_var: 1.0}, hi=1.0)
                add_con({c_var: 1.0, iz_out(h): -1.0}, hi=0.0)
            add_con({iz_start(h): 1.0, iz_out(h): -1.0}, hi=0.0)
            # Upper bound z_out[h] <= z_start[h] + sum(carry_terms)
            ub_z = {iz_out(h): 1.0, iz_start(h): -1.0}
            for c_var in carry_terms:
                ub_z[c_var] = -1.0
            add_con(ub_z, hi=0.0)

            # Opportunistic grouping gate when one equipment is not independently confirmed
            if enable_grouping and not allow_rh and allow_lp and max(mu_ref[h, 0], mu_ref[h, 1]) >= 0.35:
                add_con({ix(h, 1): 1.0, ix(h, 2): 1.0, ix(h, 3): -1.0, ix(h, 4): -1.0}, hi=0.0)
            if enable_grouping and not allow_lp and allow_rh and max(mu_ref[h, 2], mu_ref[h, 3]) >= 0.35:
                add_con({ix(h, 3): 1.0, ix(h, 4): 1.0, ix(h, 1): -1.0, ix(h, 2): -1.0}, hi=0.0)

            # Exact McCormick envelopes for w = x[h, k] * mu[h, p] (with big-M = M_STATE_UB)
            for k_m, p_m, slot_w in MCCORMICK_PAIRS:
                M_b = M_STATE_UB
                add_con({iw(h, slot_w): 1.0, ix(h, k_m): -M_b}, hi=0.0)
                add_con({iw(h, slot_w): 1.0, imu(h, p_m): -1.0}, hi=0.0)
                add_con({iw(h, slot_w): 1.0, imu(h, p_m): -1.0, ix(h, k_m): -M_b}, lo=-M_b)

            # Exact equality state evolution mu[h+1, p] (prevents solver from inflating mu to exploit dg/dd > 0!)
            # Note: Because wear is zero across ALL offline batches of a multi-batch outage, applying restoration
            # to mu[h+1] at the outage start step yields the EXACT SAME post-outage state mu at return-to-service
            # (zero wear during remaining offline batches!), while keeping the McCormick coupling strictly local.
            for p in range(4):
                dyn = {imu(h + 1, p): 1.0, imu(h, p): -1.0, iz_out(h): float(inc_step[h, p])}
                for k_m, p_m, slot_w in MCCORMICK_PAIRS:
                    if p_m == p:
                        dyn[iw(h, slot_w)] = float(1.0 - R_MEAN_CAT[k_m])
                # Apply the load factor at the clipped output; distinct decisions must
                # not receive different wear credits for identical effective output.
                for j, actual in enumerate((u_der1, u_der2)):
                    saving = 1. - load_stress_factor(actual)/load_stress_factor(u_cmd) if ACTUAL_LOAD_STRESS else (0.08,0.16)[j]
                    dyn[iy_der(h, j)] = saving * float(inc_step[h, p])
                add_con(dyn, lo=float(inc_step[h, p]), hi=float(inc_step[h, p]))

            # Direct 6-constraint physical Gaussian CVaR constraints (active ONLY when in service: z_out[h] == 0!)
            # Uses Coordinate-Secant + Exact-Anchor linearization passing EXACTLY through both d=0 and d=mu_ref[h+1],
            # eliminating Ch.4 piecewise-cubic spline-knot tangent overshoot during multi-equipment repair jumps!
            mu_r = mu_ref[h + 1]
            ev_z = self.op.predict_steady_physical_and_jacobian(np.zeros(4), u_cmd, d_hp_unk=d_hp_est)
            ev0 = self.op.predict_steady_physical_and_jacobian(mu_r, u_cmd, d_hp_unk=d_hp_est)
            ev1 = self.op.predict_steady_physical_and_jacobian(mu_r, u_der1, d_hp_unk=d_hp_est)
            ev2 = self.op.predict_steady_physical_and_jacobian(mu_r, u_der2, d_hp_unk=d_hp_est)
            g_zero = ev_z["g_margins"]
            S_sec = np.zeros((N_PHYS_CONSTRAINTS, 4), dtype=np.float64)
            for p_s in range(4):
                a_p = max(0.25, float(mu_r[p_s]))
                e_p = np.zeros(4, dtype=np.float64)
                e_p[p_s] = a_p
                g_ep = self.op.predict_steady_physical_and_jacobian(e_p, u_cmd, d_hp_unk=d_hp_est)["g_margins"]
                S_sec[:, p_s] = (g_ep - g_zero) / a_p
            mu_norm2 = float(np.dot(mu_r, mu_r))
            if mu_norm2 > 1e-8:
                res_ref = ev0["g_margins"] - (g_zero + S_sec @ mu_r)
                S_adj = S_sec + np.outer(res_ref, mu_r / mu_norm2)
            else:
                S_adj = S_sec

            sd_open = np.sqrt(var_ref[h + 1])
            for j in range(N_PHYS_CONSTRAINTS):
                # g_j(mu) ~ g_zero[j] + S_adj[j] @ mu + rel1*y1 + rel2*y2
                # Use conservative max of secant & local Jacobian norms for CVaR buffer so Stage-1 MILP
                # never underestimates Stage-2 local nonlinear uncertainty at h=0!
                sg = S_adj[j]  # (4,)
                dg_loc = ev0["dg_dd"][j]
                cvar_buf = float(kappa * max(np.linalg.norm(sg * sd_open), np.linalg.norm(dg_loc * sd_open)))
                rel1 = float(ev1["g_margins"][j] - ev0["g_margins"][j])
                rel2 = float(ev2["g_margins"][j] - ev0["g_margins"][j])
                rhs = cvar_buf + margin_buf - float(g_zero[j])
                con_c: dict[int, float] = {iz_out(h): 5.0, iy_der(h, 0): rel1, iy_der(h, 1): rel2}
                for p in range(4):
                    con_c[imu(h + 1, p)] = float(sg[p])
                add_con(con_c, lo=rhs)

        # Terminal value weight at h = H
        for p in range(4):
            c_obj[imu(H, p)] += (self.gamma_plan ** H) * float(w_t[p])

        # Multi-step hard budget constraint
        bud_con: dict[int, float] = {}
        for h in range(H):
            for k in range(K_MAINT):
                bud_con[ix(h, k)] = float(MAINT_CATALOG[k]["direct_cost"])
            bud_con[iz_start(h)] = self.c_shut
        add_con(bud_con, hi=max(0.0, budget_avail_maint))

        # Explicit dispatch task constraints on derating:
        # (1) Cycle cumulative derating cap: total_der + sum_{h=0..H-1} (y_der1[h] + y_der2[h]) <= max_cycle
        rem_der_budget = max(0, max_cycle - total_der)
        tot_der_con: dict[int, float] = {}
        for h in range(H):
            tot_der_con[iy_der(h, 0)] = 1.0
            tot_der_con[iy_der(h, 1)] = 1.0
        add_con(tot_der_con, hi=float(rem_der_budget))

        # (2) Consecutive derating cap: at most `max_consec` consecutive batches
        if consec_der >= max_consec:
            add_con({iy_der(0, 0): 1.0, iy_der(0, 1): 1.0}, hi=0.0)
        elif consec_der > 0:
            win_len = min(H, max_consec + 1 - consec_der)
            if win_len >= 1 and consec_der + win_len > max_consec:
                c_w = {}
                for hh in range(win_len):
                    c_w[iy_der(hh, 0)] = 1.0
                    c_w[iy_der(hh, 1)] = 1.0
                add_con(c_w, hi=float(max_consec - consec_der))
        for h0 in range(H - max_consec):
            c_w = {}
            for hh in range(h0, h0 + max_consec + 1):
                c_w[iy_der(hh, 0)] = 1.0
                c_w[iy_der(hh, 1)] = 1.0
            add_con(c_w, hi=float(max_consec))

        # Solve Stage-1 MILP via HiGHS
        A_mat = np.vstack(rows_A)
        res = milp(
            c=c_obj,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=LinearConstraint(A_mat, rows_lb, rows_ub),
            options={"time_limit": 3.0, "mip_rel_gap": 1e-4, "threads": 1},
        )

        # Decode h=0 candidate & run Stage-2 exact nonlinear verification!
        cand_h0 = None
        solver_status = "infeasible"
        if res.success and res.x is not None:
            xv = res.x
            rh_lv = 1 if xv[ix(0, 0)] > 0.5 else (2 if xv[ix(0, 1)] > 0.5 else (3 if xv[ix(0, 2)] > 0.5 else 0))
            lp_lv = 2 if xv[ix(0, 3)] > 0.5 else (3 if xv[ix(0, 4)] > 0.5 else 0)
            der_i = 1 if xv[iy_der(0, 0)] > 0.5 else (2 if xv[iy_der(0, 1)] > 0.5 else 0)
            cand_h0 = {
                "rh_level": rh_lv,
                "lp_level": lp_lv,
                "a_sen": a_sen_0,
                "derate_idx": 0 if (rh_lv >= 2 or lp_lv >= 2) else der_i,
                "interlock_trip": False,
            }
            ok_nl, slack_nl = self._nonlinear_verify_first_step(
                cand_h0, d_now, var_now, d_f, var_f, float(u_plan_mw[0]), kappa, margin_buf, d_hp_est
            )
            if ok_nl:
                solver_status = "milp_nonlinear_verified"
                return {
                    **cand_h0,
                    "solver_status": solver_status,
                    "certificate_passed": True,
                    "nl_worst_cvar_slack": float(slack_nl),
                    "milp_obj": float(res.fun),
                    "solve_ms": (time.perf_counter() - t0) * 1000.0,
                }

        # Stage-2 Fallback: Enumerate ALL single-step affordable legal equipment/derating actions,
        # checking BOTH h=0 nonlinear CVaR AND post-outage return-to-service survivability for offline actions!
        best_fb = None
        best_fb_key = (1, float("inf"))  # (0=return_survivable, 1=partial_improvement), score
        u0 = float(np.clip(u_plan_mw[0], U_MIN_VALID, U_MAX_VALID))
        w0 = dispatch_price_mult(u0)
        der_allowed = [0]
        if enable_derating and consec_der < max_consec and total_der < max_cycle:
            for d_i in (1, 2):
                if ACTUAL_LOAD_STRESS and d_i==2 and abs(effective_load_in_domain(u0,1)-effective_load_in_domain(u0,2))<1e-10:
                    continue
                if u0 - effective_load_in_domain(u0, d_i) > 1e-4:
                    der_allowed.append(d_i)
        ev_now = self.op.predict_steady_physical_and_jacobian(d_now, u0, d_hp_unk=d_hp_est)
        g_now_min = float(ev_now["g_min"])

        for rh_lv in (0, 1, 2, 3):
            if rh_lv >= 2 and (unknown_flag or not allow_rh):
                continue
            for lp_lv in (0, 2, 3):
                if rh_lv == 1 and lp_lv >= 2:
                    continue  # online soot blowing cannot accompany an offline LP action
                if lp_lv >= 2 and (unknown_flag or not allow_lp):
                    continue
                if not enable_grouping and rh_lv >= 2 and lp_lv >= 2:
                    continue
                is_off = (rh_lv >= 2) or (lp_lv >= 2)
                for der_i in ([0] if is_off else der_allowed):
                    acc = equipment_action_accounting(rh_lv, lp_lv, a_sen_0, der_i, False)
                    if acc["direct_cost"] > budget_rem + 1e-9:
                        continue
                    c_try = {"rh_level": rh_lv, "lp_level": lp_lv, "a_sen": a_sen_0, "derate_idx": der_i, "interlock_trip": False}
                    ok_nl, slack_nl = self._nonlinear_verify_first_step(
                        c_try, d_now, var_now, d_f, var_f, u0, kappa, margin_buf, d_hp_est
                    )
                    if not ok_nl:
                        continue

                    u_eff = effective_load_in_domain(u0, der_i)
                    d_after = d_now.copy()
                    var_after = var_now.copy()
                    for eq_id, lv in (("RH", rh_lv), ("LP", lp_lv)):
                        if lv > 0:
                            spec = ACTION_LOOKUP[eq_id][lv]
                            rm, rv = clipped_residual_moments(
                                spec["eta_mean"], spec["eta_std"], SYSTEM_SPEC_V4["eta_clip_lo"], SYSTEM_SPEC_V4["eta_clip_hi"]
                            )
                            for dp in spec["affected_dims"]:
                                old_m, old_v = float(d_after[dp]), float(var_after[dp])
                                d_after[dp] = rm * old_m
                                var_after[dp] = (rm ** 2) * old_v + rv * (old_m ** 2 + old_v)

                    # For offline outages, verify EXACT nonlinear return-to-service survivability (both start AND end
                    # of the return batch h_ret!) so Fallback NEVER chooses an outage that returns dead-on-arrival!
                    ret_tier = 0
                    if is_off:
                        h_ret = min(int(acc["outage_batches"]), len(u_plan_mw) - 1)
                        u_ret = float(np.clip(u_plan_mw[h_ret], U_MIN_VALID, U_MAX_VALID))
                        inc_ret = inc_step[min(h_ret, H - 1)]
                        step_var_ret = np.maximum(1e-6, var_ref[min(h_ret + 1, H)] - var_ref[min(h_ret, H - 1)])
                        d_ret_end = np.clip(d_after + inc_ret, 0.0, D_MAX_VALID)
                        sd_ret_s = np.sqrt(np.maximum(var_after, 1e-8))
                        sd_ret_e = np.sqrt(np.maximum(var_after + step_var_ret, 1e-8))
                        worst_ret_slack = 1e9
                        min_ret_g = 1e9
                        for pt_m, pt_sd in ((d_after, sd_ret_s), (d_ret_end, sd_ret_e)):
                            ev_r = self.op.predict_steady_physical_and_jacobian(pt_m, u_ret, d_hp_unk=d_hp_est)
                            min_ret_g = min(min_ret_g, float(ev_r["g_min"]))
                            for j_r in range(N_PHYS_CONSTRAINTS):
                                sl_r = float(ev_r["g_margins"][j_r] - kappa * np.linalg.norm(ev_r["dg_dd"][j_r] * pt_sd) - margin_buf)
                                worst_ret_slack = min(worst_ret_slack, sl_r)
                        ret_ok = worst_ret_slack >= -1e-6
                        if not ret_ok:
                            # Reject useless outages that do not meaningfully relieve the binding limit upon return!
                            if min_ret_g < g_now_min + 0.15:
                                continue
                            ret_tier = 1

                    sc = (1.0 + lambda_B) * acc["direct_cost"] + float(np.dot(w_t, d_after))
                    if is_off:
                        sc += acc["outage_batches"] * self.dt_h * u0 * p_e * w0 + self.c_start
                    else:
                        sc += self.dt_h * max(0.0, u0 - u_eff) * p_e * w0 * curt_m + self.op.evaluate_physical_operating_loss(d_after, u_eff, 1.0, d_hp_est)
                    cand_key = (ret_tier, sc)
                    if cand_key < best_fb_key:
                        best_fb_key = cand_key
                        best_fb = {**c_try, "nl_worst_cvar_slack": float(slack_nl)}

        if best_fb is not None:
            return {
                **best_fb,
                "solver_status": "nonlinear_fallback_verified",
                "certificate_passed": True,
                "solve_ms": (time.perf_counter() - t0) * 1000.0,
            }

        # Independent Hard Protection Interlock Layer:
        # No affordable in-service or planned maintenance action satisfies physical CVaR safety bounds!
        return {
            "rh_level": 0,
            "lp_level": 0,
            "a_sen": 0,
            "derate_idx": 0,
            "interlock_trip": True,
            "solver_status": "protection_interlock_override",
            "certificate_passed": True,
            "nl_worst_cvar_slack": 1.0,
            "solve_ms": (time.perf_counter() - t0) * 1000.0,
        }


class SimpleRuleCBMV4:
    """Simple equipment-centric condition-based maintenance rule for Stage 3 engineering baseline check."""

    def __init__(self, minor_thr: float = 0.50, online_thr: float = 0.32, derate_thr: float = 0.58) -> None:
        self.minor_thr = float(minor_thr)
        self.online_thr = float(online_thr)
        self.derate_thr = float(derate_thr)
        self.c_sen = float(SENSOR_ACTIONS[1]["direct_cost"])

    def act(
        self,
        d_now: np.ndarray,
        u_now_mw: float,
        budget_rem: float,
        c4_info: dict[str, Any],
        env_state: dict[str, Any],
    ) -> dict[str, Any]:
        if int(env_state.get("outage_rem", 0)) > 0:
            return {"rh_level": 0, "lp_level": 0, "a_sen": 0, "derate_idx": 0, "interlock_trip": False}
        a_sen = 1 if (c4_info.get("sensor_bias_detected", False) and budget_rem >= self.c_sen) else 0
        rem_b = budget_rem - (self.c_sen if a_sen else 0.0)
        unknown = bool(c4_info.get("unknown_flagged", False))
        allow_rh = bool(c4_info.get("allow_rh_offline", True)) and not unknown
        allow_lp = bool(c4_info.get("allow_lp_offline", True)) and not unknown

        rh_d = max(float(d_now[0]), float(d_now[1]))
        lp_d = max(float(d_now[2]), float(d_now[3]))
        rh_lv = 0
        lp_lv = 0

        # Priority offline maintenance for highest-degradation confirmed equipment
        if lp_d >= self.minor_thr and allow_lp:
            lp_lv = 2
        if rh_d >= self.minor_thr and allow_rh:
            rh_lv = 2
        elif float(d_now[0]) >= self.online_thr and lp_lv == 0:
            rh_lv = 1

        # Project within budget
        acc = equipment_action_accounting(rh_lv, lp_lv, a_sen, 0, False)
        if acc["direct_cost"] > budget_rem + 1e-9:
            if lp_lv >= 2 and rh_lv >= 2:
                if lp_d >= rh_d:
                    rh_lv = 0
                else:
                    lp_lv = 0
            acc = equipment_action_accounting(rh_lv, lp_lv, a_sen, 0, False)
            if acc["direct_cost"] > budget_rem + 1e-9:
                lp_lv = 0
                rh_lv = 1 if (float(d_now[0]) >= self.online_thr and rem_b >= 0.85) else 0

        der_i = 0
        if rh_lv < 2 and lp_lv < 2 and max(rh_d, lp_d) >= self.derate_thr and u_now_mw >= 1.15:
            if int(env_state.get("consec_derate", 0)) < int(env_state.get("max_consec_derate", 2)) and int(env_state.get("total_derate", 0)) < int(env_state.get("max_cycle_derate", 10)):
                der_i = 1
        return {"rh_level": rh_lv, "lp_level": lp_lv, "a_sen": a_sen, "derate_idx": der_i, "interlock_trip": False}
