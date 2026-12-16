"""Stage 4 Shared Core (v004): Unified 3D Engineering Metrics (Safety / Availability / Economy),
All Comparative Policies (Periodic-TBM, Simple-Rule-CBM, Pure-PPO, Static-RH-MILP,
Init-Terminal-Cost [No PPO], MG-RCMD [Full PPO]), and Parallel Full-Pipeline Evaluation Harness.

Strict engineering fairness & zero-leakage guarantees:
  - Every method shares the EXACT same equipment action space, multi-batch outage dynamics,
    6 physical run-limits, independent hardware protection interlock, dispatch task caps,
    and hard budget ledger conservation.
  - Strictly distinguishes:
      * in_service_viol_rate_pct vs full_cycle_viol_rate_pct
      * proactive_shutdowns vs hardware_interlock_trips vs forced_standby_batches vs planned_outage_batches
      * actual executed derating % (NOT nominal 5%/10% action tags)
  - All validation & final test evaluations (`test_aligned`, `test_v004_fresh`) execute the 100% REAL
    Ch.2 frozen K*=12 motif reconstructor + REAL Ch.4 raw-port EOS tracer + REAL frozen calibrated
    4D predictor (`models/predictor_4d_frozen.json`) + inner MILP.
"""
from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
sys.dont_write_bytecode = True

import concurrent.futures as cf
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

V004_DIR = Path(__file__).resolve().parent
if str(V004_DIR) not in sys.path:
    sys.path.insert(0, str(V004_DIR))

from guard_c5_v004 import EXP_ROOT, load_json
from c5_v004_domain_and_physics import U_MAX_VALID, U_MIN_VALID, get_shared_operator_v4
from c5_v004_equipment_actions import (
    ACTION_LOOKUP,
    SENSOR_ACTIONS,
    SYSTEM_SPEC_V4,
    effective_load_in_domain,
    equipment_action_accounting,
)
from c5_v004_env_and_inheritance import (
    Ch4AlignedOnlineTracer,
    EpisodeSpecV4,
    MGDIP4DFilterV4,
    ThermalMaintEnvV4,
)
from c5_v004_static_planner_milp import RollingPhysicalCVaRMILPV4, SimpleRuleCBMV4


# ==============================================================================
# 1. Shared 16-Dim Belief / Budget / Horizon / Load Feature Vector
# ==============================================================================
STATE_DIM_V4 = 16


def build_rl_state_v4(
    d_hat: np.ndarray,
    var_hat: np.ndarray,
    u_plan_mw: np.ndarray,
    budget_rem: float,
    budget_max: float,
    rem_steps: int,
    consec_der: int,
    total_der: int,
    c4_info: dict[str, Any],
) -> np.ndarray:
    T = float(SYSTEM_SPEC_V4["horizon_batches"])
    sd_hat = np.sqrt(np.maximum(var_hat, 1e-8))
    u_h = np.asarray(u_plan_mw[:5], dtype=np.float64)
    u_mean_n = (float(np.mean(u_h)) - U_MIN_VALID) / (U_MAX_VALID - U_MIN_VALID)
    u_max_n = (float(np.max(u_h)) - U_MIN_VALID) / (U_MAX_VALID - U_MIN_VALID)
    b_abs_n = float(np.clip(budget_rem / 26.0, 0.0, 1.2))
    b_rel_n = float(np.clip(budget_rem / max(budget_max, 1.0), 0.0, 1.0))
    rem_frac = float(np.clip(rem_steps / T, 0.0, 1.0))
    der_rem_n = float(np.clip((SYSTEM_SPEC_V4["max_cycle_derate_batches"] - total_der) / max(1, SYSTEM_SPEC_V4["max_cycle_derate_batches"]), 0.0, 1.0))
    can_der = 1.0 if (consec_der < SYSTEM_SPEC_V4["max_consecutive_derate_batches"] and total_der < SYSTEM_SPEC_V4["max_cycle_derate_batches"]) else 0.0
    allow_rh = 1.0 if c4_info.get("allow_rh_offline", False) else 0.0
    allow_lp = 1.0 if c4_info.get("allow_lp_offline", False) else 0.0
    unk_f = 1.0 if c4_info.get("unknown_flagged", False) else 0.0

    # 16 features: d_hat(4), sd_hat*10(4), b_abs, b_rel, rem_frac, der_rem, u_mean, u_max, allow_rh, allow_lp (or compact)
    # Use 16 clean bounded features:
    return np.array([
        float(d_hat[0]), float(d_hat[1]), float(d_hat[2]), float(d_hat[3]),
        float(np.clip(sd_hat[0] * 10.0, 0.0, 2.0)),
        float(np.clip(sd_hat[1] * 10.0, 0.0, 2.0)),
        float(np.clip(sd_hat[2] * 10.0, 0.0, 2.0)),
        float(np.clip(sd_hat[3] * 10.0, 0.0, 2.0)),
        b_abs_n,
        b_rel_n,
        rem_frac,
        der_rem_n * can_der,
        float(np.clip(u_mean_n, 0.0, 1.0)),
        float(np.clip(u_max_n, 0.0, 1.0)),
        allow_rh * (1.0 - unk_f),
        allow_lp * (1.0 - unk_f),
    ], dtype=np.float32)


# ==============================================================================
# 2. Periodic-TBM Baseline (Fixed-Interval Preventive Equipment Maintenance)
# ==============================================================================
class PeriodicTBMV4:
    """Standard fixed-interval time-based maintenance baseline (same equipment action space & plant interlock)."""

    def __init__(self, rh_l1_period: int = 8, rh_l2_period: int = 20, lp_l2_period: int = 16) -> None:
        self.rh_l1_period = int(rh_l1_period)
        self.rh_l2_period = int(rh_l2_period)
        self.lp_l2_period = int(lp_l2_period)

    def act(self, step_idx: int, budget_rem: float, env_state: dict[str, Any]) -> dict[str, Any]:
        if int(env_state.get("outage_rem", 0)) > 0:
            return {"rh_level": 0, "lp_level": 0, "a_sen": 0, "derate_idx": 0, "interlock_trip": False}
        s = int(step_idx)
        rh_lv = 0
        lp_lv = 0
        if s > 0 and (s % self.lp_l2_period == 0):
            lp_lv = 2
        if s > 0 and (s % self.rh_l2_period == 0):
            rh_lv = 2
        elif s > 0 and (s % self.rh_l1_period == 0) and lp_lv == 0:
            rh_lv = 1
        acc = equipment_action_accounting(rh_lv, lp_lv, 0, 0, False)
        if acc["direct_cost"] > budget_rem + 1e-9:
            if lp_lv >= 2 and rh_lv >= 2:
                rh_lv = 0
            acc = equipment_action_accounting(rh_lv, lp_lv, 0, 0, False)
            if acc["direct_cost"] > budget_rem + 1e-9:
                lp_lv = 0
                rh_lv = 1 if (rh_lv >= 1 and budget_rem >= 0.85) else 0
        return {"rh_level": rh_lv, "lp_level": lp_lv, "a_sen": 0, "derate_idx": 0, "interlock_trip": False}


# ==============================================================================
# 3. Pure-PPO End-to-End Discrete Policy (18 Legal Equipment+Derating Actions)
# ==============================================================================
# 18 discrete actions:
#   In-service (6): (rh in {0,1}, lp=0, der in {0,1,2})
#   Offline (11):   all (rh in {0,2,3}, lp in {0,2,3}) except (0,0), plus (rh=1 not allowed offline) -> 8 combos!
#   Total = 6 + 8 = 14 clean legal discrete actions!
PURE_PPO_ACTIONS: tuple[tuple[int, int, int], ...] = (
    (0, 0, 0), (0, 0, 1), (0, 0, 2),
    (1, 0, 0), (1, 0, 1), (1, 0, 2),
    (2, 0, 0), (3, 0, 0),
    (0, 2, 0), (0, 3, 0),
    (2, 2, 0), (2, 3, 0), (3, 2, 0), (3, 3, 0),
)


class PurePPOActorCriticV4(nn.Module):
    def __init__(self, obs_dim: int = STATE_DIM_V4, n_act: int = len(PURE_PPO_ACTIONS)) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
        )
        self.pi = nn.Linear(64, n_act)
        self.v = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return self.pi(h), self.v(h).squeeze(-1)

    def action_mask_np(self, budget_rem: float, u_now_mw: float, c4_info: dict[str, Any], env_state: dict[str, Any]) -> np.ndarray:
        a_sen = 1 if (c4_info.get("sensor_bias_detected", False) and budget_rem >= SENSOR_ACTIONS[1]["direct_cost"]) else 0
        unk = bool(c4_info.get("unknown_flagged", False))
        allow_rh = bool(c4_info.get("allow_rh_offline", True)) and not unk
        allow_lp = bool(c4_info.get("allow_lp_offline", True)) and not unk
        can_der = (
            int(env_state.get("consec_derate", 0)) < int(env_state.get("max_consec_derate", 2))
            and int(env_state.get("total_derate", 0)) < int(env_state.get("max_cycle_derate", 10))
        )
        mask = np.zeros(len(PURE_PPO_ACTIONS), dtype=bool)
        for i, (rh_lv, lp_lv, der_i) in enumerate(PURE_PPO_ACTIONS):
            if rh_lv >= 2 and not allow_rh:
                continue
            if lp_lv >= 2 and not allow_lp:
                continue
            if der_i > 0 and (not can_der or (u_now_mw - effective_load_in_domain(u_now_mw, der_i) <= 1e-4)):
                continue
            acc = equipment_action_accounting(rh_lv, lp_lv, a_sen, der_i, False)
            if acc["direct_cost"] <= budget_rem + 1e-9:
                mask[i] = True
        mask[0] = True  # Hold is always legal
        return mask

    @torch.no_grad()
    def act_deterministic(self, state_np: np.ndarray, budget_rem: float, u_now_mw: float, c4_info: dict[str, Any], env_state: dict[str, Any]) -> dict[str, Any]:
        if int(env_state.get("outage_rem", 0)) > 0:
            return {"rh_level": 0, "lp_level": 0, "a_sen": 0, "derate_idx": 0, "interlock_trip": False}
        a_sen = 1 if (c4_info.get("sensor_bias_detected", False) and budget_rem >= SENSOR_ACTIONS[1]["direct_cost"]) else 0
        mask = self.action_mask_np(budget_rem, u_now_mw, c4_info, env_state)
        logits, _ = self.forward(torch.as_tensor(state_np, dtype=torch.float32).unsqueeze(0))
        lg = logits.squeeze(0).numpy()
        lg[~mask] = -1e9
        idx = int(np.argmax(lg))
        rh_lv, lp_lv, der_i = PURE_PPO_ACTIONS[idx]
        return {"rh_level": rh_lv, "lp_level": lp_lv, "a_sen": a_sen, "derate_idx": der_i, "interlock_trip": False}


# ==============================================================================
# 4. Outer Long-Horizon Coordinators: Init-Terminal-Cost (No PPO) & MG-RCMD (PPO)
# ==============================================================================
# Coordinator action space (5 continuous params):
#   a[0] -> lambda_B in [0.0, 6.0]   (budget scarcity shadow price)
#   a[1..4] -> w_term[0..3] in [0.0, 28.0] (4D terminal continuation degradation weights)
LAMBDA_B_MAX = 6.0
W_TERM_MAX = 28.0


def decode_coordinator_params(raw_u: np.ndarray) -> tuple[float, np.ndarray]:
    """Map unconstrained 5D vector via smooth sigmoid into (lambda_B in [0, 6], w_term in [0, 28]^4)."""
    sig = 1.0 / (1.0 + np.exp(-np.clip(raw_u, -10.0, 10.0)))
    lam_b = float(LAMBDA_B_MAX * sig[0])
    w_t = (W_TERM_MAX * sig[1:5]).astype(np.float64)
    return lam_b, w_t


class InitTerminalCostCoordinatorV4:
    """Non-PPO fitted long-horizon terminal-cost & budget-scarcity coordinator (3-way attribution comparator).

    Parameterized transparently by 6 interpretable coefficients fitted strictly on train/val WITHOUT PPO:
      - budget_need = c_need * rem_frac * (0.5 + 0.5 * sum(d_hat))
      - scarcity    = max(0, budget_need - budget_rem) / (budget_rem + 2.5)
      - lambda_B    = clip(lam_0 + lam_sc * scarcity, 0, LAMBDA_B_MAX)
      - w_term[p]   = clip(w_base[p] * (w_end + w_hor * rem_frac) * (1 + w_b * (budget_rem / 26.0)), 0, W_TERM_MAX)
    """

    def __init__(self, params: dict[str, float] | None = None) -> None:
        self.params = dict(params or {
            "c_need": 22.0,
            "lam_0": 0.0,
            "lam_sc": 2.2,
            "w_end": 0.15,
            "w_hor": 1.15,
            "w_b": 0.20,
            "w_scale_rh": 1.0,
            "w_scale_lp": 1.15,
        })

    def compute(self, d_hat: np.ndarray, budget_rem: float, rem_steps: int) -> tuple[float, np.ndarray]:
        p = self.params
        rem_frac = float(np.clip(rem_steps / float(SYSTEM_SPEC_V4["horizon_batches"]), 0.0, 1.0))
        d_sum = float(np.sum(np.clip(d_hat, 0.0, 1.0)))
        need = float(p["c_need"]) * rem_frac * (0.65 + 0.35 * d_sum)
        scarcity = max(0.0, need - float(budget_rem)) / (max(0.0, float(budget_rem)) + 2.5)
        lam_b = float(np.clip(float(p["lam_0"]) + float(p["lam_sc"]) * scarcity, 0.0, LAMBDA_B_MAX))

        hor_fac = float(p["w_end"]) + float(p["w_hor"]) * rem_frac
        bud_fac = 1.0 + float(p["w_b"]) * float(np.clip(budget_rem / 26.0, 0.0, 1.2))
        # Suppress terminal weight strictly in the final 3 steps so end-of-cycle avoids wasted overhauls
        if rem_steps <= 3:
            hor_fac *= rem_steps / 4.0
        base = np.array([
            10.0 * float(p["w_scale_rh"]),
            10.0 * float(p["w_scale_rh"]),
            11.0 * float(p["w_scale_lp"]),
            12.0 * float(p["w_scale_lp"]),
        ], dtype=np.float64)
        w_t = np.clip(base * hor_fac * bud_fac, 0.0, W_TERM_MAX)
        return lam_b, w_t

    def to_raw_target(self, d_hat: np.ndarray, budget_rem: float, rem_steps: int) -> np.ndarray:
        """Inverse sigmoid target kept strictly inside active gradient region [0.06, 0.94] for PPO warm-start."""
        lam_b, w_t = self.compute(d_hat, budget_rem, rem_steps)
        s0 = float(np.clip(lam_b / LAMBDA_B_MAX, 0.06, 0.94))
        s14 = np.clip(w_t / W_TERM_MAX, 0.06, 0.94)
        s_all = np.concatenate([[s0], s14])
        return np.log(s_all / (1.0 - s_all)).astype(np.float32)


class MGRCMDCoordinatorNetV4(nn.Module):
    """Outer PPO Gaussian actor-critic outputting (lambda_B, w_term[4]) for inner physical-CVaR MILP."""

    def __init__(self, obs_dim: int = STATE_DIM_V4, act_dim: int = 5) -> None:
        super().__init__()
        self.actor_body = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
        )
        self.actor_mean = nn.Linear(64, act_dim)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.85, dtype=torch.float32))
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu = self.actor_mean(self.actor_body(x))
        std = torch.exp(torch.clamp(self.log_std, -2.5, 0.3))
        v = self.critic(x).squeeze(-1)
        return mu, std, v

    @torch.no_grad()
    def predict_params(self, state_np: np.ndarray) -> tuple[float, np.ndarray]:
        mu, _, _ = self.forward(torch.as_tensor(state_np, dtype=torch.float32).unsqueeze(0))
        return decode_coordinator_params(mu.squeeze(0).numpy())


# ==============================================================================
# 5. Fast Calibrated Front-End Simulator (ONLY for Inner PPO Rollouts on `train`)
# ==============================================================================
class FastCalibratedTracerV4:
    """Fast observation-error surrogate calibrated strictly on `train` tracer statistics for rapid PPO training.

    NEVER used for validation selection or test evaluation (which ALWAYS run the real Ch.2+Ch.4 pipeline!).
    """

    def __init__(self, tracer_stats_train: dict[str, Any]) -> None:
        self.std_norm = np.asarray(tracer_stats_train["normal_obs_std_4d"], dtype=np.float64)
        self.std_corr = np.asarray(tracer_stats_train["corrupt_obs_std_4d"], dtype=np.float64)
        self.cov_norm = np.diag(np.maximum(np.asarray(tracer_stats_train["normal_cov_diag_med_4d"], dtype=np.float64), 4e-4))
        self.cov_corr = np.diag(np.maximum(np.asarray(tracer_stats_train["corrupt_cov_diag_med_4d"], dtype=np.float64), 6e-4))
        self.bias_tpr = float(tracer_stats_train["bias_tpr"])
        self.unk_tpr = float(tracer_stats_train["unknown_hp_tpr"])

    def sample_c4_info(self, obs: dict[str, Any], corrupt: bool, rng: np.random.Generator) -> dict[str, Any]:
        tr = obs["_truth"]
        d_true = tr["d_true"]
        b_true = float(tr["b_tr_true"])
        hp_true = float(tr["d_hp_true"])
        sd = self.std_corr if corrupt else self.std_norm
        cov = self.cov_corr if corrupt else self.cov_norm
        d_obs = np.clip(d_true + rng.normal(0.0, sd, size=4), 0.0, 1.0)
        bias_det = bool(abs(b_true) >= 1.5 and rng.random() < self.bias_tpr)
        unk_flag = bool(hp_true >= 0.15 and rng.random() < self.unk_tpr)
        if hp_true >= 0.15:
            d_obs = np.clip(d_obs + np.array([0.0, 0.0, 0.04, 0.08]), 0.0, 1.0)
        allow_rh = bool((d_obs[0] >= 0.16 or d_obs[1] >= 0.16) and not unk_flag)
        allow_lp = bool((d_obs[2] >= 0.18 or d_obs[3] >= 0.18) and not unk_flag)
        return {
            "d_obs": d_obs,
            "cov_obs": cov,
            "sensor_bias_detected": bias_det,
            "unknown_flagged": unk_flag,
            "allow_rh_offline": allow_rh,
            "allow_lp_offline": allow_lp,
        }


# ==============================================================================
# 6. Unified Full-Pipeline Episode Rollout & 3D Metric Aggregation (Check #1)
# ==============================================================================
_W_OP = None
_W_TRACER = None
_W_MILP = None


def _init_worker_objects():
    global _W_OP, _W_TRACER, _W_MILP
    if _W_OP is None:
        _W_OP = get_shared_operator_v4()
        _W_TRACER = Ch4AlignedOnlineTracer(_W_OP)
        _W_MILP = RollingPhysicalCVaRMILPV4(_W_OP)
    return _W_OP, _W_TRACER, _W_MILP


def _rollout_worker(task: dict[str, Any]) -> dict[str, Any]:
    op, tracer, milp_p = _init_worker_objects()
    ep: EpisodeSpecV4 = task["ep"]
    budget_max: float = float(task["budget_max"])
    method: str = str(task["method"])
    pred_cfg: dict[str, Any] = task["pred_cfg"]
    env_kwargs: dict[str, Any] = task.get("env_kwargs", {})
    ablation: dict[str, Any] = task.get("ablation", {})
    coord_spec: dict[str, Any] | None = task.get("coord_spec")
    pure_ppo_state_dict = task.get("pure_ppo_state_dict")
    record_actions: bool = bool(task.get("record_actions", False))

    env = ThermalMaintEnvV4(op=op, **env_kwargs)
    flt = MGDIP4DFilterV4(calibrated_cfg=pred_cfg)
    obs = env.reset(ep, budget_max=budget_max)

    tbm = PeriodicTBMV4()
    rule = SimpleRuleCBMV4()
    init_coord = InitTerminalCostCoordinatorV4(coord_spec["init_params"]) if (coord_spec and "init_params" in coord_spec) else None
    rl_net = None
    if coord_spec and "rl_state_dict" in coord_spec:
        rl_net = MGRCMDCoordinatorNetV4()
        rl_net.load_state_dict(coord_spec["rl_state_dict"])
        rl_net.eval()
    pure_net = None
    if pure_ppo_state_dict is not None:
        pure_net = PurePPOActorCriticV4()
        pure_net.load_state_dict(pure_ppo_state_dict)
        pure_net.eval()

    recon_mode = str(ablation.get("recon_mode", "motif"))
    enable_loc = bool(ablation.get("enable_local_isolation", True))
    enable_bias = bool(ablation.get("enable_bias_gate", True))
    enable_grp = bool(ablation.get("enable_grouping", True))
    enable_der = bool(ablation.get("enable_derating", True))
    force_h1 = bool(ablation.get("force_horizon_1", False))
    kappa_ov = ablation.get("kappa_override", None)
    margin_ov = ablation.get("margin_buf_override", None)

    T = int(SYSTEM_SPEC_V4["horizon_batches"])
    dt_h = float(SYSTEM_SPEC_V4["batch_hours"])

    # Full 3D engineering counters (Check #1)
    m = {
        "econ_cost": 0.0,
        "direct_cost": 0.0,
        "downtime_cost": 0.0,
        "derate_cost": 0.0,
        "op_degrad_cost": 0.0,
        "interlock_cost": 0.0,
        "wrong_maint_cost": 0.0,
        "wrong_maint_count": 0,
        "in_service_steps": 0,
        "phys_viol_steps": 0,
        "proactive_shutdowns": 0,
        "hardware_interlock_trips": 0,
        "forced_standby_batches": 0,
        "planned_outage_batches": 0,
        "planned_outage_starts": 0,
        "grouped_outage_starts": 0,
        "derate_batches": 0,
        "actual_derate_pct_sum": 0.0,
        "max_consec_derate": 0,
        "scheduled_load_h": 0.0,
        "delivered_load_h": 0.0,
        "budget_overrun_attempts": 0,
        "min_g_in_service": 10.0,
        "rh_l1": 0, "rh_l2": 0, "rh_l3": 0, "lp_l2": 0, "lp_l3": 0, "sen_cal": 0,
    }
    solve_ms = []
    cur_consec = 0
    action_records = []
    last_c4 = {"allow_rh_offline": False, "allow_lp_offline": False, "sensor_bias_detected": False, "unknown_flagged": False}
    done = False

    while not done and obs is not None:
        s = int(obs["step"])
        rem_steps = T - s
        env_state = {
            "outage_rem": int(obs["outage_rem"]),
            "consec_derate": int(obs["consec_derate"]),
            "total_derate": int(obs["total_derate"]),
            "max_consec_derate": int(obs["max_consec_derate"]),
            "max_cycle_derate": int(obs["max_cycle_derate"]),
            "remaining_steps": rem_steps,
        }

        if obs["window"] is not None:
            c4_info = tracer.analyze_window(
                obs["window"],
                recon_mode=recon_mode,
                enable_local_isolation=enable_loc,
                enable_bias_gate=enable_bias,
                d_prior=(flt.level if flt.initialized else None),
            )
            d_est, var_est = flt.update_with_observation(c4_info["d_obs"], c4_info["cov_obs"], obs.get("obs_load",obs["u_now_mw"]))
            last_c4 = c4_info
        else:
            # No new observation, no repeat calibration based on an old flag.
            c4_info = dict(last_c4, sensor_bias_detected=False)
            d_est = flt.level.copy()
            var_est = np.array([flt.P[p, 0, 0] for p in range(4)], dtype=np.float64)

        d_f, var_f = flt.predict_multi_step(obs["u_plan_mw"], horizon_H=int(SYSTEM_SPEC_V4["planning_window_H"]))
        st_vec = build_rl_state_v4(
            d_est, var_est, obs["u_plan_mw"], obs["budget_rem"], budget_max,
            rem_steps, env_state["consec_derate"], env_state["total_derate"], c4_info,
        )

        if method == "Periodic-TBM":
            act = tbm.act(s, obs["budget_rem"], env_state)
        elif method == "Simple-Rule-CBM":
            act = rule.act(d_est, obs["u_now_mw"], obs["budget_rem"], c4_info, env_state)
        elif method == "Pure-PPO":
            act = pure_net.act_deterministic(st_vec, obs["budget_rem"], obs["u_now_mw"], c4_info, env_state)
        else:
            # MILP-family methods: Static-RH-MILP, Init-Terminal-Cost, MG-RCMD, and all ablations
            lam_b = 0.0
            w_t = None
            if method == "Init-Terminal-Cost" and init_coord is not None:
                lam_b, w_t = init_coord.compute(d_est, obs["budget_rem"], rem_steps)
            elif rl_net is not None:
                lam_b, w_t = rl_net.predict_params(st_vec)
            act = milp_p.solve(
                d_now=d_est,
                var_now=var_est,
                d_f=d_f,
                var_f=var_f,
                u_plan_mw=obs["u_plan_mw"],
                budget_rem=obs["budget_rem"],
                c4_info=c4_info,
                env_state=env_state,
                lambda_B=lam_b,
                w_term=w_t,
                enable_grouping=enable_grp,
                enable_derating=enable_der,
                kappa_override=kappa_ov,
                margin_buf_override=margin_ov,
                force_horizon_1=force_h1,
            )
            if act.get("solver_status") != "outage_continuation":
                solve_ms.append(float(act.get("solve_ms", 0.0)))

        obs_next, info, done = env.step(act)
        flt.propagate_after_step(
            int(info["completed_rh_level"]), int(info["completed_lp_level"]),
            float(info["active_hours"]), float(info["u_eff_mw"]),
        )

        if record_actions and env_state["outage_rem"] == 0:
            # 4-class high-level action label for out-of-sample decision-tree honesty check:
            # 0=Hold/Online-Derate, 1=Online-Sootblow/Cal, 2=Planned-Offline-Maint, 3=Proactive-Standby
            if info["mode"] in ("protection_interlock_trip", "forced_standby_continue"):
                a_cls = 3
            elif info["mode"] == "planned_outage_start":
                a_cls = 2
            elif info["exec_rh_level"] == 1 or info["exec_sen"] == 1:
                a_cls = 1
            else:
                a_cls = 0
            action_records.append((st_vec.tolist(), a_cls))

        m["econ_cost"] += float(info["econ_step_cost"])
        m["direct_cost"] += float(info["direct_cost"])
        m["downtime_cost"] += float(info["downtime_cost"])
        m["derate_cost"] += float(info["derate_cost"])
        m["op_degrad_cost"] += float(info["op_degrad_cost"])
        m["interlock_cost"] += float(info["interlock_cost"])
        m["wrong_maint_cost"] += float(info["wrong_maint_cost"])
        m["wrong_maint_count"] += int(info["wrong_maint_count"])
        m["scheduled_load_h"] += float(info["scheduled_load_h"])
        m["delivered_load_h"] += float(info["delivered_load_h"])
        m["budget_overrun_attempts"] += int(bool(info["budget_overrun_attempted"]))

        mode = str(info["mode"])
        if mode in ("in_service", "in_service_end_interlock"):
            m["in_service_steps"] += 1
            m["min_g_in_service"] = min(m["min_g_in_service"], float(info["g_min"]))
            actual_curt_pct = 100.0 * max(0.0, float(info["u_cmd_mw"]) - float(info["u_eff_mw"])) / max(float(info["u_cmd_mw"]), 1e-6)
            if actual_curt_pct > 1e-3:
                m["derate_batches"] += 1
                m["actual_derate_pct_sum"] += actual_curt_pct
                cur_consec += 1
                m["max_consec_derate"] = max(m["max_consec_derate"], cur_consec)
            else:
                cur_consec = 0
        else:
            cur_consec = 0

        if mode in ("planned_outage_start", "planned_outage_continue"):
            m["planned_outage_batches"] += 1
        if mode == "planned_outage_start":
            m["planned_outage_starts"] += 1
            if info["is_grouped_outage"]:
                m["grouped_outage_starts"] += 1

        if info["physical_violated"]:
            m["phys_viol_steps"] += 1
        if info.get("forced_standby", False) or mode in ("protection_interlock_trip", "forced_standby_continue", "hardware_interlock_trip", "hardware_standby_continue"):
            m["forced_standby_batches"] += 1
        if info["interlock_trip"]:
            if mode == "protection_interlock_trip":
                m["proactive_shutdowns"] += 1
            else:
                m["hardware_interlock_trips"] += 1

        if info["exec_sen"] == 1:
            m["sen_cal"] += 1
        if info["exec_rh_level"] == 1:
            m["rh_l1"] += 1
        elif info["exec_rh_level"] == 2:
            m["rh_l2"] += 1
        elif info["exec_rh_level"] == 3:
            m["rh_l3"] += 1
        if info["exec_lp_level"] == 2:
            m["lp_l2"] += 1
        elif info["exec_lp_level"] == 3:
            m["lp_l3"] += 1

        obs = obs_next

    ledger_err = abs((budget_max - env.budget_rem) - m["direct_cost"])
    m["budget_max"] = float(budget_max)
    m["budget_rem_end"] = float(env.budget_rem)
    m["budget_used_pct"] = 100.0 * (budget_max - env.budget_rem) / max(budget_max, 1e-6)
    m["budget_ledger_abs_err"] = float(ledger_err)
    # Strictly separate IN-SERVICE violation rate vs FULL-CYCLE violation rate (Check #1!)
    m["in_service_viol_rate_pct"] = 100.0 * m["phys_viol_steps"] / max(1, m["in_service_steps"])
    m["full_cycle_viol_rate_pct"] = 100.0 * m["phys_viol_steps"] / T
    m["forced_standby_hours"] = float(m["forced_standby_batches"] * dt_h)
    m["planned_outage_hours"] = float(m["planned_outage_batches"] * dt_h)
    m["outage_share_pct"] = 100.0 * m["planned_outage_batches"] / T
    m["forced_standby_share_pct"] = 100.0 * m["forced_standby_batches"] / T
    m["derate_share_pct"] = 100.0 * m["derate_batches"] / T
    m["mean_actual_derate_pct"] = m["actual_derate_pct_sum"] / max(1, m["derate_batches"])
    m["load_delivery_pct"] = 100.0 * m["delivered_load_h"] / max(m["scheduled_load_h"], 1e-6)
    m["mean_solve_ms"] = float(np.mean(solve_ms)) if solve_ms else 0.0
    if m["min_g_in_service"] > 9.0:
        m["min_g_in_service"] = 1.0

    return {
        "episode_id": ep.episode_id,
        "scenario_type": ep.scenario_type,
        "metrics": m,
        "action_records": action_records,
    }


def aggregate_episode_metrics(ep_results: list[dict[str, Any]]) -> dict[str, Any]:
    ms = [r["metrics"] for r in ep_results]
    n = len(ms)
    tot_in_svc = sum(x["in_service_steps"] for x in ms)
    tot_viol = sum(x["phys_viol_steps"] for x in ms)
    tot_out_starts = sum(x["planned_outage_starts"] for x in ms)
    tot_grp_starts = sum(x["grouped_outage_starts"] for x in ms)
    tot_der_batches = sum(x["derate_batches"] for x in ms)
    tot_der_pct_sum = sum(x["actual_derate_pct_sum"] for x in ms)

    return {
        "n_episodes": n,
        # Dimension 1: Operational Safety (strictly separated!)
        "in_service_viol_rate_pct": round(100.0 * tot_viol / max(1, tot_in_svc), 3),
        "full_cycle_viol_rate_pct": round(float(np.mean([x["full_cycle_viol_rate_pct"] for x in ms])), 3),
        "hardware_interlock_trips_mean": round(float(np.mean([x["hardware_interlock_trips"] for x in ms])), 3),
        "hardware_interlock_trips_total": int(sum(x["hardware_interlock_trips"] for x in ms)),
        "proactive_shutdowns_mean": round(float(np.mean([x["proactive_shutdowns"] for x in ms])), 3),
        "proactive_shutdowns_total": int(sum(x["proactive_shutdowns"] for x in ms)),
        # Dimension 2: Availability & Task Completion
        "load_delivery_pct": round(float(np.mean([x["load_delivery_pct"] for x in ms])), 2),
        "forced_standby_batches_mean": round(float(np.mean([x["forced_standby_batches"] for x in ms])), 2),
        "forced_standby_hours_mean": round(float(np.mean([x["forced_standby_hours"] for x in ms])), 1),
        "planned_outage_batches_mean": round(float(np.mean([x["planned_outage_batches"] for x in ms])), 2),
        "planned_outage_hours_mean": round(float(np.mean([x["planned_outage_hours"] for x in ms])), 1),
        "grouping_share_pct": round(100.0 * tot_grp_starts / max(1, tot_out_starts), 2),
        "derate_share_pct": round(float(np.mean([x["derate_share_pct"] for x in ms])), 2),
        "mean_actual_derate_when_active_pct": round(tot_der_pct_sum / max(1, tot_der_batches), 2),
        "max_consec_derate_max": int(max(x["max_consec_derate"] for x in ms)),
        # Dimension 3: Economic Cost & Budget Execution
        "econ_cost_mean": round(float(np.mean([x["econ_cost"] for x in ms])), 2),
        "econ_cost_std": round(float(np.std([x["econ_cost"] for x in ms])), 2),
        "direct_cost_mean": round(float(np.mean([x["direct_cost"] for x in ms])), 2),
        "downtime_cost_mean": round(float(np.mean([x["downtime_cost"] for x in ms])), 2),
        "derate_cost_mean": round(float(np.mean([x["derate_cost"] for x in ms])), 2),
        "op_degrad_cost_mean": round(float(np.mean([x["op_degrad_cost"] for x in ms])), 2),
        "interlock_cost_mean": round(float(np.mean([x["interlock_cost"] for x in ms])), 2),
        "wrong_maint_cost_mean": round(float(np.mean([x["wrong_maint_cost"] for x in ms])), 3),
        "wrong_maint_count_mean": round(float(np.mean([x["wrong_maint_count"] for x in ms])), 3),
        "budget_rem_end_mean": round(float(np.mean([x["budget_rem_end"] for x in ms])), 2),
        "budget_used_pct_mean": round(float(np.mean([x["budget_used_pct"] for x in ms])), 2),
        "budget_overrun_attempts_total": int(sum(x["budget_overrun_attempts"] for x in ms)),
        "max_budget_ledger_abs_err": float(max(x["budget_ledger_abs_err"] for x in ms)),
        "mean_solve_ms": round(float(np.mean([x["mean_solve_ms"] for x in ms])), 2),
    }


def evaluate_policy_parallel(
    episodes: list[EpisodeSpecV4],
    budget_max: float,
    method: str,
    pred_cfg: dict[str, Any],
    n_workers: int = 6,
    env_kwargs: dict[str, Any] | None = None,
    ablation: dict[str, Any] | None = None,
    coord_spec: dict[str, Any] | None = None,
    pure_ppo_state_dict: dict[str, Any] | None = None,
    record_actions: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    tasks = [
        {
            "ep": ep,
            "budget_max": budget_max,
            "method": method,
            "pred_cfg": pred_cfg,
            "env_kwargs": env_kwargs or {},
            "ablation": ablation or {},
            "coord_spec": coord_spec,
            "pure_ppo_state_dict": pure_ppo_state_dict,
            "record_actions": record_actions,
        }
        for ep in episodes
    ]
    if n_workers <= 1:
        ep_res = [_rollout_worker(t) for t in tasks]
    else:
        with cf.ProcessPoolExecutor(max_workers=n_workers) as ex:
            ep_res = list(ex.map(_rollout_worker, tasks))
    return aggregate_episode_metrics(ep_res), ep_res
