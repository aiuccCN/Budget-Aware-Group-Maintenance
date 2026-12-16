"""Stage 1B (v004): Equipment-Centric Multi-Batch Maintenance Model, Operating Task Constraints & Interlock Separation.

Addresses all 6 engineering-model requirements:
  1. Equipment-centric organization (Reheater, LP Turbine, TR Sensor, Unit Operating Adjustment),
     keeping 4D physical degradation state [d_RH_heat, d_RH_res, d_LP_flow, d_LP_eta] in [0, 1]^4
     while mapping each equipment action to its physically affected subset of degradation states.
  2. LP online wet-steam washing is REMOVED completely.
  3. Multi-batch planned outage durations:
       - Reheater online sootblowing (RH-L1): 0 outage batch (online, affects d_RH_heat only)
       - Reheater planned shutdown inspection & cleaning (RH-L2): 1 outage batch (72 h, affects d_RH_heat & d_RH_res)
       - Reheater deep shutdown repair (RH-L3): 2 outage batches (144 h, affects d_RH_heat & d_RH_res)
       - LP Turbine planned shutdown flow-path maintenance (LP-L2): 2 outage batches (144 h, affects d_LP_flow & d_LP_eta)
       - LP Turbine deep shutdown repair (LP-L3): 3 outage batches (216 h, affects d_LP_flow & d_LP_eta)
     Explicitly scoped to the 1.12 MW closed-loop Rankine simulation model (Class A utility overhauls
     of 70-80 d per DL/T 838-2024 are outside a 144-day short/medium operational planning horizon).
  4. Transparent uniform-tier multi-parameter restoration assumption (zero fabricated asymmetric
     cross-restoration coefficients; restoration mismatch tested explicitly via sensitivity analysis).
  5. Bounded operating load adjustment strictly inside Ch.4 validated domain [1.080, 1.210] MW,
     governed by explicit dispatch task constraints (consecutive derating cap & cycle derating cap),
     NOT artificial cost hacking.
  6. Strict architectural separation between Economic O&M Decision Layer and Independent Hard
     Protection Interlock Layer (ETS-equivalent forced protective shutdown, outside economic budget
     or cost trade-off).
"""
from __future__ import annotations

import math
from typing import Any
import numpy as np

from c5_v004_domain_and_physics import (
    D_MAX_VALID,
    ECON_PHYS_SPEC,
    PHYS_DIRS,
    U_MIN_VALID,
    U_MAX_VALID,
    dispatch_price_mult,
)

# Equipment identifiers (physical equipment, NOT 4 decoupled parameters)
EQUIPMENT_IDS: tuple[str, ...] = ("RH", "LP")

# Mapping from equipment maintenance action to affected degradation dimensions (indices in PHYS_DIRS)
# PHYS_DIRS = (0: RH_heat, 1: RH_resistance, 2: LP_flow, 3: LP_eta)
EQUIPMENT_ACTIONS: dict[str, list[dict[str, Any]]] = {
    "RH": [
        {
            "level": 0,
            "code": "RH_hold",
            "name_cn": "再热器保持正常服役",
            "affected_dims": (),
            "direct_cost": 0.0,
            "outage_batches": 0,
            "duration_h": 0.0,
            "requires_shutdown": False,
            "eta_mean": 0.00,
            "eta_std": 0.00,
            "age_reset_theta": 0.00,
            "basis_note": "无维护干预；换热与流阻按运行应力自然演化",
        },
        {
            "level": 1,
            "code": "RH_sootblow_online",
            "name_cn": "再热器受热面在线吹灰清灰",
            "affected_dims": (0,),  # External fly-ash cleaning affects RH_heat only, NOT internal oxide flow resistance
            "direct_cost": 0.85,
            "outage_batches": 0,
            "duration_h": 2.0,
            "requires_shutdown": False,
            "eta_mean": 0.35,
            "eta_std": 0.06,
            "age_reset_theta": 0.15,
            "basis_note": "工程机理：在线清除管外松散积灰，仅改善换热能力（不改变管内流阻）；费用与恢复分布为受控仿真假设",
        },
        {
            "level": 2,
            "code": "RH_shutdown_clean",
            "name_cn": "再热器停机检查与综合清理",
            "affected_dims": (0, 1),  # Cooled reheater allows unified external/internal inspection & cleaning
            "direct_cost": 4.20,
            "outage_batches": 1,
            "duration_h": 72.0,
            "requires_shutdown": True,
            "eta_mean": 0.75,
            "eta_std": 0.05,
            "age_reset_theta": 0.60,
            "basis_note": "面向1.12 MW闭环仿真模型的1批次（72 h）停机检修；简化假设同时按同档分布恢复换热与流阻，未编造非对称交叉系数",
        },
        {
            "level": 3,
            "code": "RH_deep_repair",
            "name_cn": "再热器停机受热面及流道深度修复",
            "affected_dims": (0, 1),
            "direct_cost": 8.80,
            "outage_batches": 2,
            "duration_h": 144.0,
            "requires_shutdown": True,
            "eta_mean": 0.95,
            "eta_std": 0.02,
            "age_reset_theta": 0.92,
            "basis_note": "面向1.12 MW闭环仿真模型的跨2批次（144 h）深度修复；不对应大型机组A/B级大修工期",
        },
    ],
    "LP": [
        {
            "level": 0,
            "code": "LP_hold",
            "name_cn": "低压缸保持正常服役",
            "affected_dims": (),
            "direct_cost": 0.0,
            "outage_batches": 0,
            "duration_h": 0.0,
            "requires_shutdown": False,
            "eta_mean": 0.00,
            "eta_std": 0.00,
            "age_reset_theta": 0.00,
            "basis_note": "无维护干预（已删除缺乏工程安全依据的低压缸湿蒸汽在线洗盐措施）",
        },
        {
            "level": 2,
            "code": "LP_flowpath_maint",
            "name_cn": "低压缸停机通流检查与清理调整",
            "affected_dims": (2, 3),  # Opening LP section services both flow path & seal/efficiency
            "direct_cost": 5.60,
            "outage_batches": 2,
            "duration_h": 144.0,
            "requires_shutdown": True,
            "eta_mean": 0.75,
            "eta_std": 0.05,
            "age_reset_theta": 0.60,
            "basis_note": "面向1.12 MW闭环仿真模型的跨2批次（144 h）停机检修；简化假设同档恢复通流面积与等熵效率，未编造交叉系数",
        },
        {
            "level": 3,
            "code": "LP_deep_repair",
            "name_cn": "低压缸停机通流部件深度修复",
            "affected_dims": (2, 3),
            "direct_cost": 11.20,
            "outage_batches": 3,
            "duration_h": 216.0,
            "requires_shutdown": True,
            "eta_mean": 0.95,
            "eta_std": 0.02,
            "age_reset_theta": 0.92,
            "basis_note": "面向1.12 MW闭环仿真模型的跨3批次（216 h）深度修复；大型机组全解体A/B级大修（35~80 d）不在144 d运维窗范围内",
        },
    ],
}

SENSOR_ACTIONS: dict[int, dict[str, Any]] = {
    0: {
        "code": "SEN_hold",
        "name_cn": "维持现有温度测点通道",
        "direct_cost": 0.0,
        "duration_h": 0.0,
        "requires_shutdown": False,
        "eta_mean": 0.0,
        "eta_std": 0.0,
    },
    1: {
        "code": "SEN_calibrate_online",
        "name_cn": "再热出口温度测点在线比对校验",
        "direct_cost": 0.35,
        "duration_h": 1.0,
        "requires_shutdown": False,
        "eta_mean": 0.98,
        "eta_std": 0.01,
    },
}

# Operating load adjustment strictly within Ch.4 validated domain [1.080, 1.210] MW
LOAD_ADJUST_LEVELS: tuple[dict[str, Any], ...] = (
    {"idx": 0, "delta": 0.00, "name_cn": "满额跟踪计划调度负荷"},
    {"idx": 1, "delta": 0.05, "name_cn": "受限轻度降负荷（5%，下限1.08 MW）"},
    {"idx": 2, "delta": 0.10, "name_cn": "受限降负荷保裕度（10%，下限1.08 MW）"},
)

# System operational, task-constraint, and independent protection interlock parameters
SYSTEM_SPEC_V4: dict[str, Any] = {
    "horizon_batches": 48,            # 144 days
    "planning_window_H": 5,           # Covers max 3-batch outage + 2 post-repair batches
    "batch_hours": 72.0,
    "shutdown_fixed_direct_cost": 1.45,  # Shared isolation/cooldown prep charged to maintenance budget once per outage
    "startup_thermal_econ_cost": 1.65,   # Warm restart & synchronization thermal loss once per outage
    "process_noise_std": 0.0038,
    "eta_clip_lo": 0.05,
    "eta_clip_hi": 0.995,
    "cvar_confidence_1_minus_beta": 0.95,
    "cvar_normal_multiplier": 2.062712807,
    "safety_margin_buffer": 0.03,
    # Explicit operating dispatch task constraints (transparent & sensitivity-tested, NOT cost hacking)
    "max_consecutive_derate_batches": 2,
    "max_cycle_derate_batches": 10,
    # Independent Hard Protection Interlock (strictly outside economic optimization!)
    "interlock_unplanned_outage_cost": 16.0,  # Initial unplanned trip / grid-reserve assessment on transition into trip
    "standby_continuation_cost": 3.5,         # Continuing forced-standby unavailability penalty on subsequent offline batches
    "interlock_severe_margin_trip": -0.12,    # Hard physical protection trip if g_min falls below -0.12
    # Budget tiers for the 144-day cycle (dimensionless cost units)
    "budget_tiers": {
        "generous": 26.0,
        "moderate": 16.0,
        "tight": 9.5,
    },
}

ACTION_LOOKUP: dict[str, dict[int, dict[str, Any]]] = {
    eq: {int(a["level"]): a for a in acts} for eq, acts in EQUIPMENT_ACTIONS.items()
}


def effective_load_in_domain(u_cmd_mw: float, derate_idx: int) -> float:
    """Compute effective operating load strictly inside validated Ch.4 domain [1.080, 1.210] MW."""
    u_c = float(np.clip(u_cmd_mw, U_MIN_VALID, U_MAX_VALID))
    delta = float(LOAD_ADJUST_LEVELS[int(derate_idx)]["delta"])
    return float(max(U_MIN_VALID, (1.0 - delta) * u_c))


def clipped_normal_moments(mu: float, std: float, lo: float = 0.05, hi: float = 0.995) -> tuple[float, float]:
    """Exact mean and variance of X = clip(N(mu, std^2), lo, hi) with point masses at {lo, hi}."""
    if std <= 1e-12:
        val = float(np.clip(mu, lo, hi))
        return val, 0.0
    a = (lo - mu) / std
    b = (hi - mu) / std
    phi_a = math.exp(-0.5 * a * a) / math.sqrt(2.0 * math.pi)
    phi_b = math.exp(-0.5 * b * b) / math.sqrt(2.0 * math.pi)
    Phi_a = 0.5 * (1.0 + math.erf(a / math.sqrt(2.0)))
    Phi_b = 0.5 * (1.0 + math.erf(b / math.sqrt(2.0)))
    p_mid = max(0.0, Phi_b - Phi_a)

    # E[X] = lo*Phi(a) + hi*(1-Phi(b)) + mu*p_mid - std*(phi(b) - phi(a))
    ex = lo * Phi_a + hi * (1.0 - Phi_b) + mu * p_mid - std * (phi_b - phi_a)
    # E[X^2] = lo^2*Phi(a) + hi^2*(1-Phi(b)) + (mu^2+std^2)*p_mid - std*((mu+hi)*phi(b) - (mu+lo)*phi(a))
    # wait: exact integral of x^2 * f(x) over [lo, hi] = (mu^2 + std^2)*(Phi(b)-Phi(a)) - std*((mu + hi)*phi(b) - (mu + lo)*phi(a))
    # Let's verify: int_a^b (mu + std*z)^2 phi(z) dz = mu^2(Phi(b)-Phi(a)) + 2*mu*std*(phi(a)-phi(b)) + std^2*(Phi(b)-Phi(a) + a*phi(a) - b*phi(b))
    #   = (mu^2+std^2)*p_mid + std*((2*mu + std*a)*phi(a) - (2*mu + std*b)*phi(b))
    #   and 2*mu + std*a = mu + lo, 2*mu + std*b = mu + hi! Exact!
    ex2 = (
        (lo ** 2) * Phi_a
        + (hi ** 2) * (1.0 - Phi_b)
        + (mu ** 2 + std ** 2) * p_mid
        - std * ((mu + hi) * phi_b - (mu + lo) * phi_a)
    )
    var = max(0.0, ex2 - ex * ex)
    return float(ex), float(var)


def clipped_residual_moments(mu_eta: float, std_eta: float, lo: float = 0.05, hi: float = 0.995) -> tuple[float, float]:
    """Exact mean and variance of remaining fraction R = 1 - clip(N(mu_eta, std_eta^2), lo, hi)."""
    ex_eta, var_eta = clipped_normal_moments(mu_eta, std_eta, lo=lo, hi=hi)
    return float(1.0 - ex_eta), float(var_eta)


def load_stress_factor(u_eff_mw: float) -> float:
    """Monotone thermal-mechanical stress factor on validated domain [1.080, 1.210] MW (~0.88 at 1.08, 1.00 at 1.14, 1.16 at 1.20)."""
    return float(0.86 + 0.30 * ((max(0.0, u_eff_mw - 1.06) / 0.14) ** 1.25))


def virtual_age_accel_factor(v_age_h: np.ndarray) -> np.ndarray:
    """Equivalent degradation-age acceleration factor phi_age(tau_age) (NOT material fatigue life)."""
    v_norm = np.maximum(0.0, np.asarray(v_age_h, dtype=np.float64)) / 2400.0
    return 1.0 + 0.38 * (v_norm ** 1.2)


def equipment_action_accounting(
    rh_level: int,
    lp_level: int,
    a_sen: int,
    derate_idx: int,
    interlock_trip: bool = False,
) -> dict[str, Any]:
    """Compute direct maintenance budget expenditure, outage batch span, and shared-outage flags."""
    if interlock_trip:
        return {
            "direct_cost": 0.0,
            "outage_batches": 1,
            "any_planned_shutdown": False,
            "is_grouped_outage": False,
            "interlock_trip": True,
            "rh_level": 0,
            "lp_level": 0,
            "a_sen": 0,
            "derate_idx": 0,
        }
    a_rh = ACTION_LOOKUP["RH"][int(rh_level)]
    a_lp = ACTION_LOOKUP["LP"][int(lp_level)]
    a_s = SENSOR_ACTIONS[int(a_sen)]

    rh_off = bool(a_rh["requires_shutdown"])
    lp_off = bool(a_lp["requires_shutdown"])
    any_off = rh_off or lp_off
    grouped = rh_off and lp_off

    # Parallel equipment work during a shared unit outage shares one fixed prep fee & takes max(outage_batches)
    outage_batches = max(int(a_rh["outage_batches"]), int(a_lp["outage_batches"])) if any_off else 0
    direct_cost = (
        float(a_rh["direct_cost"])
        + float(a_lp["direct_cost"])
        + float(a_s["direct_cost"])
        + (float(SYSTEM_SPEC_V4["shutdown_fixed_direct_cost"]) if any_off else 0.0)
    )
    return {
        "direct_cost": float(direct_cost),
        "outage_batches": int(outage_batches),
        "any_planned_shutdown": bool(any_off),
        "is_grouped_outage": bool(grouped),
        "interlock_trip": False,
        "rh_level": int(rh_level),
        "lp_level": int(lp_level),
        "a_sen": int(a_sen),
        "derate_idx": 0 if any_off else int(derate_idx),
    }


def apply_equipment_restoration(
    d_state: np.ndarray,
    v_age: np.ndarray,
    rh_level: int,
    lp_level: int,
    z_shocks: np.ndarray,
    eta_shift: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply independent per-parameter clipped-normal restoration & equivalent degradation-age reset at completion.

    Explicit stochastic assumptions (Check #3):
      1) When an equipment action affects two parameters (e.g., RH-L2/L3 -> d_1, d_2; LP-L2/L3 -> d_3, d_4),
         each affected parameter draws an independent clipped-normal restoration factor
         eta_p = clip(N(mu_eta + eta_shift, sigma_eta^2), 0.05, 0.995) using z_shocks[dim_p].
      2) Equivalent degradation age tau_age models fouling/clearance wear accumulation (NOT material fatigue life).
    """
    d_post = np.asarray(d_state, dtype=np.float64).copy()
    age_post = np.asarray(v_age, dtype=np.float64).copy()
    eta_realized = np.zeros(4, dtype=np.float64)
    lo = float(SYSTEM_SPEC_V4["eta_clip_lo"])
    hi = float(SYSTEM_SPEC_V4["eta_clip_hi"])

    for eq_id, lv in (("RH", int(rh_level)), ("LP", int(lp_level))):
        if lv <= 0:
            continue
        spec = ACTION_LOOKUP[eq_id][lv]
        mu_e = float(spec["eta_mean"]) + float(eta_shift)
        sd_e = float(spec["eta_std"])
        theta_age = float(spec["age_reset_theta"])
        for dim_p in spec["affected_dims"]:
            eta_p = float(np.clip(mu_e + sd_e * float(z_shocks[dim_p]), lo, hi))
            eta_realized[dim_p] = eta_p
            d_post[dim_p] = (1.0 - eta_p) * d_post[dim_p]
            age_post[dim_p] = (1.0 - theta_age) * age_post[dim_p]

    return np.clip(d_post, 0.0, D_MAX_VALID), np.maximum(0.0, age_post), eta_realized


def verify_clipped_normal_and_covariance_formulas() -> dict[str, Any]:
    """Monte Carlo verification of exact clipped-normal moments & full 2x2 post-repair covariance update."""
    rng = np.random.default_rng(12345)
    n_mc = 250000
    checks = []
    for eq_id, lv in (("RH", 1), ("RH", 2), ("RH", 3), ("LP", 2), ("LP", 3)):
        spec = ACTION_LOOKUP[eq_id][lv]
        mu_e, sd_e = float(spec["eta_mean"]), float(spec["eta_std"])
        lo, hi = float(SYSTEM_SPEC_V4["eta_clip_lo"]), float(SYSTEM_SPEC_V4["eta_clip_hi"])
        r_mean, r_var = clipped_residual_moments(mu_e, sd_e, lo, hi)
        eta_mc = np.clip(rng.normal(mu_e, sd_e, size=n_mc), lo, hi)
        r_mc = 1.0 - eta_mc
        checks.append({
            "action": spec["code"],
            "r_mean_exact": round(r_mean, 6),
            "r_mean_mc": round(float(np.mean(r_mc)), 6),
            "r_mean_abs_err": round(abs(r_mean - float(np.mean(r_mc))), 6),
            "r_var_exact": round(r_var, 6),
            "r_var_mc": round(float(np.var(r_mc)), 6),
            "r_var_abs_err": round(abs(r_var - float(np.var(r_mc))), 6),
        })

    # Verify full 2x2 post-repair covariance update against Monte Carlo draws of (D, V) -> (R*D, gamma_age*V)
    d_mu, v_mu = 0.65, 0.025
    P0 = np.array([[0.0036, 0.00018], [0.00018, 0.000025]], dtype=np.float64)
    gamma_age = 0.78
    r_mean, r_var = clipped_residual_moments(0.75, 0.05)
    J = np.diag([r_mean, gamma_age])
    P_exact = J @ P0 @ J.T
    P_exact[0, 0] += r_var * (d_mu ** 2 + P0[0, 0])

    dv_mc = rng.multivariate_normal([d_mu, v_mu], P0, size=n_mc)
    r_mc = 1.0 - np.clip(rng.normal(0.75, 0.05, size=n_mc), 0.05, 0.995)
    post_mc = np.column_stack([r_mc * dv_mc[:, 0], gamma_age * dv_mc[:, 1]])
    P_mc = np.cov(post_mc, rowvar=False)
    return {
        "clipped_moment_checks": checks,
        "cov_2x2_exact": np.round(P_exact, 8).tolist(),
        "cov_2x2_mc": np.round(P_mc, 8).tolist(),
        "cov_2x2_max_abs_err": float(np.max(np.abs(P_exact - P_mc))),
    }
