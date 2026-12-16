"""Decision equations used in the synthetic paired replay.

This compact module includes the equipment catalogue, cost accounting, the
synthetic episode generator, filtering, rolling planning and the coordinator.
The physical and diagnostic response adapter is supplied by the runner.
"""

from __future__ import annotations
import math, time
from typing import Any
from dataclasses import dataclass
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

# Domain and physics

PHYS_DIRS: tuple[str, ...] = ("RH_heat", "RH_resistance", "LP_flow", "LP_eta")
CRIT_DELTA_ALPHA: float = 0.36
D_MAX_VALID: float = 1.0
U_MIN_VALID: float = 1.08
U_MAX_VALID: float = 1.21
PHYSICAL_LIMIT_SPEC: tuple[dict[str, Any], ...] = (
    {
        "id": "TR_lo",
        "name_cn": "再热出口蒸汽温度下限",
        "channel_idx": 1,
        "unit": "K",
        "direction": "ge",
        "limit": 652.0,
        "scale": 26.5,
        "engineering_note": "名义678.6 K下容许最大降温约26.6 K，防止再热不足引发末级排汽湿度过高",
    },
    {
        "id": "TR_hi",
        "name_cn": "再热出口蒸汽温度上限",
        "channel_idx": 1,
        "unit": "K",
        "direction": "le",
        "limit": 702.0,
        "scale": 23.5,
        "engineering_note": "名义678.6 K下容许最大超温约23.4 K，防止低压通流受阻导致再热段超温",
    },
    {
        "id": "dpRH_hi",
        "name_cn": "再热器总压降上限",
        "channel_idx": None,
        "unit": "Pa",
        "direction": "le",
        "limit": 2400.0,
        "scale": 625.0,
        "engineering_note": "1.12 MW名义压降约1775 Pa的1.35倍，约束再热流阻上升与高负荷流量叠加压损",
    },
    {
        "id": "pLPin_hi",
        "name_cn": "低压缸进汽压力上限",
        "channel_idx": 2,
        "unit": "Pa",
        "direction": "le",
        "limit": 1280000.0,
        "scale": 322000.0,
        "engineering_note": "1.12 MW名义进汽压力9.58 bar的1.34倍，约束低压通流面积缩减引起的压力壅塞",
    },
    {
        "id": "ZP_def",
        "name_cn": "低压缸相对出力缺口限值",
        "channel_idx": 8,
        "unit": "W",
        "direction": "ge_rel",
        "limit": -175000.0,
        "scale": 175000.0,
        "engineering_note": "相对健康同负荷名义出力的最大允许缺口175 kW（约额定低压出力的23.7%），反映效率衰减与调门饱和",
    },
    {
        "id": "pC_hi",
        "name_cn": "凝汽器背压上限",
        "channel_idx": 5,
        "unit": "Pa",
        "direction": "le",
        "limit": 65000.0,
        "scale": 19000.0,
        "engineering_note": "1.12 MW名义背压46.1 kPa，约束低压效率下降伴随的排汽背压抬升",
    },
)
N_PHYS_CONSTRAINTS: int = len(PHYSICAL_LIMIT_SPEC)
ECON_PHYS_SPEC: dict[str, float] = {
    "batch_hours": 72.0,
    "elec_price_per_mwh": 0.08,
    "fuel_to_elec_ratio": 0.45,
    "dispatch_curtail_mult": 1.2,
    "peak_load_mw": 1.175,
    "valley_load_mw": 1.115,
    "peak_price_mult": 1.35,
    "valley_price_mult": 0.7,
}


def dispatch_price_mult(u_mw: float) -> float:
    if u_mw >= ECON_PHYS_SPEC["peak_load_mw"]:
        return ECON_PHYS_SPEC["peak_price_mult"]
    if u_mw <= ECON_PHYS_SPEC["valley_load_mw"]:
        return ECON_PHYS_SPEC["valley_price_mult"]
    return 1.0


# Equipment actions

EQUIPMENT_IDS: tuple[str, ...] = ("RH", "LP")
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
            "eta_mean": 0.0,
            "eta_std": 0.0,
            "age_reset_theta": 0.0,
            "basis_note": "无维护干预；换热与流阻按运行应力自然演化",
        },
        {
            "level": 1,
            "code": "RH_sootblow_online",
            "name_cn": "再热器受热面在线吹灰清灰",
            "affected_dims": (0,),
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
            "affected_dims": (0, 1),
            "direct_cost": 4.2,
            "outage_batches": 1,
            "duration_h": 72.0,
            "requires_shutdown": True,
            "eta_mean": 0.75,
            "eta_std": 0.05,
            "age_reset_theta": 0.6,
            "basis_note": "面向1.12 MW闭环仿真模型的1批次（72 h）停机检修；简化假设同时按同档分布恢复换热与流阻，未编造非对称交叉系数",
        },
        {
            "level": 3,
            "code": "RH_deep_repair",
            "name_cn": "再热器停机受热面及流道深度修复",
            "affected_dims": (0, 1),
            "direct_cost": 8.8,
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
            "eta_mean": 0.0,
            "eta_std": 0.0,
            "age_reset_theta": 0.0,
            "basis_note": "无维护干预（已删除缺乏工程安全依据的低压缸湿蒸汽在线洗盐措施）",
        },
        {
            "level": 2,
            "code": "LP_flowpath_maint",
            "name_cn": "低压缸停机通流检查与清理调整",
            "affected_dims": (2, 3),
            "direct_cost": 5.6,
            "outage_batches": 2,
            "duration_h": 144.0,
            "requires_shutdown": True,
            "eta_mean": 0.75,
            "eta_std": 0.05,
            "age_reset_theta": 0.6,
            "basis_note": "面向1.12 MW闭环仿真模型的跨2批次（144 h）停机检修；简化假设同档恢复通流面积与等熵效率，未编造交叉系数",
        },
        {
            "level": 3,
            "code": "LP_deep_repair",
            "name_cn": "低压缸停机通流部件深度修复",
            "affected_dims": (2, 3),
            "direct_cost": 11.2,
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
LOAD_ADJUST_LEVELS: tuple[dict[str, Any], ...] = (
    {"idx": 0, "delta": 0.0, "name_cn": "满额跟踪计划调度负荷"},
    {"idx": 1, "delta": 0.05, "name_cn": "受限轻度降负荷（5%，下限1.08 MW）"},
    {"idx": 2, "delta": 0.1, "name_cn": "受限降负荷保裕度（10%，下限1.08 MW）"},
)
SYSTEM_SPEC_V4: dict[str, Any] = {
    "horizon_batches": 48,
    "planning_window_H": 5,
    "batch_hours": 72.0,
    "shutdown_fixed_direct_cost": 1.45,
    "startup_thermal_econ_cost": 1.65,
    "process_noise_std": 0.0038,
    "eta_clip_lo": 0.05,
    "eta_clip_hi": 0.995,
    "cvar_confidence_1_minus_beta": 0.95,
    "cvar_normal_multiplier": 2.062712807,
    "safety_margin_buffer": 0.03,
    "max_consecutive_derate_batches": 2,
    "max_cycle_derate_batches": 10,
    "interlock_unplanned_outage_cost": 16.0,
    "standby_continuation_cost": 3.5,
    "interlock_severe_margin_trip": -0.12,
    "budget_tiers": {"generous": 26.0, "moderate": 16.0, "tight": 9.5},
}
ACTION_LOOKUP: dict[str, dict[int, dict[str, Any]]] = {
    eq: {int(a["level"]): a for a in acts} for eq, acts in EQUIPMENT_ACTIONS.items()
}


def effective_load_in_domain(u_cmd_mw: float, derate_idx: int) -> float:
    u_c = float(np.clip(u_cmd_mw, U_MIN_VALID, U_MAX_VALID))
    delta = float(LOAD_ADJUST_LEVELS[int(derate_idx)]["delta"])
    return float(max(U_MIN_VALID, (1.0 - delta) * u_c))


def clipped_normal_moments(
    mu: float, std: float, lo: float = 0.05, hi: float = 0.995
) -> tuple[float, float]:
    """Exact mean and variance of X = clip(N(mu, std^2), lo, hi) with point masses at {lo, hi}."""
    if std <= 1e-12:
        val = float(np.clip(mu, lo, hi))
        return (val, 0.0)
    a = (lo - mu) / std
    b = (hi - mu) / std
    phi_a = math.exp(-0.5 * a * a) / math.sqrt(2.0 * math.pi)
    phi_b = math.exp(-0.5 * b * b) / math.sqrt(2.0 * math.pi)
    Phi_a = 0.5 * (1.0 + math.erf(a / math.sqrt(2.0)))
    Phi_b = 0.5 * (1.0 + math.erf(b / math.sqrt(2.0)))
    p_mid = max(0.0, Phi_b - Phi_a)
    ex = lo * Phi_a + hi * (1.0 - Phi_b) + mu * p_mid - std * (phi_b - phi_a)
    ex2 = (
        lo**2 * Phi_a
        + hi**2 * (1.0 - Phi_b)
        + (mu**2 + std**2) * p_mid
        - std * ((mu + hi) * phi_b - (mu + lo) * phi_a)
    )
    var = max(0.0, ex2 - ex * ex)
    return (float(ex), float(var))


def clipped_residual_moments(
    mu_eta: float, std_eta: float, lo: float = 0.05, hi: float = 0.995
) -> tuple[float, float]:
    """Exact mean and variance of remaining fraction R = 1 - clip(N(mu_eta, std_eta^2), lo, hi)."""
    ex_eta, var_eta = clipped_normal_moments(mu_eta, std_eta, lo=lo, hi=hi)
    return (float(1.0 - ex_eta), float(var_eta))


def load_stress_factor(u_eff_mw: float) -> float:
    """Monotone thermal-mechanical stress factor on validated domain [1.080, 1.210] MW (~0.88 at 1.08, 1.00 at 1.14, 1.16 at 1.20)."""
    return float(0.86 + 0.3 * (max(0.0, u_eff_mw - 1.06) / 0.14) ** 1.25)


def virtual_age_accel_factor(v_age_h: np.ndarray) -> np.ndarray:
    """Equivalent degradation-age acceleration factor phi_age(tau_age) (NOT material fatigue life)."""
    v_norm = np.maximum(0.0, np.asarray(v_age_h, dtype=np.float64)) / 2400.0
    return 1.0 + 0.38 * v_norm**1.2


def equipment_action_accounting(
    rh_level: int, lp_level: int, a_sen: int, derate_idx: int, interlock_trip: bool = False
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

    Stochastic assumptions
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
    return (np.clip(d_post, 0.0, D_MAX_VALID), np.maximum(0.0, age_post), eta_realized)


# Env and inheritance


class MGDIP4DFilterV4:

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
            self.var_scale_hp = np.asarray(calibrated_cfg["var_scale_hp"], dtype=np.float64)
            self.post_repair_var_mult = np.asarray(
                calibrated_cfg.get("post_repair_var_mult", [1.0, 1.0, 1.0, 1.0]), dtype=np.float64
            )
        else:
            self.phi_4d = np.full(4, float(damping_phi), dtype=np.float64)
            self.drift_prior_4d = np.full(4, 0.012, dtype=np.float64)
            base_ql = float(SYSTEM_SPEC_V4["process_noise_std"]) ** 2 + 1.5e-05
            self.q_lvl_4d = np.full(4, base_ql, dtype=np.float64)
            self.q_drf_4d = np.full(4, 3e-06, dtype=np.float64)
            vs = np.asarray(var_scale_h or [1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
            self.var_scale_hp = np.repeat(vs[:, None], 4, axis=1)
            self.post_repair_var_mult = np.ones(4, dtype=np.float64)
        self.reset()

    def reset(self) -> None:
        self.level = np.zeros(4, dtype=np.float64)
        self.drift = self.drift_prior_4d.copy()
        self.P = np.zeros((4, 2, 2), dtype=np.float64)
        for p in range(4):
            self.P[p] = np.diag([0.004, 4e-05])
        self.v_age_est = np.full(4, 600.0, dtype=np.float64)
        self.steps_since_repair = np.full(4, 99, dtype=int)
        self.initialized = False

    def update_with_observation(
        self, d_obs: np.ndarray, cov_obs: np.ndarray, u_now_mw: float
    ) -> tuple[np.ndarray, np.ndarray]:
        d_obs = np.clip(np.asarray(d_obs, dtype=np.float64), 0.0, D_MAX_VALID)
        obs_var = np.maximum(np.diag(np.asarray(cov_obs, dtype=np.float64)), 0.0004)
        if not self.initialized:
            self.level = d_obs.copy()
            for p in range(4):
                self.P[p, 0, 0] = min(0.008, float(obs_var[p]))
            self.initialized = True
            return (
                self.level.copy(),
                np.array([self.P[p, 0, 0] for p in range(4)], dtype=np.float64),
            )
        for p in range(4):
            s_innov = float(self.P[p, 0, 0] + obs_var[p])
            K0 = float(self.P[p, 0, 0] / s_innov)
            K1 = float(self.P[p, 1, 0] / s_innov)
            innov = float(d_obs[p] - self.level[p])
            self.level[p] = float(np.clip(self.level[p] + K0 * innov, 0.0, D_MAX_VALID))
            self.drift[p] = float(np.clip(self.drift[p] + K1 * innov, 0.002, 0.065))
            I_KH = np.array([[1.0 - K0, 0.0], [-K1, 1.0]], dtype=np.float64)
            K_vec = np.array([[K0], [K1]], dtype=np.float64)
            self.P[p] = I_KH @ self.P[p] @ I_KH.T + K_vec @ K_vec.T * float(obs_var[p])
        return (self.level.copy(), np.array([self.P[p, 0, 0] for p in range(4)], dtype=np.float64))

    def propagate_after_step(
        self, completed_rh_level: int, completed_lp_level: int, active_hours: float, u_eff_mw: float
    ) -> None:
        """Apply exact clipped-normal post-repair moment & 2x2 covariance reset on completion, then propagate wear."""
        lo = float(SYSTEM_SPEC_V4["eta_clip_lo"])
        hi = float(SYSTEM_SPEC_V4["eta_clip_hi"])

        def _apply_reset(eq_id: str, lv: int) -> None:
            if lv <= 0 or not self.enable_post_repair_reset:
                return
            spec = ACTION_LOOKUP[eq_id][int(lv)]
            r_mean, r_var = clipped_residual_moments(
                float(spec["eta_mean"]), float(spec["eta_std"]), lo, hi
            )
            theta_age = float(spec["age_reset_theta"])
            for p in spec["affected_dims"]:
                old_d = float(self.level[p])
                old_pdd = float(self.P[p, 0, 0])
                old_age_fac = float(virtual_age_accel_factor(np.array([self.v_age_est[p]]))[0])
                self.v_age_est[p] *= 1.0 - theta_age
                new_age_fac = float(virtual_age_accel_factor(np.array([self.v_age_est[p]]))[0])
                age_ratio = new_age_fac / max(old_age_fac, 1e-06)
                J = np.diag([r_mean, age_ratio])
                self.P[p] = J @ self.P[p] @ J.T
                if self.enable_cov_jump:
                    self.P[p, 0, 0] += r_var * (old_d * old_d + old_pdd)
                self.level[p] = float(np.clip(r_mean * old_d, 0.0, D_MAX_VALID))
                self.drift[p] = float(np.clip(age_ratio * self.drift[p], 0.002, 0.065))
                self.steps_since_repair[p] = 0

        if active_hours > 1e-06:
            _apply_reset("RH", completed_rh_level)
            _apply_reset("LP", completed_lp_level)
            rho_act = float(active_hours / SYSTEM_SPEC_V4["batch_hours"])
            sf = load_stress_factor(u_eff_mw)
            dt_step = rho_act * sf
            for p in range(4):
                phi_p = float(self.phi_4d[p])
                F = np.array([[1.0, dt_step], [0.0, phi_p]], dtype=np.float64)
                Q = np.diag([float(self.q_lvl_4d[p]) * rho_act, float(self.q_drf_4d[p]) * rho_act])
                self.level[p] = float(
                    np.clip(self.level[p] + dt_step * self.drift[p], 0.0, D_MAX_VALID)
                )
                self.drift[p] = float(
                    np.clip(
                        phi_p * self.drift[p] + (1.0 - phi_p) * float(self.drift_prior_4d[p]),
                        0.002,
                        0.065,
                    )
                )
                self.P[p] = F @ self.P[p] @ F.T + Q
            self.v_age_est += float(active_hours) * sf
            self.steps_since_repair = np.minimum(self.steps_since_repair + 1, 99)
        else:
            _apply_reset("RH", completed_rh_level)
            _apply_reset("LP", completed_lp_level)

    def predict_multi_step(
        self, u_plan_mw: np.ndarray, horizon_H: int = 5
    ) -> tuple[np.ndarray, np.ndarray]:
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
                dr[p] = float(
                    np.clip(
                        phi_p * dr[p] + (1.0 - phi_p) * float(self.drift_prior_4d[p]), 0.002, 0.065
                    )
                )
                P_cur[p] = F @ P_cur[p] @ F.T + Q
                means[h, p] = lvl[p]
                pr_mult = (
                    float(self.post_repair_var_mult[p]) if self.steps_since_repair[p] <= 2 else 1.0
                )
                variances[h, p] = float(P_cur[p, 0, 0] * float(self.var_scale_hp[h_idx, p]) * pr_mult)
        return (means, variances)


@dataclass
class EpisodeSpecV4:
    episode_id: str
    split: str
    scenario_type: str
    seed: int
    load_schedule_mw: np.ndarray
    init_d: np.ndarray
    init_v_age: np.ndarray
    base_drift: np.ndarray
    coupling_mat: np.ndarray
    process_shocks: np.ndarray
    repair_z_shocks: np.ndarray
    sensor_bias_injections: dict[int, float]
    hp_unknown_injections: dict[int, float]
    corrupt_windows: np.ndarray
    obs_seed_per_step: np.ndarray


def generate_episode_suite_v4(base_seed: int) -> list[EpisodeSpecV4]:
    split = "synthetic"
    counts = {"independent": 30, "coupled": 45, "sensor_bias": 30, "corrupted_unknown": 15}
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
            u_sched = (
                1.145
                + 0.042 * np.sin(2.0 * np.pi * t_arr / 6.0 + phase1)
                + 0.022 * np.sin(2.0 * np.pi * t_arr / 24.0 + phase2)
                + rng.normal(0.0, 0.008, size=len(t_arr))
            )
            u_sched = np.clip(u_sched, U_MIN_VALID, U_MAX_VALID)
            init_d = rng.uniform(0.05, 0.2, size=4)
            init_v_age = rng.uniform(350.0, 1000.0, size=4)
            base_drift = rng.uniform(0.0055, 0.0115, size=4)
            lead = rng.choice(4, size=2, replace=False)
            base_drift[lead[0]] = float(rng.uniform(0.0135, 0.0205))
            base_drift[lead[1]] = float(rng.uniform(0.011, 0.0165))
            coupling_mat = np.zeros((4, 4), dtype=np.float64)
            if sc_type in ("coupled", "sensor_bias", "corrupted_unknown"):
                sc_c = 1.0 if sc_type == "coupled" else 0.6
                coupling_mat[3, 0] = 0.011 * sc_c
                coupling_mat[2, 1] = 0.01 * sc_c
                coupling_mat[3, 2] = 0.009 * sc_c
                coupling_mat[0, 3] = 0.005 * sc_c
                coupling_mat[1, 0] = 0.006 * sc_c
            proc_shocks = rng.normal(0.0, float(SYSTEM_SPEC_V4["process_noise_std"]), size=(T, 4))
            rep_shocks = rng.normal(0.0, 1.0, size=(T, 5))
            bias_inj: dict[int, float] = {}
            hp_inj: dict[int, float] = {}
            corrupt_win = np.zeros(T, dtype=bool)
            if sc_type == "sensor_bias":
                for bs in (int(rng.integers(7, 15)), int(rng.integers(24, 35))):
                    sgn = float(rng.choice([-1.0, -1.0, 1.0]))
                    bias_inj[bs] = sgn * float(rng.uniform(4.5, 8.5))
            if sc_type == "corrupted_unknown":
                corrupt_win[rng.choice(T, size=14, replace=False)] = True
                bias_inj[int(rng.integers(10, 20))] = -float(rng.uniform(5.0, 8.5))
                hp_inj[int(rng.integers(28, 38))] = float(rng.uniform(0.25, 0.4))
            obs_seeds = rng.integers(100000, 9999999, size=T, dtype=np.int64)
            episodes.append(
                EpisodeSpecV4(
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
                )
            )
            idx += 1
    return episodes


class ThermalMaintEnvV4:
    """Equipment-centric multi-batch thermal maintenance environment with direct physical run-limit evaluation."""

    def __init__(
        self,
        op: Any | None = None,
        noise_level: float = 0.2,
        truth_eta_shift: float = 0.0,
        truth_outage_cost_mult: float = 1.0,
        max_consec_derate: int | None = None,
        max_cycle_derate: int | None = None,
    ) -> None:
        if op is None:
            raise ValueError("Pass the synthetic response adapter")
        self.op = op
        self.noise_level = float(noise_level)
        self.truth_eta_shift = float(truth_eta_shift)
        self.truth_outage_cost_mult = float(truth_outage_cost_mult)
        self.max_consec_derate = (
            int(SYSTEM_SPEC_V4["max_consecutive_derate_batches"])
            if max_consec_derate is None
            else int(max_consec_derate)
        )
        self.max_cycle_derate = (
            int(SYSTEM_SPEC_V4["max_cycle_derate_batches"])
            if max_cycle_derate is None
            else int(max_cycle_derate)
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
        self.outage_rem = 0
        self.pending_rh_level = 0
        self.pending_lp_level = 0
        self.in_protective_standby = False
        self.consec_derate = 0
        self.total_derate = 0
        self.last_active_load = float(ep.load_schedule_mw[0])
        return self._current_observation()

    def _current_observation(self) -> dict[str, Any]:
        u_now = float(self.ep.load_schedule_mw[self.s])
        u_plan = self.ep.load_schedule_mw[self.s : self.s + self.H + 1].copy()
        timing = globals().get("OBS_TIMING", "previous_service")
        assert timing in ("previous_service", "original", "mask_standby")
        observed_mw = self.last_active_load if timing == "previous_service" else u_now
        available = (
            self.outage_rem == 0
            and observed_mw is not None
            and (timing == "original" or not self.in_protective_standby)
        )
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
                    self.d_true,
                    self.v_age,
                    completed_rh,
                    completed_lp,
                    self.ep.repair_z_shocks[self.s],
                    eta_shift=self.truth_eta_shift,
                )
                self.pending_rh_level = 0
                self.pending_lp_level = 0
                startup_cost = (
                    float(SYSTEM_SPEC_V4["startup_thermal_econ_cost"]) * self.truth_outage_cost_mult
                )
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
        interlock_trip = bool(action.get("interlock_trip", False))
        rh_lv = int(action.get("rh_level", 0))
        lp_lv = int(action.get("lp_level", 0))
        a_sen = int(action.get("a_sen", 0))
        der_idx = int(action.get("derate_idx", 0))
        if rh_lv not in ACTION_LOOKUP["RH"]:
            rh_lv = 0
        if lp_lv not in ACTION_LOOKUP["LP"]:
            lp_lv = 0
        if a_sen not in SENSOR_ACTIONS:
            a_sen = 0
        der_idx = int(np.clip(der_idx, 0, 2))
        if der_idx > 0 and (
            self.consec_derate >= self.max_consec_derate or self.total_derate >= self.max_cycle_derate
        ):
            der_idx = 0
        acc = equipment_action_accounting(rh_lv, lp_lv, a_sen, der_idx, interlock_trip=interlock_trip)
        budget_bad = not interlock_trip and acc["direct_cost"] > self.budget_rem + 1e-09
        while not interlock_trip and acc["direct_cost"] > self.budget_rem + 1e-09:
            c_rh = float(ACTION_LOOKUP["RH"][rh_lv]["direct_cost"])
            c_lp = float(ACTION_LOOKUP["LP"][lp_lv]["direct_cost"])
            if c_lp >= c_rh and lp_lv > 0:
                lp_lv = max((lv for lv in ACTION_LOOKUP["LP"] if lv < lp_lv))
            elif rh_lv > 0:
                rh_lv = max((lv for lv in ACTION_LOOKUP["RH"] if lv < rh_lv))
            elif a_sen > 0:
                a_sen = 0
            else:
                raise RuntimeError("Hard budget projection failed")
            acc = equipment_action_accounting(rh_lv, lp_lv, a_sen, der_idx, interlock_trip=False)
        direct_cost = float(acc["direct_cost"])
        self.budget_rem -= direct_cost
        if self.budget_rem < -1e-08:
            raise RuntimeError("Negative maintenance budget encountered")
        if a_sen == 1 and (not interlock_trip):
            eta_s = float(
                np.clip(
                    SENSOR_ACTIONS[1]["eta_mean"]
                    + SENSOR_ACTIONS[1]["eta_std"] * self.ep.repair_z_shocks[self.s, 4],
                    0.9,
                    1.0,
                )
            )
            self.b_tr_true *= 1.0 - eta_s
        wrong_count = 0
        wrong_cost = 0.0
        if not interlock_trip:
            if rh_lv > 0:
                dims_rh = ACTION_LOOKUP["RH"][rh_lv]["affected_dims"]
                if all((d_before[p] < 0.14 for p in dims_rh)):
                    wrong_count += 1
                    wrong_cost += float(ACTION_LOOKUP["RH"][rh_lv]["direct_cost"])
            if lp_lv > 0:
                dims_lp = ACTION_LOOKUP["LP"][lp_lv]["affected_dims"]
                if all((d_before[p] < 0.14 for p in dims_lp)):
                    wrong_count += 1
                    wrong_cost += float(ACTION_LOOKUP["LP"][lp_lv]["direct_cost"])
            if a_sen > 0 and abs(b_before) < 1.5:
                wrong_count += 1
                wrong_cost += float(SENSOR_ACTIONS[a_sen]["direct_cost"])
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
        if acc["any_planned_shutdown"]:
            self.in_protective_standby = False
            self.consec_derate = 0
            n_out = int(acc["outage_batches"])
            rem_after = n_out - 1
            eta_real = np.zeros(4, dtype=np.float64)
            startup_cost = 0.0
            completed_rh = 0
            completed_lp = 0
            if rem_after == 0:
                completed_rh = rh_lv
                completed_lp = lp_lv
                self.d_true, self.v_age, eta_real = apply_equipment_restoration(
                    self.d_true,
                    self.v_age,
                    completed_rh,
                    completed_lp,
                    self.ep.repair_z_shocks[self.s],
                    eta_shift=self.truth_eta_shift,
                )
                startup_cost = (
                    float(SYSTEM_SPEC_V4["startup_thermal_econ_cost"]) * self.truth_outage_cost_mult
                )
            else:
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
        u_eff = effective_load_in_domain(u_cmd, acc["derate_idx"])
        actual_curtail_mw = max(0.0, u_cmd - u_eff)
        if actual_curtail_mw > 1e-06:
            self.consec_derate += 1
            self.total_derate += 1
        else:
            self.consec_derate = 0
        eta_real = np.zeros(4, dtype=np.float64)
        d_post = self.d_true.copy()
        age_post = self.v_age.copy()
        if rh_lv == 1:
            d_post, age_post, eta_real = apply_equipment_restoration(
                d_post,
                age_post,
                1,
                0,
                self.ep.repair_z_shocks[self.s],
                eta_shift=self.truth_eta_shift,
            )
        sf = load_stress_factor(u_eff)
        age_fac = virtual_age_accel_factor(age_post)
        drift_vec = sf * (self.ep.base_drift * age_fac + self.ep.coupling_mat @ d_post)
        inc = np.maximum(0.0, drift_vec + self.ep.process_shocks[self.s])
        d_next = np.clip(d_post + inc, 0.0, D_MAX_VALID)
        age_next = age_post + self.dt_h * sf
        eval_start = self.op.predict_steady_physical_and_jacobian(
            d_post, u_eff, d_hp_unk=self.d_hp_true
        )
        trip_thr = float(SYSTEM_SPEC_V4["interlock_severe_margin_trip"])
        if eval_start["g_min"] < trip_thr:
            self.consec_derate = 0
            is_new_trip = not self.in_protective_standby
            self.in_protective_standby = True
            if actual_curtail_mw > 1e-06:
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
        eval_end = self.op.predict_steady_physical_and_jacobian(
            d_next, u_eff, d_hp_unk=self.d_hp_true
        )
        g_margins = np.minimum(eval_start["g_margins"], eval_end["g_margins"])
        g_min = float(np.min(g_margins))
        bind_idx = int(np.argmin(g_margins))
        phys_viol = bool(g_min < 0.0)
        end_trip = bool(eval_end["g_min"] < trip_thr)
        if end_trip:
            self.in_protective_standby = True
        interlock_cost_end = (
            float(SYSTEM_SPEC_V4["interlock_unplanned_outage_cost"]) * self.truth_outage_cost_mult
            if end_trip
            else 0.0
        )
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
            "exec_derate_idx": int(acc["derate_idx"]) if actual_curtail_mw > 1e-06 else 0,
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

    def _advance_clock(
        self, info: dict[str, Any]
    ) -> tuple[dict[str, Any] | None, dict[str, Any], bool]:
        self.last_active_load = float(info["u_eff_mw"]) if info["active_hours"] > 1e-08 else None
        self.d_hp_true = max(0.0, 0.72 * self.d_hp_true)
        self.s += 1
        done = self.s >= self.T
        if not done:
            self.b_tr_true += float(self.ep.sensor_bias_injections.get(self.s, 0.0))
            self.d_hp_true = max(
                self.d_hp_true, float(self.ep.hp_unknown_injections.get(self.s, 0.0))
            )
        return (None if done else self._current_observation(), info, done)


# Static planner milp

ACTUAL_LOAD_STRESS = True
MAINT_CATALOG: tuple[dict[str, Any], ...] = (
    {"eq": "RH", "level": 1, **ACTION_LOOKUP["RH"][1]},
    {"eq": "RH", "level": 2, **ACTION_LOOKUP["RH"][2]},
    {"eq": "RH", "level": 3, **ACTION_LOOKUP["RH"][3]},
    {"eq": "LP", "level": 2, **ACTION_LOOKUP["LP"][2]},
    {"eq": "LP", "level": 3, **ACTION_LOOKUP["LP"][3]},
)
K_MAINT = len(MAINT_CATALOG)
R_MEAN_CAT = np.array(
    [
        clipped_residual_moments(
            a["eta_mean"], a["eta_std"], SYSTEM_SPEC_V4["eta_clip_lo"], SYSTEM_SPEC_V4["eta_clip_hi"]
        )[0]
        for a in MAINT_CATALOG
    ],
    dtype=np.float64,
)
R_VAR_CAT = np.array(
    [
        clipped_residual_moments(
            a["eta_mean"], a["eta_std"], SYSTEM_SPEC_V4["eta_clip_lo"], SYSTEM_SPEC_V4["eta_clip_hi"]
        )[1]
        for a in MAINT_CATALOG
    ],
    dtype=np.float64,
)


class RollingPhysicalCVaRMILPV4:
    """Rolling-horizon multi-batch equipment MILP with direct 6-constraint physical CVaR & nonlinear verification."""

    def __init__(self, op: Any | None = None, gamma_plan: float = 0.96) -> None:
        if op is None:
            raise ValueError("Pass the synthetic response adapter")
        self.op = op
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
        if cand_h0.get("interlock_trip", False):
            return (True, 1.0)
        acc = equipment_action_accounting(
            cand_h0["rh_level"], cand_h0["lp_level"], cand_h0["a_sen"], cand_h0["derate_idx"], False
        )
        if acc["any_planned_shutdown"]:
            return (True, 1.0)
        u_eff = effective_load_in_domain(u_cmd_0, acc["derate_idx"])
        mu_post = d_now.copy()
        var_post = var_now.copy()
        if cand_h0["rh_level"] == 1:
            r_m, r_v = (R_MEAN_CAT[0], R_VAR_CAT[0])
            old_m, old_v = (float(mu_post[0]), float(var_post[0]))
            mu_post[0] = r_m * old_m
            var_post[0] = r_m**2 * old_v + r_v * (old_m**2 + old_v)
        inc_nom = np.maximum(0.0, d_f[0] - d_now)
        step_var_inc = np.maximum(1e-06, var_f[0] - var_now)
        load_ratio = (0.86 + 0.3 * (max(0.0, u_eff - 1.06) / 0.14) ** 1.25) / max(
            0.86 + 0.3 * (max(0.0, u_cmd_0 - 1.06) / 0.14) ** 1.25, 0.5
        )
        mu_next = np.clip(mu_post + inc_nom * load_ratio, 0.0, D_MAX_VALID)
        sd_next = np.sqrt(np.maximum(var_post + step_var_inc, 1e-08))
        sd_post = np.sqrt(np.maximum(var_post, 1e-08))
        worst_cvar_slack = 1000000000.0
        for mu_pt, sd_pt in ((mu_post, sd_post), (mu_next, sd_next)):
            ev = self.op.predict_steady_physical_and_jacobian(mu_pt, u_eff, d_hp_unk=d_hp_est)
            g_vals = ev["g_margins"]
            dg_dd = ev["dg_dd"]
            for j in range(N_PHYS_CONSTRAINTS):
                cvar_buf = float(kappa * np.linalg.norm(dg_dd[j] * sd_pt))
                slack = float(g_vals[j] - cvar_buf - margin_buf)
                worst_cvar_slack = min(worst_cvar_slack, slack)
        return (bool(worst_cvar_slack >= -1e-06), float(worst_cvar_slack))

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
        H = (
            1
            if force_horizon_1
            else min(int(SYSTEM_SPEC_V4["planning_window_H"]), max(1, rem_steps), len(d_f))
        )
        kappa = float(
            SYSTEM_SPEC_V4["cvar_normal_multiplier"] if kappa_override is None else kappa_override
        )
        margin_buf = float(
            SYSTEM_SPEC_V4["safety_margin_buffer"]
            if margin_buf_override is None
            else margin_buf_override
        )
        w_t = (
            np.array([10.0, 10.0, 11.0, 12.0], dtype=np.float64)
            if w_term is None
            else np.asarray(w_term, dtype=np.float64)
        )
        consec_der = int(env_state.get("consec_derate", 0))
        total_der = int(env_state.get("total_derate", 0))
        max_consec = int(
            env_state.get("max_consec_derate", SYSTEM_SPEC_V4["max_consecutive_derate_batches"])
        )
        max_cycle = int(env_state.get("max_cycle_derate", SYSTEM_SPEC_V4["max_cycle_derate_batches"]))
        allow_rh = bool(c4_info.get("allow_rh_offline", True))
        allow_lp = bool(c4_info.get("allow_lp_offline", True))
        unknown_flag = bool(c4_info.get("unknown_flagged", False))
        bias_det = bool(c4_info.get("sensor_bias_detected", False))
        a_sen_0 = 1 if bias_det and budget_rem >= self.c_sen - 1e-09 else 0
        budget_avail_maint = float(budget_rem - (self.c_sen if a_sen_0 else 0.0))
        d_hp_est = 0.25 if unknown_flag else 0.0
        mu_ref = np.vstack([np.clip(d_now, 0.0, D_MAX_VALID), np.clip(d_f[:H], 0.0, D_MAX_VALID)])
        var_ref = np.vstack([np.maximum(var_now, 1e-06), np.maximum(var_f[:H], 1e-06)])
        inc_step = np.maximum(0.0, np.diff(mu_ref, axis=0))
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

        MCCORMICK_PAIRS = (
            (0, 0, 9),
            (1, 0, 10),
            (1, 1, 11),
            (2, 0, 12),
            (2, 1, 13),
            (3, 2, 14),
            (3, 3, 15),
            (4, 2, 16),
            (4, 3, 17),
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
            if h == 0 and unknown_flag:
                for k in (1, 2, 3, 4):
                    ub[ix(h, k)] = 0.0
            if not allow_rh:
                if not (enable_grouping and allow_lp and (max(mu_ref[h, 0], mu_ref[h, 1]) >= 0.35)):
                    ub[ix(h, 1)] = 0.0
                    ub[ix(h, 2)] = 0.0
            if not allow_lp:
                if not (enable_grouping and allow_rh and (max(mu_ref[h, 2], mu_ref[h, 3]) >= 0.35)):
                    ub[ix(h, 3)] = 0.0
                    ub[ix(h, 4)] = 0.0
        M_STATE_UB = 1.25
        for p in range(4):
            val0 = float(np.clip(d_now[p], 0.0, D_MAX_VALID))
            lb[imu(0, p)] = val0
            ub[imu(0, p)] = val0
        for h in range(1, H + 1):
            for p in range(4):
                lb[imu(h, p)] = 0.0
                ub[imu(h, p)] = M_STATE_UB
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
        for h in range(H):
            disc = self.gamma_plan**h
            u_cmd = float(np.clip(u_plan_mw[h], U_MIN_VALID, U_MAX_VALID))
            w_disp = dispatch_price_mult(u_cmd)
            u_der1 = effective_load_in_domain(u_cmd, 1)
            u_der2 = effective_load_in_domain(u_cmd, 2)
            if u_cmd - u_der1 <= 0.0001:
                ub[iy_der(h, 0)] = 0.0
            if u_cmd - u_der2 <= 0.0001 or (ACTUAL_LOAD_STRESS and abs(u_der1 - u_der2) < 1e-10):
                ub[iy_der(h, 1)] = 0.0
            for k in range(K_MAINT):
                c_obj[ix(h, k)] += disc * (1.0 + lambda_B) * float(MAINT_CATALOG[k]["direct_cost"])
            c_obj[iz_start(h)] += disc * ((1.0 + lambda_B) * self.c_shut + self.c_start)
            c_obj[iz_out(h)] += disc * (self.dt_h * u_cmd * p_e * w_disp)
            c_obj[iy_der(h, 0)] += disc * (
                self.dt_h * max(0.0, u_cmd - u_der1) * p_e * w_disp * curt_m
            )
            c_obj[iy_der(h, 1)] += disc * (
                self.dt_h * max(0.0, u_cmd - u_der2) * p_e * w_disp * curt_m
            )
            op_l0 = self.op.evaluate_physical_operating_loss(mu_ref[h + 1], u_cmd, 1.0, d_hp_est)
            grad_op = np.zeros(4, dtype=np.float64)
            eps_o = 0.0001
            for p in range(4):
                dp_v = mu_ref[h + 1].copy()
                dp_v[p] = min(D_MAX_VALID, dp_v[p] + eps_o)
                dm_v = mu_ref[h + 1].copy()
                dm_v[p] = max(0.0, dm_v[p] - eps_o)
                grad_op[p] = (
                    self.op.evaluate_physical_operating_loss(dp_v, u_cmd, 1.0, d_hp_est)
                    - self.op.evaluate_physical_operating_loss(dm_v, u_cmd, 1.0, d_hp_est)
                ) / max(dp_v[p] - dm_v[p], 1e-08)
            for p in range(4):
                c_obj[imu(h + 1, p)] += disc * max(0.0, float(grad_op[p]))
            c_obj[iz_out(h)] -= disc * min(op_l0, 0.8 * self.dt_h * u_cmd * p_e * w_disp)
            add_con({ix(h, 0): 1.0, ix(h, 1): 1.0, ix(h, 2): 1.0}, hi=1.0)
            add_con({ix(h, 3): 1.0, ix(h, 4): 1.0}, hi=1.0)
            add_con({ix(h, 0): 1.0, iz_out(h): 1.0}, hi=1.0)
            add_con({iy_der(h, 0): 1.0, iy_der(h, 1): 1.0, iz_out(h): 1.0}, hi=1.0)
            for k_off in (1, 2, 3, 4):
                add_con({ix(h, k_off): 1.0, iz_start(h): -1.0}, hi=0.0)
            add_con(
                {iz_start(h): 1.0, ix(h, 1): -1.0, ix(h, 2): -1.0, ix(h, 3): -1.0, ix(h, 4): -1.0},
                hi=0.0,
            )
            if not enable_grouping:
                add_con({ix(h, 1): 1.0, ix(h, 2): 1.0, ix(h, 3): 1.0, ix(h, 4): 1.0}, hi=1.0)
            carry_terms: dict[int, float] = {}
            if h >= 1:
                carry_terms[ix(h - 1, 2)] = 1.0
                carry_terms[ix(h - 1, 3)] = 1.0
                carry_terms[ix(h - 1, 4)] = 1.0
            if h >= 2:
                carry_terms[ix(h - 2, 4)] = 1.0
            for c_var in carry_terms:
                add_con({iz_start(h): 1.0, c_var: 1.0}, hi=1.0)
                add_con({c_var: 1.0, iz_out(h): -1.0}, hi=0.0)
            add_con({iz_start(h): 1.0, iz_out(h): -1.0}, hi=0.0)
            ub_z = {iz_out(h): 1.0, iz_start(h): -1.0}
            for c_var in carry_terms:
                ub_z[c_var] = -1.0
            add_con(ub_z, hi=0.0)
            if (
                enable_grouping
                and (not allow_rh)
                and allow_lp
                and (max(mu_ref[h, 0], mu_ref[h, 1]) >= 0.35)
            ):
                add_con({ix(h, 1): 1.0, ix(h, 2): 1.0, ix(h, 3): -1.0, ix(h, 4): -1.0}, hi=0.0)
            if (
                enable_grouping
                and (not allow_lp)
                and allow_rh
                and (max(mu_ref[h, 2], mu_ref[h, 3]) >= 0.35)
            ):
                add_con({ix(h, 3): 1.0, ix(h, 4): 1.0, ix(h, 1): -1.0, ix(h, 2): -1.0}, hi=0.0)
            for k_m, p_m, slot_w in MCCORMICK_PAIRS:
                M_b = M_STATE_UB
                add_con({iw(h, slot_w): 1.0, ix(h, k_m): -M_b}, hi=0.0)
                add_con({iw(h, slot_w): 1.0, imu(h, p_m): -1.0}, hi=0.0)
                add_con({iw(h, slot_w): 1.0, imu(h, p_m): -1.0, ix(h, k_m): -M_b}, lo=-M_b)
            for p in range(4):
                dyn = {imu(h + 1, p): 1.0, imu(h, p): -1.0, iz_out(h): float(inc_step[h, p])}
                for k_m, p_m, slot_w in MCCORMICK_PAIRS:
                    if p_m == p:
                        dyn[iw(h, slot_w)] = float(1.0 - R_MEAN_CAT[k_m])
                for j, actual in enumerate((u_der1, u_der2)):
                    saving = (
                        1.0 - load_stress_factor(actual) / load_stress_factor(u_cmd)
                        if ACTUAL_LOAD_STRESS
                        else (0.08, 0.16)[j]
                    )
                    dyn[iy_der(h, j)] = saving * float(inc_step[h, p])
                add_con(dyn, lo=float(inc_step[h, p]), hi=float(inc_step[h, p]))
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
                g_ep = self.op.predict_steady_physical_and_jacobian(e_p, u_cmd, d_hp_unk=d_hp_est)[
                    "g_margins"
                ]
                S_sec[:, p_s] = (g_ep - g_zero) / a_p
            mu_norm2 = float(np.dot(mu_r, mu_r))
            if mu_norm2 > 1e-08:
                res_ref = ev0["g_margins"] - (g_zero + S_sec @ mu_r)
                S_adj = S_sec + np.outer(res_ref, mu_r / mu_norm2)
            else:
                S_adj = S_sec
            sd_open = np.sqrt(var_ref[h + 1])
            for j in range(N_PHYS_CONSTRAINTS):
                sg = S_adj[j]
                dg_loc = ev0["dg_dd"][j]
                cvar_buf = float(
                    kappa * max(np.linalg.norm(sg * sd_open), np.linalg.norm(dg_loc * sd_open))
                )
                rel1 = float(ev1["g_margins"][j] - ev0["g_margins"][j])
                rel2 = float(ev2["g_margins"][j] - ev0["g_margins"][j])
                rhs = cvar_buf + margin_buf - float(g_zero[j])
                con_c: dict[int, float] = {iz_out(h): 5.0, iy_der(h, 0): rel1, iy_der(h, 1): rel2}
                for p in range(4):
                    con_c[imu(h + 1, p)] = float(sg[p])
                add_con(con_c, lo=rhs)
        for p in range(4):
            c_obj[imu(H, p)] += self.gamma_plan**H * float(w_t[p])
        bud_con: dict[int, float] = {}
        for h in range(H):
            for k in range(K_MAINT):
                bud_con[ix(h, k)] = float(MAINT_CATALOG[k]["direct_cost"])
            bud_con[iz_start(h)] = self.c_shut
        add_con(bud_con, hi=max(0.0, budget_avail_maint))
        rem_der_budget = max(0, max_cycle - total_der)
        tot_der_con: dict[int, float] = {}
        for h in range(H):
            tot_der_con[iy_der(h, 0)] = 1.0
            tot_der_con[iy_der(h, 1)] = 1.0
        add_con(tot_der_con, hi=float(rem_der_budget))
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
        A_mat = np.vstack(rows_A)
        res = milp(
            c=c_obj,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=LinearConstraint(A_mat, rows_lb, rows_ub),
            options={"time_limit": 3.0, "mip_rel_gap": 0.0001, "threads": 1},
        )
        cand_h0 = None
        solver_status = "infeasible"
        if res.success and res.x is not None:
            xv = res.x
            rh_lv = (
                1
                if xv[ix(0, 0)] > 0.5
                else 2 if xv[ix(0, 1)] > 0.5 else 3 if xv[ix(0, 2)] > 0.5 else 0
            )
            lp_lv = 2 if xv[ix(0, 3)] > 0.5 else 3 if xv[ix(0, 4)] > 0.5 else 0
            der_i = 1 if xv[iy_der(0, 0)] > 0.5 else 2 if xv[iy_der(0, 1)] > 0.5 else 0
            cand_h0 = {
                "rh_level": rh_lv,
                "lp_level": lp_lv,
                "a_sen": a_sen_0,
                "derate_idx": 0 if rh_lv >= 2 or lp_lv >= 2 else der_i,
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
        best_fb = None
        best_fb_key = (1, float("inf"))
        u0 = float(np.clip(u_plan_mw[0], U_MIN_VALID, U_MAX_VALID))
        w0 = dispatch_price_mult(u0)
        der_allowed = [0]
        if enable_derating and consec_der < max_consec and (total_der < max_cycle):
            for d_i in (1, 2):
                if (
                    ACTUAL_LOAD_STRESS
                    and d_i == 2
                    and (
                        abs(effective_load_in_domain(u0, 1) - effective_load_in_domain(u0, 2)) < 1e-10
                    )
                ):
                    continue
                if u0 - effective_load_in_domain(u0, d_i) > 0.0001:
                    der_allowed.append(d_i)
        ev_now = self.op.predict_steady_physical_and_jacobian(d_now, u0, d_hp_unk=d_hp_est)
        g_now_min = float(ev_now["g_min"])
        for rh_lv in (0, 1, 2, 3):
            if rh_lv >= 2 and (unknown_flag or not allow_rh):
                continue
            for lp_lv in (0, 2, 3):
                if rh_lv == 1 and lp_lv >= 2:
                    continue
                if lp_lv >= 2 and (unknown_flag or not allow_lp):
                    continue
                if not enable_grouping and rh_lv >= 2 and (lp_lv >= 2):
                    continue
                is_off = rh_lv >= 2 or lp_lv >= 2
                for der_i in [0] if is_off else der_allowed:
                    acc = equipment_action_accounting(rh_lv, lp_lv, a_sen_0, der_i, False)
                    if acc["direct_cost"] > budget_rem + 1e-09:
                        continue
                    c_try = {
                        "rh_level": rh_lv,
                        "lp_level": lp_lv,
                        "a_sen": a_sen_0,
                        "derate_idx": der_i,
                        "interlock_trip": False,
                    }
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
                                spec["eta_mean"],
                                spec["eta_std"],
                                SYSTEM_SPEC_V4["eta_clip_lo"],
                                SYSTEM_SPEC_V4["eta_clip_hi"],
                            )
                            for dp in spec["affected_dims"]:
                                old_m, old_v = (float(d_after[dp]), float(var_after[dp]))
                                d_after[dp] = rm * old_m
                                var_after[dp] = rm**2 * old_v + rv * (old_m**2 + old_v)
                    ret_tier = 0
                    if is_off:
                        h_ret = min(int(acc["outage_batches"]), len(u_plan_mw) - 1)
                        u_ret = float(np.clip(u_plan_mw[h_ret], U_MIN_VALID, U_MAX_VALID))
                        inc_ret = inc_step[min(h_ret, H - 1)]
                        step_var_ret = np.maximum(
                            1e-06, var_ref[min(h_ret + 1, H)] - var_ref[min(h_ret, H - 1)]
                        )
                        d_ret_end = np.clip(d_after + inc_ret, 0.0, D_MAX_VALID)
                        sd_ret_s = np.sqrt(np.maximum(var_after, 1e-08))
                        sd_ret_e = np.sqrt(np.maximum(var_after + step_var_ret, 1e-08))
                        worst_ret_slack = 1000000000.0
                        min_ret_g = 1000000000.0
                        for pt_m, pt_sd in ((d_after, sd_ret_s), (d_ret_end, sd_ret_e)):
                            ev_r = self.op.predict_steady_physical_and_jacobian(
                                pt_m, u_ret, d_hp_unk=d_hp_est
                            )
                            min_ret_g = min(min_ret_g, float(ev_r["g_min"]))
                            for j_r in range(N_PHYS_CONSTRAINTS):
                                sl_r = float(
                                    ev_r["g_margins"][j_r]
                                    - kappa * np.linalg.norm(ev_r["dg_dd"][j_r] * pt_sd)
                                    - margin_buf
                                )
                                worst_ret_slack = min(worst_ret_slack, sl_r)
                        ret_ok = worst_ret_slack >= -1e-06
                        if not ret_ok:
                            if min_ret_g < g_now_min + 0.15:
                                continue
                            ret_tier = 1
                    sc = (1.0 + lambda_B) * acc["direct_cost"] + float(np.dot(w_t, d_after))
                    if is_off:
                        sc += acc["outage_batches"] * self.dt_h * u0 * p_e * w0 + self.c_start
                    else:
                        sc += self.dt_h * max(
                            0.0, u0 - u_eff
                        ) * p_e * w0 * curt_m + self.op.evaluate_physical_operating_loss(
                            d_after, u_eff, 1.0, d_hp_est
                        )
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

    def __init__(
        self, minor_thr: float = 0.5, online_thr: float = 0.32, derate_thr: float = 0.58
    ) -> None:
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
            return {
                "rh_level": 0,
                "lp_level": 0,
                "a_sen": 0,
                "derate_idx": 0,
                "interlock_trip": False,
            }
        a_sen = 1 if c4_info.get("sensor_bias_detected", False) and budget_rem >= self.c_sen else 0
        rem_b = budget_rem - (self.c_sen if a_sen else 0.0)
        unknown = bool(c4_info.get("unknown_flagged", False))
        allow_rh = bool(c4_info.get("allow_rh_offline", True)) and (not unknown)
        allow_lp = bool(c4_info.get("allow_lp_offline", True)) and (not unknown)
        rh_d = max(float(d_now[0]), float(d_now[1]))
        lp_d = max(float(d_now[2]), float(d_now[3]))
        rh_lv = 0
        lp_lv = 0
        if lp_d >= self.minor_thr and allow_lp:
            lp_lv = 2
        if rh_d >= self.minor_thr and allow_rh:
            rh_lv = 2
        elif float(d_now[0]) >= self.online_thr and lp_lv == 0:
            rh_lv = 1
        acc = equipment_action_accounting(rh_lv, lp_lv, a_sen, 0, False)
        if acc["direct_cost"] > budget_rem + 1e-09:
            if lp_lv >= 2 and rh_lv >= 2:
                if lp_d >= rh_d:
                    rh_lv = 0
                else:
                    lp_lv = 0
            acc = equipment_action_accounting(rh_lv, lp_lv, a_sen, 0, False)
            if acc["direct_cost"] > budget_rem + 1e-09:
                lp_lv = 0
                rh_lv = 1 if float(d_now[0]) >= self.online_thr and rem_b >= 0.85 else 0
        der_i = 0
        if rh_lv < 2 and lp_lv < 2 and (max(rh_d, lp_d) >= self.derate_thr) and (u_now_mw >= 1.15):
            if int(env_state.get("consec_derate", 0)) < int(
                env_state.get("max_consec_derate", 2)
            ) and int(env_state.get("total_derate", 0)) < int(env_state.get("max_cycle_derate", 10)):
                der_i = 1
        return {
            "rh_level": rh_lv,
            "lp_level": lp_lv,
            "a_sen": a_sen,
            "derate_idx": der_i,
            "interlock_trip": False,
        }


# Metrics and baselines

LAMBDA_B_MAX = 6.0
W_TERM_MAX = 28.0


class InitTerminalCostCoordinatorV4:
    """Non-PPO fitted long-horizon terminal-cost & budget-scarcity coordinator (3-way attribution comparator).

    Parameterized transparently by 6 interpretable coefficients fitted strictly on train/val WITHOUT PPO:
      - budget_need = c_need * rem_frac * (0.5 + 0.5 * sum(d_hat))
      - scarcity    = max(0, budget_need - budget_rem) / (budget_rem + 2.5)
      - lambda_B    = clip(lam_0 + lam_sc * scarcity, 0, LAMBDA_B_MAX)
      - w_term[p]   = clip(w_base[p] * (w_end + w_hor * rem_frac) * (1 + w_b * (budget_rem / 26.0)), 0, W_TERM_MAX)
    """

    def __init__(self, params: dict[str, float] | None = None) -> None:
        self.params = dict(
            params
            or {
                "c_need": 22.0,
                "lam_0": 0.0,
                "lam_sc": 2.2,
                "w_end": 0.15,
                "w_hor": 1.15,
                "w_b": 0.2,
                "w_scale_rh": 1.0,
                "w_scale_lp": 1.15,
            }
        )

    def compute(
        self, d_hat: np.ndarray, budget_rem: float, rem_steps: int
    ) -> tuple[float, np.ndarray]:
        p = self.params
        rem_frac = float(np.clip(rem_steps / float(SYSTEM_SPEC_V4["horizon_batches"]), 0.0, 1.0))
        d_sum = float(np.sum(np.clip(d_hat, 0.0, 1.0)))
        need = float(p["c_need"]) * rem_frac * (0.65 + 0.35 * d_sum)
        scarcity = max(0.0, need - float(budget_rem)) / (max(0.0, float(budget_rem)) + 2.5)
        lam_b = float(np.clip(float(p["lam_0"]) + float(p["lam_sc"]) * scarcity, 0.0, LAMBDA_B_MAX))
        hor_fac = float(p["w_end"]) + float(p["w_hor"]) * rem_frac
        bud_fac = 1.0 + float(p["w_b"]) * float(np.clip(budget_rem / 26.0, 0.0, 1.2))
        if rem_steps <= 3:
            hor_fac *= rem_steps / 4.0
        base = np.array(
            [
                10.0 * float(p["w_scale_rh"]),
                10.0 * float(p["w_scale_rh"]),
                11.0 * float(p["w_scale_lp"]),
                12.0 * float(p["w_scale_lp"]),
            ],
            dtype=np.float64,
        )
        w_t = np.clip(base * hor_fac * bud_fac, 0.0, W_TERM_MAX)
        return (lam_b, w_t)

    def to_raw_target(self, d_hat: np.ndarray, budget_rem: float, rem_steps: int) -> np.ndarray:
        """Inverse sigmoid target kept strictly inside active gradient region [0.06, 0.94] for PPO warm-start."""
        lam_b, w_t = self.compute(d_hat, budget_rem, rem_steps)
        s0 = float(np.clip(lam_b / LAMBDA_B_MAX, 0.06, 0.94))
        s14 = np.clip(w_t / W_TERM_MAX, 0.06, 0.94)
        s_all = np.concatenate([[s0], s14])
        return np.log(s_all / (1.0 - s_all)).astype(np.float32)


_W_OP = None
_W_TRACER = None
_W_MILP = None


def _init_worker_objects():
    if _W_OP is None or _W_TRACER is None or _W_MILP is None:
        raise RuntimeError("A response adapter must be installed before a replay.")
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
    assert method == "Init-Terminal-Cost"
    env = ThermalMaintEnvV4(op=op, **env_kwargs)
    flt = MGDIP4DFilterV4(calibrated_cfg=pred_cfg)
    obs = env.reset(ep, budget_max=budget_max)
    init_coord = InitTerminalCostCoordinatorV4(coord_spec["init_params"])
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
        "rh_l1": 0,
        "rh_l2": 0,
        "rh_l3": 0,
        "lp_l2": 0,
        "lp_l3": 0,
        "sen_cal": 0,
    }
    solve_ms = []
    cur_consec = 0
    last_c4 = {
        "allow_rh_offline": False,
        "allow_lp_offline": False,
        "sensor_bias_detected": False,
        "unknown_flagged": False,
    }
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
                d_prior=flt.level if flt.initialized else None,
            )
            d_est, var_est = flt.update_with_observation(
                c4_info["d_obs"], c4_info["cov_obs"], obs.get("obs_load", obs["u_now_mw"])
            )
            last_c4 = c4_info
        else:
            c4_info = dict(last_c4, sensor_bias_detected=False)
            d_est = flt.level.copy()
            var_est = np.array([flt.P[p, 0, 0] for p in range(4)], dtype=np.float64)
        d_f, var_f = flt.predict_multi_step(
            obs["u_plan_mw"], horizon_H=int(SYSTEM_SPEC_V4["planning_window_H"])
        )
        lam_b, w_t = init_coord.compute(d_est, obs["budget_rem"], rem_steps)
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
            int(info["completed_rh_level"]),
            int(info["completed_lp_level"]),
            float(info["active_hours"]),
            float(info["u_eff_mw"]),
        )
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
            actual_curt_pct = (
                100.0
                * max(0.0, float(info["u_cmd_mw"]) - float(info["u_eff_mw"]))
                / max(float(info["u_cmd_mw"]), 1e-06)
            )
            if actual_curt_pct > 0.001:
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
        if info.get("forced_standby", False) or mode in (
            "protection_interlock_trip",
            "forced_standby_continue",
            "hardware_interlock_trip",
            "hardware_standby_continue",
        ):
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
    ledger_err = abs(budget_max - env.budget_rem - m["direct_cost"])
    m["budget_max"] = float(budget_max)
    m["budget_rem_end"] = float(env.budget_rem)
    m["budget_used_pct"] = 100.0 * (budget_max - env.budget_rem) / max(budget_max, 1e-06)
    m["budget_ledger_abs_err"] = float(ledger_err)
    m["in_service_viol_rate_pct"] = 100.0 * m["phys_viol_steps"] / max(1, m["in_service_steps"])
    m["full_cycle_viol_rate_pct"] = 100.0 * m["phys_viol_steps"] / T
    m["forced_standby_hours"] = float(m["forced_standby_batches"] * dt_h)
    m["planned_outage_hours"] = float(m["planned_outage_batches"] * dt_h)
    m["outage_share_pct"] = 100.0 * m["planned_outage_batches"] / T
    m["forced_standby_share_pct"] = 100.0 * m["forced_standby_batches"] / T
    m["derate_share_pct"] = 100.0 * m["derate_batches"] / T
    m["mean_actual_derate_pct"] = m["actual_derate_pct_sum"] / max(1, m["derate_batches"])
    m["load_delivery_pct"] = 100.0 * m["delivered_load_h"] / max(m["scheduled_load_h"], 1e-06)
    m["mean_solve_ms"] = float(np.mean(solve_ms)) if solve_ms else 0.0
    if m["min_g_in_service"] > 9.0:
        m["min_g_in_service"] = 1.0
    return {
        "episode_id": ep.episode_id,
        "scenario_type": ep.scenario_type,
        "metrics": m,
    }
