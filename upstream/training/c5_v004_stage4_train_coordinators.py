"""Stage 4 — Coordinator & Baseline Training (v004):
  1) Fits `Init-Terminal-Cost (No PPO)` strictly on `train` & selects on `val` (no RL!).
  2) Trains `Pure-PPO` (end-to-end discrete policy without MILP) strictly on `train` & selects on `val`.
  3) Warm-starts `MG-RCMD (Full PPO-Coordinated MILP)` from `Init-Terminal-Cost`, runs multi-budget
     PPO strictly on `train` (using `FastCalibratedTracerV4` calibrated from Exp 1 `train` stats),
     and selects the best checkpoint strictly via REAL full-pipeline Ch.2+Ch.4+MILP validation on `val`!

ZERO leakage: NEVER touches `test_aligned`, `test_v004_fresh`, or `stage3_small`!
"""
from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
sys.dont_write_bytecode = True

import concurrent.futures as cf
import copy
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal

V004_DIR = Path(__file__).resolve().parent
if str(V004_DIR) not in sys.path:
    sys.path.insert(0, str(V004_DIR))

from guard_c5_v004 import EXP_ROOT, load_json, save_json, writable_path
from c5_v004_domain_and_physics import get_shared_operator_v4
from c5_v004_equipment_actions import SENSOR_ACTIONS, SYSTEM_SPEC_V4
from c5_v004_env_and_inheritance import EpisodeSpecV4, MGDIP4DFilterV4, ThermalMaintEnvV4, generate_episode_suite_v4
from c5_v004_static_planner_milp import RollingPhysicalCVaRMILPV4
from c5_v004_metrics_and_baselines import (
    PURE_PPO_ACTIONS,
    FastCalibratedTracerV4,
    InitTerminalCostCoordinatorV4,
    MGRCMDCoordinatorNetV4,
    PurePPOActorCriticV4,
    build_rl_state_v4,
    decode_coordinator_params,
    evaluate_policy_parallel,
)


# ==============================================================================
# Multiprocessing Workers for Fast Inner Training Rollouts (strictly on `train`)
# ==============================================================================
_T_OP = None
_T_MILP = None


def _get_train_worker():
    global _T_OP, _T_MILP
    if _T_OP is None:
        _T_OP = get_shared_operator_v4()
        _T_MILP = RollingPhysicalCVaRMILPV4(_T_OP)
    return _T_OP, _T_MILP


def _fast_eval_init_worker(args: tuple[EpisodeSpecV4, float, dict[str, Any], dict[str, float], int]) -> float:
    """Fast calibrated rollout on `train` for fitting Init-Terminal-Cost (No PPO)."""
    ep, budget_max, pred_cfg, init_params, seed_off = args
    op, milp_p = _get_train_worker()
    env = ThermalMaintEnvV4(op=op, noise_level=0.20)
    flt = MGDIP4DFilterV4(calibrated_cfg=pred_cfg)
    ftracer = FastCalibratedTracerV4(pred_cfg["empirical_tracer_stats_train"])
    coord = InitTerminalCostCoordinatorV4(init_params)
    rng = np.random.default_rng(ep.seed + seed_off)

    obs = env.reset(ep, budget_max=budget_max)
    T = int(SYSTEM_SPEC_V4["horizon_batches"])
    tot_cost = 0.0
    last_c4 = {"allow_rh_offline": False, "allow_lp_offline": False, "sensor_bias_detected": False, "unknown_flagged": False}
    done = False
    while not done and obs is not None:
        s = int(obs["step"])
        rem_steps = T - s
        if obs["window"] is not None:
            c4 = ftracer.sample_c4_info(obs, bool(ep.corrupt_windows[s]), rng)
            d_est, var_est = flt.update_with_observation(c4["d_obs"], c4["cov_obs"], obs["u_now_mw"])
            last_c4 = c4
        else:
            c4 = last_c4
            d_est = flt.level.copy()
            var_est = np.array([flt.P[p, 0, 0] for p in range(4)], dtype=np.float64)
        d_f, var_f = flt.predict_multi_step(obs["u_plan_mw"], horizon_H=int(SYSTEM_SPEC_V4["planning_window_H"]))
        env_state = {
            "outage_rem": int(obs["outage_rem"]), "consec_derate": int(obs["consec_derate"]),
            "total_derate": int(obs["total_derate"]), "max_consec_derate": int(obs["max_consec_derate"]),
            "max_cycle_derate": int(obs["max_cycle_derate"]), "remaining_steps": rem_steps,
        }
        lam_b, w_t = coord.compute(d_est, obs["budget_rem"], rem_steps)
        act = milp_p.solve(d_est, var_est, d_f, var_f, obs["u_plan_mw"], obs["budget_rem"], c4, env_state, lambda_B=lam_b, w_term=w_t)
        obs, info, done = env.step(act)
        flt.propagate_after_step(int(info["completed_rh_level"]), int(info["completed_lp_level"]), float(info["active_hours"]), float(info["u_eff_mw"]))
        tot_cost += float(info["econ_step_cost"])
    return tot_cost


def _ppo_milp_rollout_worker(args: tuple[EpisodeSpecV4, float, dict[str, Any], dict[str, Any], int, bool]) -> dict[str, Any]:
    """Collect one PPO trajectory (states, raw_actions, logps, values, rewards, dones) for MG-RCMD on `train`."""
    ep, budget_max, pred_cfg, net_state_dict, rollout_seed, deterministic = args
    op, milp_p = _get_train_worker()
    net = MGRCMDCoordinatorNetV4()
    net.load_state_dict(net_state_dict)
    net.eval()

    env = ThermalMaintEnvV4(op=op, noise_level=0.20)
    flt = MGDIP4DFilterV4(calibrated_cfg=pred_cfg)
    ftracer = FastCalibratedTracerV4(pred_cfg["empirical_tracer_stats_train"])
    rng = np.random.default_rng(rollout_seed)
    torch.manual_seed(int(rollout_seed % (2**31 - 1)))

    obs = env.reset(ep, budget_max=budget_max)
    T = int(SYSTEM_SPEC_V4["horizon_batches"])
    last_c4 = {"allow_rh_offline": False, "allow_lp_offline": False, "sensor_bias_detected": False, "unknown_flagged": False}

    states, actions, logps, values, rewards, dones = [], [], [], [], [], []
    tot_cost = 0.0
    stby_batches = 0
    done = False
    while not done and obs is not None:
        s = int(obs["step"])
        rem_steps = T - s
        if obs["window"] is not None:
            c4 = ftracer.sample_c4_info(obs, bool(ep.corrupt_windows[s]), rng)
            d_est, var_est = flt.update_with_observation(c4["d_obs"], c4["cov_obs"], obs["u_now_mw"])
            last_c4 = c4
        else:
            c4 = last_c4
            d_est = flt.level.copy()
            var_est = np.array([flt.P[p, 0, 0] for p in range(4)], dtype=np.float64)
        d_f, var_f = flt.predict_multi_step(obs["u_plan_mw"], horizon_H=int(SYSTEM_SPEC_V4["planning_window_H"]))
        env_state = {
            "outage_rem": int(obs["outage_rem"]), "consec_derate": int(obs["consec_derate"]),
            "total_derate": int(obs["total_derate"]), "max_consec_derate": int(obs["max_consec_derate"]),
            "max_cycle_derate": int(obs["max_cycle_derate"]), "remaining_steps": rem_steps,
        }

        is_decision_step = (env_state["outage_rem"] == 0)
        if is_decision_step:
            st_vec = build_rl_state_v4(
                d_est, var_est, obs["u_plan_mw"], obs["budget_rem"], budget_max,
                rem_steps, env_state["consec_derate"], env_state["total_derate"], c4,
            )
            with torch.no_grad():
                mu, std, val = net(torch.as_tensor(st_vec, dtype=torch.float32).unsqueeze(0))
                dist = Normal(mu.squeeze(0), std.squeeze(0))
                raw_a = mu.squeeze(0) if deterministic else dist.sample()
                lp = float(dist.log_prob(raw_a).sum().item())
                v_est = float(val.item())
            lam_b, w_t = decode_coordinator_params(raw_a.numpy())
            act = milp_p.solve(d_est, var_est, d_f, var_f, obs["u_plan_mw"], obs["budget_rem"], c4, env_state, lambda_B=lam_b, w_term=w_t)
            obs, info, done = env.step(act)
            flt.propagate_after_step(int(info["completed_rh_level"]), int(info["completed_lp_level"]), float(info["active_hours"]), float(info["u_eff_mw"]))
            step_c = float(info["econ_step_cost"])
            tot_cost += step_c
            if info.get("forced_standby", False):
                stby_batches += 1
            states.append(st_vec)
            actions.append(raw_a.numpy().astype(np.float32))
            logps.append(lp)
            values.append(v_est)
            rewards.append(-step_c / 10.0)
            dones.append(float(done))
        else:
            # Outage continuation batch: accumulate its exact economic downtime cost into the initiating decision step!
            act = {"rh_level": 0, "lp_level": 0, "a_sen": 0, "derate_idx": 0, "interlock_trip": False}
            obs, info, done = env.step(act)
            flt.propagate_after_step(int(info["completed_rh_level"]), int(info["completed_lp_level"]), float(info["active_hours"]), float(info["u_eff_mw"]))
            step_c = float(info["econ_step_cost"])
            tot_cost += step_c
            if rewards:
                rewards[-1] += -step_c / 10.0
                if done:
                    dones[-1] = 1.0

    return {
        "states": np.asarray(states, dtype=np.float32),
        "actions": np.asarray(actions, dtype=np.float32),
        "logps": np.asarray(logps, dtype=np.float32),
        "values": np.asarray(values, dtype=np.float32),
        "rewards": np.asarray(rewards, dtype=np.float32),
        "dones": np.asarray(dones, dtype=np.float32),
        "tot_cost": tot_cost,
        "stby_batches": stby_batches,
        "budget_max": budget_max,
    }


def compute_gae(rewards: np.ndarray, values: np.ndarray, dones: np.ndarray, gamma: float = 0.99, lam: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    n = len(rewards)
    adv = np.zeros(n, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(n)):
        next_v = 0.0 if (t == n - 1 or dones[t] > 0.5) else float(values[t + 1])
        next_nt = 1.0 - float(dones[t])
        delta = float(rewards[t]) + gamma * next_v * next_nt - float(values[t])
        last_gae = delta + gamma * lam * next_nt * last_gae
        adv[t] = last_gae
    ret = adv + values
    return adv, ret


# ==============================================================================
# Step 1: Fit Init-Terminal-Cost (No PPO) Strictly on `train`, Select on `val`
# ==============================================================================
def fit_init_terminal_cost(train_eps: list[EpisodeSpecV4], val_eps: list[EpisodeSpecV4], pred_cfg: dict[str, Any], n_workers: int = 6) -> dict[str, Any]:
    print("\n[Stage 4.1] Fitting Init-Terminal-Cost (No PPO) strictly on `train` & selecting on `val`...", flush=True)
    # Use 36 stratified train episodes x 3 budgets for fast non-RL parameter search
    sub_train = train_eps[::3][:36]
    budgets = list(SYSTEM_SPEC_V4["budget_tiers"].values())

    candidates: list[dict[str, float]] = [
        {"c_need": 20.0, "lam_0": 0.0, "lam_sc": 1.5, "w_end": 0.15, "w_hor": 1.05, "w_b": 0.15, "w_scale_rh": 1.00, "w_scale_lp": 1.10},
        {"c_need": 24.0, "lam_0": 0.0, "lam_sc": 2.5, "w_end": 0.10, "w_hor": 1.10, "w_b": 0.25, "w_scale_rh": 0.95, "w_scale_lp": 1.15},
        {"c_need": 28.0, "lam_0": 0.0, "lam_sc": 3.5, "w_end": 0.05, "w_hor": 1.00, "w_b": 0.30, "w_scale_rh": 0.85, "w_scale_lp": 1.15},
        {"c_need": 30.0, "lam_0": 0.2, "lam_sc": 4.2, "w_end": 0.05, "w_hor": 0.90, "w_b": 0.35, "w_scale_rh": 0.75, "w_scale_lp": 1.20},
        {"c_need": 26.0, "lam_0": 0.0, "lam_sc": 3.0, "w_end": 0.05, "w_hor": 1.20, "w_b": 0.40, "w_scale_rh": 0.90, "w_scale_lp": 1.25},
        {"c_need": 32.0, "lam_0": 0.1, "lam_sc": 4.8, "w_end": 0.00, "w_hor": 0.85, "w_b": 0.40, "w_scale_rh": 0.70, "w_scale_lp": 1.15},
        {"c_need": 24.0, "lam_0": 0.0, "lam_sc": 2.0, "w_end": 0.00, "w_hor": 0.95, "w_b": 0.20, "w_scale_rh": 0.80, "w_scale_lp": 1.05},
        {"c_need": 35.0, "lam_0": 0.3, "lam_sc": 5.5, "w_end": 0.00, "w_hor": 0.80, "w_b": 0.30, "w_scale_rh": 0.65, "w_scale_lp": 1.10},
    ]

    scored = []
    with cf.ProcessPoolExecutor(max_workers=n_workers) as ex:
        for idx, cand in enumerate(candidates):
            tasks = [(ep, b, pred_cfg, cand, 100 + idx) for b in budgets for ep in sub_train]
            costs = list(ex.map(_fast_eval_init_worker, tasks))
            n_sub = len(sub_train)
            c_gen = float(np.mean(costs[:n_sub]))
            c_mod = float(np.mean(costs[n_sub : 2 * n_sub]))
            c_tig = float(np.mean(costs[2 * n_sub :]))
            c_avg = float(np.mean([c_gen, c_mod, c_tig]))
            scored.append((c_avg, cand, {"generous": round(c_gen, 2), "moderate": round(c_mod, 2), "tight": round(c_tig, 2)}))
            print(f"  cand {idx}: avg={c_avg:.2f} (gen={c_gen:.2f}, mod={c_mod:.2f}, tig={c_tig:.2f})", flush=True)

    scored.sort(key=lambda x: x[0])
    # Validate top-3 candidates strictly on `val` (40 eps x 3 budgets) via REAL full Ch.2+Ch.4+MILP pipeline!
    best_val_avg = float("inf")
    best_params = scored[0][1]
    best_val_detail: dict[str, Any] = {}
    for rank, (_, cand, _) in enumerate(scored[:3]):
        v_det = {}
        v_costs = []
        for t_name, b_val in SYSTEM_SPEC_V4["budget_tiers"].items():
            agg, _ = evaluate_policy_parallel(
                val_eps, b_val, "Init-Terminal-Cost", pred_cfg, n_workers=n_workers, coord_spec={"init_params": cand}
            )
            v_det[t_name] = agg
            v_costs.append(agg["econ_cost_mean"])
        v_avg = float(np.mean(v_costs))
        print(f"  [REAL Val top-{rank}] avg={v_avg:.2f} (gen={v_det['generous']['econ_cost_mean']:.2f}, mod={v_det['moderate']['econ_cost_mean']:.2f}, tig={v_det['tight']['econ_cost_mean']:.2f})", flush=True)
        if v_avg < best_val_avg:
            best_val_avg = v_avg
            best_params = cand
            best_val_detail = v_det

    out = {
        "fitted_at": datetime.now().isoformat(timespec="seconds"),
        "params": best_params,
        "val_avg_econ_cost": round(best_val_avg, 2),
        "val_metrics_real_pipeline": best_val_detail,
    }
    save_json(EXP_ROOT / "models/init_terminal_cost_frozen.json", out)
    return out


# ==============================================================================
# Step 2: Train Pure-PPO (End-to-End Discrete Policy, No MILP) Strictly on `train`
# ==============================================================================
def train_pure_ppo(train_eps: list[EpisodeSpecV4], val_eps: list[EpisodeSpecV4], pred_cfg: dict[str, Any], n_workers: int = 6) -> dict[str, Any]:
    print("\n[Stage 4.2] Training Pure-PPO (end-to-end discrete policy without MILP) on `train`...", flush=True)
    torch.manual_seed(2026)
    np.random.seed(2026)
    op = get_shared_operator_v4()
    ftracer = FastCalibratedTracerV4(pred_cfg["empirical_tracer_stats_train"])
    net = PurePPOActorCriticV4()
    opt = torch.optim.Adam(net.parameters(), lr=8e-4)

    budgets = list(SYSTEM_SPEC_V4["budget_tiers"].values())
    T = int(SYSTEM_SPEC_V4["horizon_batches"])
    rng = np.random.default_rng(202604)

    best_val_score = float("inf")
    best_sd = copy.deepcopy(net.state_dict())
    history = []

    n_iters = 110
    eps_per_iter = 24  # 8 per budget tier
    for it in range(1, n_iters + 1):
        b_states, b_masks, b_acts, b_logps, b_advs, b_rets = [], [], [], [], [], []
        ep_costs, ep_viols = [], []
        for k in range(eps_per_iter):
            ep = train_eps[int(rng.integers(0, len(train_eps)))]
            b_max = budgets[k % 3]
            env = ThermalMaintEnvV4(op=op, noise_level=0.20)
            flt = MGDIP4DFilterV4(calibrated_cfg=pred_cfg)
            obs = env.reset(ep, budget_max=b_max)
            last_c4 = {"allow_rh_offline": False, "allow_lp_offline": False, "sensor_bias_detected": False, "unknown_flagged": False}
            s_l, m_l, a_l, lp_l, v_l, r_l, d_l = [], [], [], [], [], [], []
            c_tot = 0.0
            v_tot = 0
            done = False
            while not done and obs is not None:
                s_idx = int(obs["step"])
                rem_s = T - s_idx
                if obs["window"] is not None:
                    c4 = ftracer.sample_c4_info(obs, bool(ep.corrupt_windows[s_idx]), rng)
                    d_est, var_est = flt.update_with_observation(c4["d_obs"], c4["cov_obs"], obs["u_now_mw"])
                    last_c4 = c4
                else:
                    c4 = last_c4
                    d_est = flt.level.copy()
                    var_est = np.array([flt.P[p, 0, 0] for p in range(4)], dtype=np.float64)
                env_st = {
                    "outage_rem": int(obs["outage_rem"]), "consec_derate": int(obs["consec_derate"]),
                    "total_derate": int(obs["total_derate"]), "max_consec_derate": int(obs["max_consec_derate"]),
                    "max_cycle_derate": int(obs["max_cycle_derate"]),
                }
                if env_st["outage_rem"] == 0:
                    st_v = build_rl_state_v4(d_est, var_est, obs["u_plan_mw"], obs["budget_rem"], b_max, rem_s, env_st["consec_derate"], env_st["total_derate"], c4)
                    mask = net.action_mask_np(obs["budget_rem"], obs["u_now_mw"], c4, env_st)
                    with torch.no_grad():
                        lg, val = net(torch.as_tensor(st_v, dtype=torch.float32).unsqueeze(0))
                        lg = lg.squeeze(0)
                        lg[~torch.as_tensor(mask)] = -1e9
                        dist = Categorical(logits=lg)
                        a_idx = int(dist.sample().item())
                        lp = float(dist.log_prob(torch.tensor(a_idx)).item())
                        v_val = float(val.item())
                    rh_lv, lp_lv, der_i = PURE_PPO_ACTIONS[a_idx]
                    a_sen = 1 if (c4.get("sensor_bias_detected", False) and obs["budget_rem"] >= SENSOR_ACTIONS[1]["direct_cost"]) else 0
                    obs, info, done = env.step({"rh_level": rh_lv, "lp_level": lp_lv, "a_sen": a_sen, "derate_idx": der_i, "interlock_trip": False})
                    flt.propagate_after_step(int(info["completed_rh_level"]), int(info["completed_lp_level"]), float(info["active_hours"]), float(info["u_eff_mw"]))
                    step_c = float(info["econ_step_cost"])
                    pv = 1 if info["physical_violated"] else 0
                    c_tot += step_c
                    v_tot += pv
                    s_l.append(st_v); m_l.append(mask); a_l.append(a_idx); lp_l.append(lp); v_l.append(v_val)
                    # Fair safety-aware reward for Pure-PPO (which has no inner CVaR MILP)
                    r_l.append(-(step_c + 8.0 * pv) / 10.0)
                    d_l.append(float(done))
                else:
                    obs, info, done = env.step({"rh_level": 0, "lp_level": 0, "a_sen": 0, "derate_idx": 0, "interlock_trip": False})
                    flt.propagate_after_step(int(info["completed_rh_level"]), int(info["completed_lp_level"]), float(info["active_hours"]), float(info["u_eff_mw"]))
                    step_c = float(info["econ_step_cost"])
                    c_tot += step_c
                    if r_l:
                        r_l[-1] += -step_c / 10.0
                        if done:
                            d_l[-1] = 1.0
            adv, ret = compute_gae(np.asarray(r_l, np.float32), np.asarray(v_l, np.float32), np.asarray(d_l, np.float32))
            b_states.append(np.asarray(s_l, np.float32)); b_masks.append(np.asarray(m_l, bool))
            b_acts.append(np.asarray(a_l, np.int64)); b_logps.append(np.asarray(lp_l, np.float32))
            b_advs.append(adv); b_rets.append(ret)
            ep_costs.append(c_tot); ep_viols.append(100.0 * v_tot / T)

        S_t = torch.as_tensor(np.concatenate(b_states), dtype=torch.float32)
        M_t = torch.as_tensor(np.concatenate(b_masks), dtype=torch.bool)
        A_t = torch.as_tensor(np.concatenate(b_acts), dtype=torch.long)
        LP_old = torch.as_tensor(np.concatenate(b_logps), dtype=torch.float32)
        ADV = torch.as_tensor(np.concatenate(b_advs), dtype=torch.float32)
        RET = torch.as_tensor(np.concatenate(b_rets), dtype=torch.float32)
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-6)

        N = len(S_t)
        for _ in range(4):
            perm = torch.randperm(N)
            for st_i in range(0, N, 256):
                idx = perm[st_i : st_i + 256]
                lg, v_p = net(S_t[idx])
                lg = lg.masked_fill(~M_t[idx], -1e9)
                dist = Categorical(logits=lg)
                lp_new = dist.log_prob(A_t[idx])
                ratio = torch.exp(lp_new - LP_old[idx])
                surr1 = ratio * ADV[idx]
                surr2 = torch.clamp(ratio, 0.8, 1.2) * ADV[idx]
                loss = -torch.min(surr1, surr2).mean() + 0.5 * ((v_p - RET[idx]) ** 2).mean() - 0.015 * dist.entropy().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()

        if it % 22 == 0 or it == n_iters:
            sd_cpu = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            v_sc = []
            v_det = {}
            for t_name, b_val in SYSTEM_SPEC_V4["budget_tiers"].items():
                agg, _ = evaluate_policy_parallel(
                    val_eps, b_val, "Pure-PPO", pred_cfg, n_workers=n_workers, pure_ppo_state_dict=sd_cpu
                )
                v_det[t_name] = agg
                v_sc.append(agg["econ_cost_mean"] + 2.0 * agg["full_cycle_viol_rate_pct"])
            sc_avg = float(np.mean(v_sc))
            history.append({
                "iter": it, "train_cost": round(float(np.mean(ep_costs)), 2),
                "train_viol_pct": round(float(np.mean(ep_viols)), 2),
                "val_score": round(sc_avg, 2),
                "val_costs": {k: v["econ_cost_mean"] for k, v in v_det.items()},
                "val_viols": {k: v["in_service_viol_rate_pct"] for k, v in v_det.items()},
            })
            print(f"  [Pure-PPO iter {it:3d}] train_c={np.mean(ep_costs):.2f}, val_c={history[-1]['val_costs']}, val_in_svc_viol={history[-1]['val_viols']}", flush=True)
            if sc_avg < best_val_score:
                best_val_score = sc_avg
                best_sd = sd_cpu

    ckpt_p = writable_path(EXP_ROOT / "models/pure_ppo_best.pt")
    torch.save({"state_dict": best_sd, "history": history, "best_val_score": best_val_score}, ckpt_p)
    return {"checkpoint": str(ckpt_p), "best_val_score": round(best_val_score, 2), "history": history}


# ==============================================================================
# Step 3: Warm-Start & Train MG-RCMD (Full PPO-Coordinated MILP) on `train`
# ==============================================================================
def _warmstart_mg_rcmd_from_init(net: MGRCMDCoordinatorNetV4, init_params: dict[str, float]) -> None:
    """Behavior-clone Init-Terminal-Cost so PPO starts strictly at Init-Terminal-Cost performance!"""
    coord = InitTerminalCostCoordinatorV4(init_params)
    rng = np.random.default_rng(777)
    X_l, Y_l = [], []
    for _ in range(4000):
        d_h = rng.uniform(0.0, 0.85, size=4)
        var_h = rng.uniform(0.0004, 0.006, size=4)
        u_pl = rng.uniform(1.08, 1.21, size=6)
        b_max = float(rng.choice([9.5, 16.0, 26.0]))
        b_rem = float(rng.uniform(0.0, b_max))
        rem_s = int(rng.integers(1, 49))
        c4 = {"allow_rh_offline": bool(rng.random() < 0.7), "allow_lp_offline": bool(rng.random() < 0.7), "unknown_flagged": bool(rng.random() < 0.05)}
        st = build_rl_state_v4(d_h, var_h, u_pl, b_rem, b_max, rem_s, int(rng.integers(0, 3)), int(rng.integers(0, 11)), c4)
        tgt = coord.to_raw_target(d_h, b_rem, rem_s)
        X_l.append(st); Y_l.append(tgt)
    Xt = torch.as_tensor(np.asarray(X_l), dtype=torch.float32)
    Yt = torch.as_tensor(np.asarray(Y_l), dtype=torch.float32)
    opt = torch.optim.Adam(list(net.actor_body.parameters()) + list(net.actor_mean.parameters()), lr=3e-3)
    for _ in range(180):
        mu, _, _ = net(Xt)
        loss = ((mu - Yt) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        net.log_std.fill_(-0.90)


def train_mg_rcmd_ppo(
    train_eps: list[EpisodeSpecV4],
    val_eps: list[EpisodeSpecV4],
    pred_cfg: dict[str, Any],
    init_params: dict[str, float],
    seeds: tuple[int, ...] = (101, 202),
    n_iters: int = 24,
    eps_per_iter: int = 30,
    n_workers: int = 6,
) -> dict[str, Any]:
    print(f"\n[Stage 4.3] Training MG-RCMD (Full PPO-Coordinated MILP) across seeds={seeds}, iters={n_iters}, eps/iter={eps_per_iter}...", flush=True)
    budgets = list(SYSTEM_SPEC_V4["budget_tiers"].values())

    overall_best_val = float("inf")
    overall_best_sd = None
    overall_best_seed = None
    overall_best_val_det = None
    seed_logs = {}

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed * 17 + 3)

        net = MGRCMDCoordinatorNetV4()
        _warmstart_mg_rcmd_from_init(net, init_params)

        # Evaluate iter 0 (warm-start) strictly on REAL `val` pipeline!
        sd0 = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        val_det0 = {}
        for t_name, b_val in SYSTEM_SPEC_V4["budget_tiers"].items():
            agg, _ = evaluate_policy_parallel(val_eps, b_val, "MG-RCMD", pred_cfg, n_workers=n_workers, coord_spec={"rl_state_dict": sd0})
            val_det0[t_name] = agg
        val_avg0 = float(np.mean([v["econ_cost_mean"] for v in val_det0.values()]))
        print(f"  [Seed {seed} iter 00 (BC warm-start)] REAL val avg={val_avg0:.2f} (gen={val_det0['generous']['econ_cost_mean']:.2f}, mod={val_det0['moderate']['econ_cost_mean']:.2f}, tig={val_det0['tight']['econ_cost_mean']:.2f})", flush=True)

        best_seed_val = val_avg0
        best_seed_sd = sd0
        best_seed_det = val_det0
        hist = [{"iter": 0, "val_avg": round(val_avg0, 2), "val_costs": {k: v["econ_cost_mean"] for k, v in val_det0.items()}, "val_stby": {k: v["forced_standby_batches_mean"] for k, v in val_det0.items()}}]

        opt_actor = torch.optim.Adam(list(net.actor_body.parameters()) + list(net.actor_mean.parameters()) + [net.log_std], lr=2.5e-4)
        opt_critic = torch.optim.Adam(net.critic.parameters(), lr=8e-4)

        with cf.ProcessPoolExecutor(max_workers=n_workers) as ex:
            for it in range(1, n_iters + 1):
                t_it = time.perf_counter()
                sd_cur = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                # Stratified sampling across all 3 budget tiers (emphasizing moderate & tight where long-horizon coordination binds!)
                b_choices = [26.0] * (eps_per_iter // 5) + [16.0] * (2 * eps_per_iter // 5) + [9.5] * (eps_per_iter - 3 * (eps_per_iter // 5))
                tasks = []
                for k_e, b_val in enumerate(b_choices):
                    ep = train_eps[int(rng.integers(0, len(train_eps)))]
                    tasks.append((ep, b_val, pred_cfg, sd_cur, int(seed * 100000 + it * 1000 + k_e), False))

                trajs = list(ex.map(_ppo_milp_rollout_worker, tasks))
                S_l, A_l, LP_l, ADV_l, RET_l = [], [], [], [], []
                c_by_b = {26.0: [], 16.0: [], 9.5: []}
                stby_by_b = {26.0: [], 16.0: [], 9.5: []}
                for tr in trajs:
                    if len(tr["rewards"]) == 0:
                        continue
                    adv, ret = compute_gae(tr["rewards"], tr["values"], tr["dones"], gamma=0.99, lam=0.95)
                    S_l.append(tr["states"]); A_l.append(tr["actions"]); LP_l.append(tr["logps"])
                    ADV_l.append(adv); RET_l.append(ret)
                    c_by_b[tr["budget_max"]].append(tr["tot_cost"])
                    stby_by_b[tr["budget_max"]].append(tr["stby_batches"])

                S_t = torch.as_tensor(np.concatenate(S_l), dtype=torch.float32)
                A_t = torch.as_tensor(np.concatenate(A_l), dtype=torch.float32)
                LP_old = torch.as_tensor(np.concatenate(LP_l), dtype=torch.float32)
                ADV = torch.as_tensor(np.concatenate(ADV_l), dtype=torch.float32)
                RET = torch.as_tensor(np.concatenate(RET_l), dtype=torch.float32)
                ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-6)

                # Linear LR schedule
                lr_scale = max(0.15, 1.0 - 0.85 * (it / n_iters))
                for pg in opt_actor.param_groups:
                    pg["lr"] = 2.5e-4 * lr_scale
                for pg in opt_critic.param_groups:
                    pg["lr"] = 8e-4 * lr_scale

                N = len(S_t)
                for ep_u in range(5):
                    perm = torch.randperm(N)
                    kl_sum = 0.0
                    n_mb = 0
                    for st_i in range(0, N, 256):
                        idx = perm[st_i : st_i + 256]
                        mu, std, v_p = net(S_t[idx])
                        dist = Normal(mu, std)
                        lp_new = dist.log_prob(A_t[idx]).sum(dim=-1)
                        log_ratio = lp_new - LP_old[idx]
                        ratio = torch.exp(log_ratio)
                        approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                        kl_sum += approx_kl
                        n_mb += 1

                        surr1 = ratio * ADV[idx]
                        surr2 = torch.clamp(ratio, 0.82, 1.18) * ADV[idx]
                        pi_loss = -torch.min(surr1, surr2).mean() - 0.004 * dist.entropy().sum(dim=-1).mean()
                        v_loss = ((v_p - RET[idx]) ** 2).mean()

                        opt_actor.zero_grad()
                        pi_loss.backward()
                        nn.utils.clip_grad_norm_(list(net.actor_body.parameters()) + list(net.actor_mean.parameters()) + [net.log_std], 0.5)
                        opt_actor.step()

                        opt_critic.zero_grad()
                        v_loss.backward()
                        nn.utils.clip_grad_norm_(net.critic.parameters(), 0.5)
                        opt_critic.step()
                    if kl_sum / max(1, n_mb) > 0.03:
                        break

                tr_log = f"gen={np.mean(c_by_b[26.0]):.1f}, mod={np.mean(c_by_b[16.0]):.1f}, tig={np.mean(c_by_b[9.5]):.1f}"
                if it % 6 == 0 or it == n_iters:
                    sd_ev = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    v_det = {}
                    for t_name, b_val in SYSTEM_SPEC_V4["budget_tiers"].items():
                        agg, _ = evaluate_policy_parallel(val_eps, b_val, "MG-RCMD", pred_cfg, n_workers=n_workers, coord_spec={"rl_state_dict": sd_ev})
                        v_det[t_name] = agg
                    v_avg = float(np.mean([v["econ_cost_mean"] for v in v_det.values()]))
                    hist.append({
                        "iter": it,
                        "train_costs": {str(k): round(float(np.mean(v)), 2) for k, v in c_by_b.items()},
                        "val_avg": round(v_avg, 2),
                        "val_costs": {k: v["econ_cost_mean"] for k, v in v_det.items()},
                        "val_stby": {k: v["forced_standby_batches_mean"] for k, v in v_det.items()},
                        "val_viol": {k: v["in_service_viol_rate_pct"] for k, v in v_det.items()},
                    })
                    print(f"  [Seed {seed} iter {it:2d} | {time.perf_counter()-t_it:.1f}s] train({tr_log}) | REAL val avg={v_avg:.2f} {hist[-1]['val_costs']} stby={hist[-1]['val_stby']}", flush=True)
                    if v_avg < best_seed_val:
                        best_seed_val = v_avg
                        best_seed_sd = sd_ev
                        best_seed_det = v_det
                else:
                    print(f"  [Seed {seed} iter {it:2d} | {time.perf_counter()-t_it:.1f}s] train({tr_log})", flush=True)

        seed_logs[str(seed)] = {"best_val_avg": round(best_seed_val, 2), "history": hist}
        if best_seed_val < overall_best_val:
            overall_best_val = best_seed_val
            overall_best_sd = best_seed_sd
            overall_best_seed = seed
            overall_best_val_det = best_seed_det

    ckpt_p = writable_path(EXP_ROOT / "models/mg_rcmd_ppo_best.pt")
    torch.save({
        "state_dict": overall_best_sd,
        "best_seed": overall_best_seed,
        "best_val_avg": overall_best_val,
        "best_val_detail": overall_best_val_det,
        "seed_logs": seed_logs,
    }, ckpt_p)
    return {
        "checkpoint": str(ckpt_p),
        "best_seed": overall_best_seed,
        "best_val_avg": round(overall_best_val, 2),
        "best_val_detail": overall_best_val_det,
        "seed_logs": seed_logs,
    }


def main() -> None:
    t0 = time.perf_counter()
    pred_cfg = load_json(EXP_ROOT / "models/predictor_4d_frozen.json")
    train_eps = generate_episode_suite_v4("train")
    val_eps = generate_episode_suite_v4("val")

    # Baseline Static-RH-MILP on `val` with frozen calibrated 4D predictor (reference benchmark on val!)
    print("\n[Stage 4.0] Reference Static-RH-MILP on `val` (40 eps x 3 budgets, REAL Ch.2+Ch.4+frozen 4D predictor)...", flush=True)
    val_static = {}
    for t_name, b_val in SYSTEM_SPEC_V4["budget_tiers"].items():
        agg, _ = evaluate_policy_parallel(val_eps, b_val, "Static-RH-MILP", pred_cfg, n_workers=6)
        val_static[t_name] = agg
        print(f"  [val Static-RH-MILP | {t_name:8s}] cost={agg['econ_cost_mean']:.2f}, in_svc_viol={agg['in_service_viol_rate_pct']:.2f}%, stby={agg['forced_standby_batches_mean']:.2f}, deliv={agg['load_delivery_pct']:.2f}%", flush=True)

    init_out = fit_init_terminal_cost(train_eps, val_eps, pred_cfg, n_workers=6)
    pure_out = train_pure_ppo(train_eps, val_eps, pred_cfg, n_workers=6)
    mg_out = train_mg_rcmd_ppo(train_eps, val_eps, pred_cfg, init_out["params"], seeds=(101, 202), n_iters=24, eps_per_iter=30, n_workers=6)

    p_sum = save_json(EXP_ROOT / "results/stage4_training_and_val_selection.json", {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "val_static_rh_milp": val_static,
        "init_terminal_cost_fit": init_out,
        "pure_ppo_train": pure_out,
        "mg_rcmd_ppo_train": mg_out,
    })
    print(f"\n[DONE Stage 4 Training] Summary saved to: {p_sum} (elapsed {round(time.perf_counter()-t0, 1)} s)")


if __name__ == "__main__":
    main()
