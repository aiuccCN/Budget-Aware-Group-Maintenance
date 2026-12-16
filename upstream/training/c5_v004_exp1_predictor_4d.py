"""Stage 4 — Experiment 1 (v004): 4D Degradation Predictor Training, Independent Calibration,
Post-Repair Forecast Verification & Freezing.

Strict scientific protocol (Zero Test Leakage):
  1. Collects closed-loop trajectories (with realistic multi-load variations, coupled wear, sensor bias,
     block-dropout/spike corruption, and multi-batch equipment maintenance events) using the REAL Ch.2
     frozen K*=12 motif reconstructor and REAL Ch.4 raw-port online tracer across disjoint splits:
       - `train` (120 eps): empirical drift prior & tracer observation statistics
       - `val` (40 eps): per-direction hyperparameter selection (damping phi_p, trend process noise q_drf_p)
       - `cal_release` (40 eps): independent variance-scale calibration var_scale_hp[5, 4] & post_repair_var_mult[4]
  2. Freezes `models/predictor_4d_frozen.json` BEFORE touching test splits or RL training.
  3. Evaluates the frozen predictor independently on BOTH `test_aligned` (120 eps) and `test_v004_fresh` (120 eps):
       - Per-direction (4D) x per-horizon (h=1..5) RMSE, MAE, Gaussian CRPS, PICP95, W95
       - Dedicated post-repair verification comparing:
           (a) Full Reset + Re-Forecast (exact clipped-normal mean + equivalent-age drift + full 2x2 covariance jump)
           (b) Mean-Only Reset (resets mean/drift but omits recovery covariance inflation s_r^2*(d^2+P_dd))
           (c) No Post-Repair Reset (continues pre-repair forecast directly across repairs)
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
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

V004_DIR = Path(__file__).resolve().parent
if str(V004_DIR) not in sys.path:
    sys.path.insert(0, str(V004_DIR))

from guard_c5_v004 import EXP_ROOT, save_csv, save_json
from c5_v004_domain_and_physics import PHYS_DIRS, get_shared_operator_v4
from c5_v004_equipment_actions import SYSTEM_SPEC_V4
from c5_v004_env_and_inheritance import (
    Ch4AlignedOnlineTracer,
    EpisodeSpecV4,
    MGDIP4DFilterV4,
    ThermalMaintEnvV4,
    generate_episode_suite_v4,
)
from c5_v004_static_planner_milp import SimpleRuleCBMV4


def _gaussian_crps(y: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """Exact closed-form CRPS for Gaussian predictive distribution N(mu, sd^2)."""
    sd_c = np.maximum(sd, 1e-6)
    z = (y - mu) / sd_c
    # Standard normal PDF & CDF via vectorized math/erf approximation
    phi = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    Phi = 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))
    return sd_c * (z * (2.0 * Phi - 1.0) + 2.0 * phi - 1.0 / math.sqrt(math.pi))


# Worker-local cached operator & tracer for multiprocessing
_W_TRACER: Ch4AlignedOnlineTracer | None = None


def _get_worker_tracer() -> Ch4AlignedOnlineTracer:
    global _W_TRACER
    if _W_TRACER is None:
        _W_TRACER = Ch4AlignedOnlineTracer(get_shared_operator_v4())
    return _W_TRACER


def _collect_one_trajectory(args: tuple[EpisodeSpecV4, float]) -> dict[str, Any]:
    """Roll out one episode using diverse equipment CBM rules & REAL Ch.2+Ch.4 tracer to record exact traces."""
    ep, budget_max = args
    tracer = _get_worker_tracer()
    env = ThermalMaintEnvV4(op=tracer.op, noise_level=0.20)
    rule = SimpleRuleCBMV4(minor_thr=0.46, online_thr=0.30, derate_thr=0.56)
    flt_guide = MGDIP4DFilterV4()
    obs = env.reset(ep, budget_max=budget_max)

    steps_rec: list[dict[str, Any]] = []
    last_c4 = {"allow_rh_offline": False, "allow_lp_offline": False, "sensor_bias_detected": False, "unknown_flagged": False}
    done = False
    while not done and obs is not None:
        s = int(obs["step"])
        if obs["window"] is not None:
            c4 = tracer.analyze_window(obs["window"], recon_mode="motif", d_prior=(flt_guide.level if flt_guide.initialized else None))
            d_g, _ = flt_guide.update_with_observation(c4["d_obs"], c4["cov_obs"], obs["u_now_mw"])
            last_c4 = c4
            has_obs = True
            d_obs = c4["d_obs"].copy()
            cov_obs = c4["cov_obs"].copy()
            bias_det = bool(c4["sensor_bias_detected"])
            unk_det = bool(c4["unknown_flagged"])
        else:
            c4 = last_c4
            d_g = flt_guide.level.copy()
            has_obs = False
            d_obs = None
            cov_obs = None
            bias_det = False
            unk_det = False

        env_state = {
            "outage_rem": int(obs["outage_rem"]),
            "consec_derate": int(obs["consec_derate"]),
            "total_derate": int(obs["total_derate"]),
            "max_consec_derate": int(obs["max_consec_derate"]),
            "max_cycle_derate": int(obs["max_cycle_derate"]),
        }
        act = rule.act(d_g, obs["u_now_mw"], obs["budget_rem"], c4, env_state)
        # Periodically exercise L3 deep repair on ~25% of offline events so predictor sees L1/L2/L3 diversity!
        if (ep.seed + s) % 4 == 0:
            if act["lp_level"] == 2 and obs["budget_rem"] >= 14.0:
                act["lp_level"] = 3
            elif act["rh_level"] == 2 and obs["budget_rem"] >= 12.0:
                act["rh_level"] = 3

        d_true_before = obs["_truth"]["d_true"].copy()
        b_true = float(obs["_truth"]["b_tr_true"])
        hp_true = float(obs["_truth"]["d_hp_true"])
        corrupt = bool(ep.corrupt_windows[s])

        obs_next, info, done = env.step(act)
        flt_guide.propagate_after_step(
            int(info["completed_rh_level"]), int(info["completed_lp_level"]),
            float(info["active_hours"]), float(info["u_eff_mw"]),
        )
        steps_rec.append({
            "step": s,
            "u_now_mw": float(info["u_cmd_mw"]),
            "u_eff_mw": float(info["u_eff_mw"]),
            "u_plan_mw": obs["u_plan_mw"].copy(),
            "active_hours": float(info["active_hours"]),
            "has_obs": has_obs,
            "d_true_before": d_true_before,
            "d_true_after": info["d_after"].copy(),
            "d_obs": d_obs,
            "cov_obs": cov_obs,
            "completed_rh_level": int(info["completed_rh_level"]),
            "completed_lp_level": int(info["completed_lp_level"]),
            "b_true": b_true,
            "hp_true": hp_true,
            "bias_det": bias_det,
            "unk_det": unk_det,
            "corrupt": corrupt,
        })
        obs = obs_next

    return {"episode_id": ep.episode_id, "scenario_type": ep.scenario_type, "steps": steps_rec}


def collect_split_trajectories(split: str, n_workers: int = 6) -> list[dict[str, Any]]:
    eps = generate_episode_suite_v4(split)
    # Use generous budget 26.0 so trajectories include rich L1/L2/L3 & grouped post-repair transitions!
    tasks = [(ep, 26.0) for ep in eps]
    t0 = time.perf_counter()
    with cf.ProcessPoolExecutor(max_workers=n_workers) as ex:
        trajs = list(ex.map(_collect_one_trajectory, tasks))
    print(f"  [Collect {split:15s}] {len(trajs)} eps collected via REAL Ch.2+Ch.4 tracer in {time.perf_counter()-t0:.1f}s", flush=True)
    return trajs


def evaluate_filter_on_trajs(
    trajs: list[dict[str, Any]],
    cfg: dict[str, Any] | None,
    enable_post_repair_reset: bool = True,
    enable_cov_jump: bool = True,
) -> dict[str, Any]:
    """Evaluate multi-step forecast accuracy & calibration (normal wear + dedicated post-repair window)."""
    H = int(SYSTEM_SPEC_V4["planning_window_H"])
    # Collect errors by (h, p): normal (no maintenance between t and t+h) & post-repair (just completed repair at t!)
    all_err = [[[] for _ in range(4)] for _ in range(H)]
    all_sd = [[[] for _ in range(4)] for _ in range(H)]
    all_y = [[[] for _ in range(4)] for _ in range(H)]
    all_mu = [[[] for _ in range(4)] for _ in range(H)]

    pr_err = [[[] for _ in range(4)] for _ in range(H)]
    pr_sd = [[[] for _ in range(4)] for _ in range(H)]
    pr_y = [[[] for _ in range(4)] for _ in range(H)]
    pr_mu = [[[] for _ in range(4)] for _ in range(H)]

    for tr in trajs:
        steps = tr["steps"]
        T = len(steps)
        flt = MGDIP4DFilterV4(
            calibrated_cfg=cfg,
            enable_post_repair_reset=enable_post_repair_reset,
            enable_cov_jump=enable_cov_jump,
        )
        # Track for each dimension p whether a repair just completed at step t-1 (offline) or step t (online)
        just_repaired = np.zeros(4, dtype=bool)

        for t in range(T):
            st = steps[t]
            if st["has_obs"] and st["d_obs"] is not None:
                flt.update_with_observation(st["d_obs"], st["cov_obs"], st["u_now_mw"])

            # Issue open-loop H-step forecast ONLY when in service at start of step t (and not launching offline outage)
            if st["active_hours"] > 1e-6:
                # For online RH-L1 at start of step t, evaluate AFTER repair completes if testing post-repair
                mu_f, var_f = flt.predict_multi_step(st["u_plan_mw"], horizon_H=H)
                sd_f = np.sqrt(np.maximum(var_f, 1e-8))

                # Compare against actual future states t+h ONLY along un-intervened future segments
                # (so an unscheduled future repair at t+2 doesn't corrupt an open-loop no-action forecast!)
                for p in range(4):
                    intervened = False
                    for h in range(H):
                        tf = t + h
                        if tf >= T:
                            break
                        sf_step = steps[tf]
                        # Check if a maintenance action hit dimension p at step tf!
                        rh_c = sf_step["completed_rh_level"]
                        lp_c = sf_step["completed_lp_level"]
                        if sf_step["active_hours"] <= 1e-6:
                            intervened = True
                        if (rh_c == 1 and p == 0) or (rh_c >= 2 and p in (0, 1)) or (lp_c >= 2 and p in (2, 3)):
                            intervened = True
                        if intervened:
                            break
                        y_true = float(sf_step["d_true_after"][p])
                        m_hat = float(mu_f[h, p])
                        s_hat = float(sd_f[h, p])
                        all_err[h][p].append(y_true - m_hat)
                        all_sd[h][p].append(s_hat)
                        all_y[h][p].append(y_true)
                        all_mu[h][p].append(m_hat)
                        if just_repaired[p]:
                            pr_err[h][p].append(y_true - m_hat)
                            pr_sd[h][p].append(s_hat)
                            pr_y[h][p].append(y_true)
                            pr_mu[h][p].append(m_hat)

            # Propagate filter identically to environment
            flt.propagate_after_step(
                st["completed_rh_level"], st["completed_lp_level"],
                st["active_hours"], st["u_eff_mw"],
            )
            # Mark dimensions that just received a completed repair!
            just_repaired[:] = False
            if st["completed_rh_level"] == 1:
                just_repaired[0] = True
            elif st["completed_rh_level"] >= 2:
                just_repaired[0] = True
                just_repaired[1] = True
            if st["completed_lp_level"] >= 2:
                just_repaired[2] = True
                just_repaired[3] = True

    def _summarize(err_grid, sd_grid, y_grid, mu_grid) -> dict[str, Any]:
        per_hp = []
        tot_e, tot_s, tot_y, tot_m = [], [], [], []
        for h in range(H):
            for p in range(4):
                e = np.asarray(err_grid[h][p], dtype=np.float64)
                s = np.asarray(sd_grid[h][p], dtype=np.float64)
                y = np.asarray(y_grid[h][p], dtype=np.float64)
                m = np.asarray(mu_grid[h][p], dtype=np.float64)
                if len(e) == 0:
                    continue
                tot_e.append(e); tot_s.append(s); tot_y.append(y); tot_m.append(m)
                per_hp.append({
                    "h": h + 1,
                    "direction": PHYS_DIRS[p],
                    "n": int(len(e)),
                    "rmse": round(float(np.sqrt(np.mean(e * e))), 5),
                    "mae": round(float(np.mean(np.abs(e))), 5),
                    "crps": round(float(np.mean(_gaussian_crps(y, m, s))), 5),
                    "picp95_pct": round(100.0 * float(np.mean(np.abs(e) <= 1.959964 * s)), 2),
                    "w95": round(float(np.mean(2.0 * 1.959964 * s)), 5),
                })
        if not tot_e:
            return {"overall": {}, "per_hp": [], "per_horizon": [], "per_direction": []}
        E = np.concatenate(tot_e); S = np.concatenate(tot_s); Y = np.concatenate(tot_y); M = np.concatenate(tot_m)
        overall = {
            "n": int(len(E)),
            "rmse": round(float(np.sqrt(np.mean(E * E))), 5),
            "mae": round(float(np.mean(np.abs(E))), 5),
            "crps": round(float(np.mean(_gaussian_crps(Y, M, S))), 5),
            "picp95_pct": round(100.0 * float(np.mean(np.abs(E) <= 1.959964 * S)), 2),
            "w95": round(float(np.mean(2.0 * 1.959964 * S)), 5),
        }
        per_h = []
        for h in range(H):
            eh = np.concatenate([np.asarray(err_grid[h][p]) for p in range(4) if len(err_grid[h][p]) > 0])
            sh = np.concatenate([np.asarray(sd_grid[h][p]) for p in range(4) if len(sd_grid[h][p]) > 0])
            yh = np.concatenate([np.asarray(y_grid[h][p]) for p in range(4) if len(y_grid[h][p]) > 0])
            mh = np.concatenate([np.asarray(mu_grid[h][p]) for p in range(4) if len(mu_grid[h][p]) > 0])
            per_h.append({
                "h": h + 1, "n": int(len(eh)),
                "rmse": round(float(np.sqrt(np.mean(eh * eh))), 5),
                "mae": round(float(np.mean(np.abs(eh))), 5),
                "crps": round(float(np.mean(_gaussian_crps(yh, mh, sh))), 5),
                "picp95_pct": round(100.0 * float(np.mean(np.abs(eh) <= 1.959964 * sh)), 2),
                "w95": round(float(np.mean(2.0 * 1.959964 * sh)), 5),
            })
        per_d = []
        for p in range(4):
            ep = np.concatenate([np.asarray(err_grid[h][p]) for h in range(H) if len(err_grid[h][p]) > 0])
            sp = np.concatenate([np.asarray(sd_grid[h][p]) for h in range(H) if len(sd_grid[h][p]) > 0])
            yp = np.concatenate([np.asarray(y_grid[h][p]) for h in range(H) if len(y_grid[h][p]) > 0])
            mp = np.concatenate([np.asarray(mu_grid[h][p]) for h in range(H) if len(mu_grid[h][p]) > 0])
            per_d.append({
                "direction": PHYS_DIRS[p], "n": int(len(ep)),
                "rmse": round(float(np.sqrt(np.mean(ep * ep))), 5),
                "mae": round(float(np.mean(np.abs(ep))), 5),
                "crps": round(float(np.mean(_gaussian_crps(yp, mp, sp))), 5),
                "picp95_pct": round(100.0 * float(np.mean(np.abs(ep) <= 1.959964 * sp)), 2),
                "w95": round(float(np.mean(2.0 * 1.959964 * sp)), 5),
            })
        return {
            "overall": overall,
            "per_horizon": per_h,
            "per_direction": per_d,
            "per_hp": per_hp,
            "_raw_err": err_grid,
            "_raw_sd": sd_grid,
        }

    return {
        "all_in_service": _summarize(all_err, all_sd, all_y, all_mu),
        "post_repair_only": _summarize(pr_err, pr_sd, pr_y, pr_mu),
    }


def extract_empirical_tracer_stats(trajs: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize REAL Ch.2+Ch.4 tracer observation errors on `train` (for transparent reporting & fast RL rollouts)."""
    err_norm, err_corr, err_hp = [], [], []
    cov_diag_norm, cov_diag_corr = [], []
    bias_tp = bias_fn = bias_fp = bias_tn = 0
    unk_tp = unk_fn = unk_fp = unk_tn = 0
    for tr in trajs:
        for st in tr["steps"]:
            if not st["has_obs"] or st["d_obs"] is None:
                continue
            de = st["d_obs"] - st["d_true_before"]
            cd = np.diag(st["cov_obs"])
            if st["hp_true"] >= 0.15:
                err_hp.append(de)
                if st["unk_det"]:
                    unk_tp += 1
                else:
                    unk_fn += 1
            else:
                if st["unk_det"]:
                    unk_fp += 1
                else:
                    unk_tn += 1
                if st["corrupt"]:
                    err_corr.append(de)
                    cov_diag_corr.append(cd)
                else:
                    err_norm.append(de)
                    cov_diag_norm.append(cd)
            if abs(st["b_true"]) >= 1.5:
                if st["bias_det"]:
                    bias_tp += 1
                else:
                    bias_fn += 1
            else:
                if st["bias_det"]:
                    bias_fp += 1
                else:
                    bias_tn += 1

    en = np.asarray(err_norm, dtype=np.float64)
    ec = np.asarray(err_corr, dtype=np.float64)
    return {
        "normal_obs_std_4d": [round(float(x), 5) for x in np.std(en, axis=0)],
        "corrupt_obs_std_4d": [round(float(x), 5) for x in np.std(ec, axis=0)] if len(ec) else [0.02]*4,
        "normal_cov_diag_med_4d": [round(float(x), 6) for x in np.median(cov_diag_norm, axis=0)],
        "corrupt_cov_diag_med_4d": [round(float(x), 6) for x in np.median(cov_diag_corr, axis=0)] if len(cov_diag_corr) else [0.002]*4,
        "bias_tpr": round(bias_tp / max(1, bias_tp + bias_fn), 4),
        "bias_fpr": round(bias_fp / max(1, bias_fp + bias_tn), 4),
        "unknown_hp_tpr": round(unk_tp / max(1, unk_tp + unk_fn), 4),
        "unknown_hp_fpr": round(unk_fp / max(1, unk_fp + unk_tn), 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 80)
    print("Stage 4 — Experiment 1: 4D Predictor Training, Calibration, Post-Repair Audit & Freezing")
    print("=" * 80)

    trajs_train = collect_split_trajectories("train", n_workers=6)
    trajs_val = collect_split_trajectories("val", n_workers=6)
    trajs_cal = collect_split_trajectories("cal_release", n_workers=6)

    # 1. Empirical drift prior from `train` (no test leakage!)
    drift_samples = [[] for _ in range(4)]
    for tr in trajs_train:
        for st in tr["steps"]:
            if st["active_hours"] > 1e-6 and st["completed_rh_level"] == 0 and st["completed_lp_level"] == 0:
                inc = st["d_true_after"] - st["d_true_before"]
                for p in range(4):
                    if inc[p] > 0:
                        drift_samples[p].append(float(inc[p]))
    drift_prior_4d = [round(float(np.mean(drift_samples[p])), 5) for p in range(4)]
    print(f"  [Train] Empirical drift prior 4D: {drift_prior_4d}", flush=True)

    tracer_stats = extract_empirical_tracer_stats(trajs_train)
    print(f"  [Train] Empirical Ch.2+Ch.4 tracer stats: {tracer_stats}", flush=True)

    # 2. Per-direction hyperparameter selection on `val` (grid search over phi & q_drf)
    base_ql = float(SYSTEM_SPEC_V4["process_noise_std"]) ** 2 + 1.5e-5
    best_phi = [0.92] * 4
    best_qdrf = [3.0e-6] * 4
    best_score_p = [float("inf")] * 4

    cand_phis = (0.88, 0.92, 0.96, 0.985)
    cand_qdrfs = (2.0e-6, 6.0e-6, 1.5e-5, 3.0e-5)
    print("  [Val] Grid-searching (phi, q_drf) on 40 validation episodes...", flush=True)
    for phi_c in cand_phis:
        for qd_c in cand_qdrfs:
            cfg_try = {
                "phi_4d": [phi_c] * 4,
                "drift_prior_4d": drift_prior_4d,
                "q_lvl_4d": [base_ql] * 4,
                "q_drf_4d": [qd_c] * 4,
                "var_scale_hp": np.ones((5, 4)).tolist(),
                "post_repair_var_mult": [1.0, 1.0, 1.0, 1.0],
            }
            ev = evaluate_filter_on_trajs(trajs_val, cfg_try)
            for row_d in ev["all_in_service"]["per_direction"]:
                p_idx = PHYS_DIRS.index(row_d["direction"])
                # Joint accuracy + probabilistic score (RMSE + CRPS)
                sc = float(row_d["rmse"] + row_d["crps"])
                if sc < best_score_p[p_idx]:
                    best_score_p[p_idx] = sc
                    best_phi[p_idx] = phi_c
                    best_qdrf[p_idx] = qd_c

    print(f"  [Val] Selected phi_4d={best_phi}, q_drf_4d={best_qdrf}", flush=True)

    # 3. Independent uncertainty calibration on `cal_release` (40 eps)
    cfg_uncal = {
        "phi_4d": best_phi,
        "drift_prior_4d": drift_prior_4d,
        "q_lvl_4d": [base_ql] * 4,
        "q_drf_4d": best_qdrf,
        "var_scale_hp": np.ones((5, 4)).tolist(),
        "post_repair_var_mult": [1.0, 1.0, 1.0, 1.0],
    }
    ev_cal_raw = evaluate_filter_on_trajs(trajs_cal, cfg_uncal)
    raw_e = ev_cal_raw["all_in_service"]["_raw_err"]
    raw_s = ev_cal_raw["all_in_service"]["_raw_sd"]
    var_scale_hp = np.ones((5, 4), dtype=np.float64)
    for h in range(5):
        for p in range(4):
            e_hp = np.asarray(raw_e[h][p], dtype=np.float64)
            s_hp = np.asarray(raw_s[h][p], dtype=np.float64)
            if len(e_hp) >= 20:
                z_abs = np.abs(e_hp) / np.maximum(s_hp, 1e-6)
                q95 = float(np.quantile(z_abs, 0.95))
                # Variance scale so 95% empirical quantile maps cleanly to 1.96 standard normal
                var_scale_hp[h, p] = float(np.clip((q95 / 1.959964) ** 2, 0.35, 6.0))

    # Calibrate post-repair variance multiplier on `cal_release` post-repair windows
    cfg_mid = dict(cfg_uncal, var_scale_hp=np.round(var_scale_hp, 4).tolist())
    ev_cal_pr = evaluate_filter_on_trajs(trajs_cal, cfg_mid)
    pr_e_raw = ev_cal_pr["post_repair_only"]["_raw_err"]
    pr_s_raw = ev_cal_pr["post_repair_only"]["_raw_sd"]
    post_repair_mult = np.ones(4, dtype=np.float64)
    for p in range(4):
        ep_all = np.concatenate([np.asarray(pr_e_raw[h][p]) for h in range(5) if len(pr_e_raw[h][p]) > 0])
        sp_all = np.concatenate([np.asarray(pr_s_raw[h][p]) for h in range(5) if len(pr_s_raw[h][p]) > 0])
        if len(ep_all) >= 15:
            z_pr = np.abs(ep_all) / np.maximum(sp_all, 1e-6)
            q95_pr = float(np.quantile(z_pr, 0.95))
            post_repair_mult[p] = float(np.clip((q95_pr / 1.959964) ** 2, 0.70, 3.0))

    frozen_cfg = {
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "calibration_splits": ["train (120 eps)", "val (40 eps)", "cal_release (40 eps)"],
        "phi_4d": best_phi,
        "drift_prior_4d": drift_prior_4d,
        "q_lvl_4d": [round(base_ql, 8)] * 4,
        "q_drf_4d": best_qdrf,
        "var_scale_hp": np.round(var_scale_hp, 4).tolist(),
        "post_repair_var_mult": np.round(post_repair_mult, 4).tolist(),
        "empirical_tracer_stats_train": tracer_stats,
    }
    p_frozen = save_json(EXP_ROOT / "models/predictor_4d_frozen.json", frozen_cfg)
    print(f"  [FROZEN] Saved calibrated 4D predictor to: {p_frozen}", flush=True)
    print(f"  var_scale_hp=\n{np.round(var_scale_hp, 3)}\n  post_repair_var_mult={np.round(post_repair_mult, 3)}", flush=True)

    # 4. Final Independent Evaluation on BOTH `test_aligned` (120 eps) AND `test_v004_fresh` (120 eps)!
    trajs_ta = collect_split_trajectories("test_aligned", n_workers=6)
    trajs_tf = collect_split_trajectories("test_v004_fresh", n_workers=6)

    def _strip_raw(d: dict[str, Any]) -> dict[str, Any]:
        return {
            k: {sk: sv for sk, sv in v.items() if not sk.startswith("_")}
            for k, v in d.items()
        }

    eval_out: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []
    for sp_name, trajs_sp in (("cal_release", trajs_cal), ("test_aligned", trajs_ta), ("test_v004_fresh", trajs_tf)):
        ev_full = _strip_raw(evaluate_filter_on_trajs(trajs_sp, frozen_cfg, True, True))
        ev_mean_only = _strip_raw(evaluate_filter_on_trajs(trajs_sp, frozen_cfg, True, False))
        ev_no_reset = _strip_raw(evaluate_filter_on_trajs(trajs_sp, frozen_cfg, False, False))
        eval_out[sp_name] = {
            "full_reset_calibrated": ev_full,
            "mean_only_reset_no_cov_jump": ev_mean_only,
            "no_post_repair_reset": ev_no_reset,
        }
        print(f"\n  === Split: {sp_name} ===", flush=True)
        print("    All in-service (Full Calibrated):   ", ev_full["all_in_service"]["overall"])
        print("    Post-repair (Full Reset+CovJump):   ", ev_full["post_repair_only"]["overall"])
        print("    Post-repair (Mean-Only No CovJump): ", ev_mean_only["post_repair_only"]["overall"])
        print("    Post-repair (No Reset Pre-Repair):  ", ev_no_reset["post_repair_only"]["overall"])

        for r in ev_full["all_in_service"]["per_hp"]:
            csv_rows.append({"split": sp_name, "subset": "all_in_service", **r})
        for r in ev_full["post_repair_only"]["per_hp"]:
            csv_rows.append({"split": sp_name, "subset": "post_repair_only", **r})

    save_csv(EXP_ROOT / "results/exp1_predictor_4d_per_hp.csv", csv_rows)
    p_rep = save_json(EXP_ROOT / "results/exp1_predictor_4d_report.json", {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "frozen_predictor_config": frozen_cfg,
        "evaluation": eval_out,
    })
    print(f"\n[DONE Exp 1] Report saved to: {p_rep} (elapsed {round(time.perf_counter()-t0, 1)} s)")


if __name__ == "__main__":
    main()
