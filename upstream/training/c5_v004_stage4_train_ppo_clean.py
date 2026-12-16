"""Stage 4.2 & 4.3 Clean PPO Training (v004):
Reuses frozen 4D predictor (`models/predictor_4d_frozen.json`) and already-fitted non-RL
`Init-Terminal-Cost` (`models/init_terminal_cost_frozen.json`), and trains:
  1) `Pure-PPO` with cosine LR + KL early-stopping (prevents post-iter-44 policy collapse).
  2) `MG-RCMD (Full PPO-Coordinated MILP)` with:
       - Un-saturated BC warm-start from `Init-Terminal-Cost` (active sigmoid gradients)
       - Dedicated Critic value-function pre-training on `train` BEFORE actor updates
       - Per-budget-tier GAE advantage normalization (prevents tight-vs-generous scale interference)
       - Larger active exploration (log_std = -0.35 -> std ~ 0.70) + cosine LR + KL guardrail
       - Strict validation checkpoint selection on REAL Ch.2+Ch.4+MILP `val` (40 eps x 3 budgets)

ZERO environment changes, ZERO test-set access (`test_aligned`, `test_v004_fresh` untouched)!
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
from c5_v004_metrics_and_baselines import (
    PURE_PPO_ACTIONS,
    FastCalibratedTracerV4,
    MGRCMDCoordinatorNetV4,
    PurePPOActorCriticV4,
    build_rl_state_v4,
    evaluate_policy_parallel,
)
from c5_v004_stage4_train_coordinators import (
    _ppo_milp_rollout_worker,
    _warmstart_mg_rcmd_from_init,
    compute_gae,
)


def train_pure_ppo_clean(train_eps: list[EpisodeSpecV4], val_eps: list[EpisodeSpecV4], pred_cfg: dict[str, Any], n_workers: int = 6) -> dict[str, Any]:
    print("\n[Stage 4.2-clean] Training Pure-PPO with KL early-stopping & cosine LR on `train`...", flush=True)
    torch.manual_seed(2026)
    np.random.seed(2026)
    op = get_shared_operator_v4()
    ftracer = FastCalibratedTracerV4(pred_cfg["empirical_tracer_stats_train"])
    net = PurePPOActorCriticV4()
    opt = torch.optim.Adam(net.parameters(), lr=5e-4)

    budgets = list(SYSTEM_SPEC_V4["budget_tiers"].values())
    T = int(SYSTEM_SPEC_V4["horizon_batches"])
    rng = np.random.default_rng(202604)

    best_val_score = float("inf")
    best_sd = copy.deepcopy(net.state_dict())
    best_val_det: dict[str, Any] = {}
    history = []

    n_iters = 100
    eps_per_iter = 24
    for it in range(1, n_iters + 1):
        b_states, b_masks, b_acts, b_logps, b_advs, b_rets, b_buds = [], [], [], [], [], [], []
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
                    r_l.append(-(step_c + 12.0 * pv) / 10.0)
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
            b_advs.append(adv); b_rets.append(ret); b_buds.append(np.full(len(adv), b_max, np.float32))
            ep_costs.append(c_tot); ep_viols.append(100.0 * v_tot / T)

        S_t = torch.as_tensor(np.concatenate(b_states), dtype=torch.float32)
        M_t = torch.as_tensor(np.concatenate(b_masks), dtype=torch.bool)
        A_t = torch.as_tensor(np.concatenate(b_acts), dtype=torch.long)
        LP_old = torch.as_tensor(np.concatenate(b_logps), dtype=torch.float32)
        ADV_np = np.concatenate(b_advs)
        BUD_np = np.concatenate(b_buds)
        for bv in budgets:
            idx_b = np.abs(BUD_np - bv) < 0.1
            if np.sum(idx_b) > 5:
                ADV_np[idx_b] = (ADV_np[idx_b] - ADV_np[idx_b].mean()) / (ADV_np[idx_b].std() + 1e-6)
        ADV = torch.as_tensor(ADV_np, dtype=torch.float32)
        RET = torch.as_tensor(np.concatenate(b_rets), dtype=torch.float32)

        lr_now = 5e-4 * max(0.10, 0.5 * (1.0 + np.cos(np.pi * it / n_iters)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        N = len(S_t)
        for _ in range(4):
            perm = torch.randperm(N)
            kl_s, nb = 0.0, 0
            for st_i in range(0, N, 256):
                idx = perm[st_i : st_i + 256]
                lg, v_p = net(S_t[idx])
                lg = lg.masked_fill(~M_t[idx], -1e9)
                dist = Categorical(logits=lg)
                lp_new = dist.log_prob(A_t[idx])
                log_r = lp_new - LP_old[idx]
                ratio = torch.exp(log_r)
                kl_s += float(((ratio - 1.0) - log_r).mean().item())
                nb += 1
                surr1 = ratio * ADV[idx]
                surr2 = torch.clamp(ratio, 0.85, 1.15) * ADV[idx]
                loss = -torch.min(surr1, surr2).mean() + 0.5 * ((v_p - RET[idx]) ** 2).mean() - 0.01 * dist.entropy().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
            if kl_s / max(1, nb) > 0.02:
                break

        if it % 20 == 0 or it == n_iters:
            sd_cpu = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            v_sc, v_det = [], {}
            for t_name, b_val in SYSTEM_SPEC_V4["budget_tiers"].items():
                agg, _ = evaluate_policy_parallel(val_eps, b_val, "Pure-PPO", pred_cfg, n_workers=n_workers, pure_ppo_state_dict=sd_cpu)
                v_det[t_name] = agg
                v_sc.append(agg["econ_cost_mean"] + 2.5 * agg["in_service_viol_rate_pct"])
            sc_avg = float(np.mean(v_sc))
            history.append({
                "iter": it, "train_cost": round(float(np.mean(ep_costs)), 2),
                "val_score": round(sc_avg, 2),
                "val_costs": {k: v["econ_cost_mean"] for k, v in v_det.items()},
                "val_viols": {k: v["in_service_viol_rate_pct"] for k, v in v_det.items()},
            })
            print(f"  [Pure-PPO iter {it:3d}] train_c={np.mean(ep_costs):.2f}, val_c={history[-1]['val_costs']}, val_in_viol={history[-1]['val_viols']}", flush=True)
            if sc_avg < best_val_score:
                best_val_score = sc_avg
                best_sd = sd_cpu
                best_val_det = v_det

    ckpt_p = writable_path(EXP_ROOT / "models/pure_ppo_best.pt")
    torch.save({"state_dict": best_sd, "history": history, "best_val_score": best_val_score, "best_val_detail": best_val_det}, ckpt_p)
    return {"checkpoint": str(ckpt_p), "best_val_score": round(best_val_score, 2), "best_val_detail": best_val_det, "history": history}


def train_mg_rcmd_ppo_clean(
    train_eps: list[EpisodeSpecV4],
    val_eps: list[EpisodeSpecV4],
    pred_cfg: dict[str, Any],
    init_params: dict[str, float],
    seeds: tuple[int, ...] = (101, 202),
    n_iters: int = 30,
    eps_per_iter: int = 36,
    n_workers: int = 6,
) -> dict[str, Any]:
    print(f"\n[Stage 4.3-clean] Training MG-RCMD (PPO) with Critic Pre-Train + Per-Budget GAE + Active Exploration...", flush=True)
    budgets = list(SYSTEM_SPEC_V4["budget_tiers"].values())

    overall_best_val = float("inf")
    overall_best_sd = None
    overall_best_seed = None
    overall_best_val_det = None
    seed_logs = {}

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed * 29 + 11)

        net = MGRCMDCoordinatorNetV4()
        _warmstart_mg_rcmd_from_init(net, init_params)
        with torch.no_grad():
            # Active exploration in logit space (std ~ 0.70) so PPO explores distinct MILP plans!
            net.log_std.fill_(-0.35)

        opt_critic = torch.optim.Adam(net.critic.parameters(), lr=1.5e-3)
        opt_actor = torch.optim.Adam(list(net.actor_body.parameters()) + list(net.actor_mean.parameters()) + [net.log_std], lr=6.0e-4)

        with cf.ProcessPoolExecutor(max_workers=n_workers) as ex:
            # Phase A: Critic Pre-Training (60 train episodes across all 3 budgets with frozen warm-start actor!)
            sd_pre = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            pre_tasks = []
            for k_e in range(60):
                ep = train_eps[int(rng.integers(0, len(train_eps)))]
                b_val = budgets[k_e % 3]
                pre_tasks.append((ep, b_val, pred_cfg, sd_pre, int(seed * 9999 + k_e), False))
            pre_trajs = list(ex.map(_ppo_milp_rollout_worker, pre_tasks))
            S_pre_l, R_pre_l = [], []
            for tr in pre_trajs:
                if len(tr["rewards"]) == 0:
                    continue
                # Exact discounted Monte Carlo returns for clean critic warm-start
                G = np.zeros(len(tr["rewards"]), dtype=np.float32)
                g_acc = 0.0
                for t_i in reversed(range(len(tr["rewards"]))):
                    g_acc = float(tr["rewards"][t_i]) + 0.99 * g_acc
                    G[t_i] = g_acc
                S_pre_l.append(tr["states"]); R_pre_l.append(G)
            Sp = torch.as_tensor(np.concatenate(S_pre_l), dtype=torch.float32)
            Rp = torch.as_tensor(np.concatenate(R_pre_l), dtype=torch.float32)
            for _ in range(80):
                _, _, vp = net(Sp)
                loss_c = ((vp - Rp) ** 2).mean()
                opt_critic.zero_grad()
                loss_c.backward()
                opt_critic.step()
            print(f"  [Seed {seed}] Critic pre-train MSE={float(loss_c.item()):.3f} on {len(Sp)} transitions", flush=True)

            # Evaluate iter 0 (warm-start) strictly on REAL `val` pipeline
            sd0 = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            val_det0 = {}
            for t_name, b_val in SYSTEM_SPEC_V4["budget_tiers"].items():
                agg, _ = evaluate_policy_parallel(val_eps, b_val, "MG-RCMD", pred_cfg, n_workers=n_workers, coord_spec={"rl_state_dict": sd0})
                val_det0[t_name] = agg
            val_avg0 = float(np.mean([v["econ_cost_mean"] for v in val_det0.values()]))
            print(f"  [Seed {seed} iter 00] REAL val avg={val_avg0:.2f} { {k: v['econ_cost_mean'] for k, v in val_det0.items()} }", flush=True)

            best_seed_val = val_avg0
            best_seed_sd = sd0
            best_seed_det = val_det0
            hist = [{"iter": 0, "val_avg": round(val_avg0, 2), "val_costs": {k: v["econ_cost_mean"] for k, v in val_det0.items()}, "val_stby": {k: v["forced_standby_batches_mean"] for k, v in val_det0.items()}}]

            # Phase B: Multi-Budget PPO with Per-Budget GAE Normalization
            for it in range(1, n_iters + 1):
                t_it = time.perf_counter()
                sd_cur = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                # 12 episodes per budget tier = 36 episodes per iter
                b_choices = [26.0] * 12 + [16.0] * 12 + [9.5] * 12
                tasks = []
                for k_e, b_val in enumerate(b_choices):
                    ep = train_eps[int(rng.integers(0, len(train_eps)))]
                    tasks.append((ep, b_val, pred_cfg, sd_cur, int(seed * 100000 + it * 1000 + k_e), False))

                trajs = list(ex.map(_ppo_milp_rollout_worker, tasks))
                S_l, A_l, LP_l, ADV_l, RET_l, BUD_l = [], [], [], [], [], []
                c_by_b = {26.0: [], 16.0: [], 9.5: []}
                for tr in trajs:
                    if len(tr["rewards"]) == 0:
                        continue
                    adv, ret = compute_gae(tr["rewards"], tr["values"], tr["dones"], gamma=0.99, lam=0.95)
                    S_l.append(tr["states"]); A_l.append(tr["actions"]); LP_l.append(tr["logps"])
                    ADV_l.append(adv); RET_l.append(ret); BUD_l.append(np.full(len(adv), tr["budget_max"], np.float32))
                    c_by_b[tr["budget_max"]].append(tr["tot_cost"])

                S_t = torch.as_tensor(np.concatenate(S_l), dtype=torch.float32)
                A_t = torch.as_tensor(np.concatenate(A_l), dtype=torch.float32)
                LP_old = torch.as_tensor(np.concatenate(LP_l), dtype=torch.float32)
                ADV_np = np.concatenate(ADV_l)
                BUD_np = np.concatenate(BUD_l)
                # Per-budget-tier advantage normalization (eliminates tight-vs-generous scale interference!)
                for bv in budgets:
                    idx_b = np.abs(BUD_np - bv) < 0.1
                    if np.sum(idx_b) > 5:
                        ADV_np[idx_b] = (ADV_np[idx_b] - ADV_np[idx_b].mean()) / (ADV_np[idx_b].std() + 1e-6)
                ADV = torch.as_tensor(ADV_np, dtype=torch.float32)
                RET = torch.as_tensor(np.concatenate(RET_l), dtype=torch.float32)

                lr_scale = max(0.15, 0.5 * (1.0 + np.cos(np.pi * it / n_iters)))
                for pg in opt_actor.param_groups:
                    pg["lr"] = 6.0e-4 * lr_scale
                for pg in opt_critic.param_groups:
                    pg["lr"] = 1.2e-3 * lr_scale

                N = len(S_t)
                for _ in range(6):
                    perm = torch.randperm(N)
                    kl_sum, n_mb = 0.0, 0
                    for st_i in range(0, N, 256):
                        idx = perm[st_i : st_i + 256]
                        mu, std, v_p = net(S_t[idx])
                        dist = Normal(mu, std)
                        lp_new = dist.log_prob(A_t[idx]).sum(dim=-1)
                        log_ratio = lp_new - LP_old[idx]
                        ratio = torch.exp(log_ratio)
                        kl_sum += float(((ratio - 1.0) - log_ratio).mean().item())
                        n_mb += 1
                        surr1 = ratio * ADV[idx]
                        surr2 = torch.clamp(ratio, 0.80, 1.20) * ADV[idx]
                        pi_loss = -torch.min(surr1, surr2).mean() - 0.005 * dist.entropy().sum(dim=-1).mean()
                        v_loss = ((v_p - RET[idx]) ** 2).mean()

                        opt_actor.zero_grad()
                        pi_loss.backward()
                        nn.utils.clip_grad_norm_(list(net.actor_body.parameters()) + list(net.actor_mean.parameters()) + [net.log_std], 0.5)
                        opt_actor.step()

                        opt_critic.zero_grad()
                        v_loss.backward()
                        nn.utils.clip_grad_norm_(net.critic.parameters(), 0.5)
                        opt_critic.step()
                    if kl_sum / max(1, n_mb) > 0.035:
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
    init_cfg = load_json(EXP_ROOT / "models/init_terminal_cost_frozen.json")
    prev_sum = load_json(EXP_ROOT / "results/stage4_training_and_val_selection.json")
    train_eps = generate_episode_suite_v4("train")
    val_eps = generate_episode_suite_v4("val")

    pure_out = train_pure_ppo_clean(train_eps, val_eps, pred_cfg, n_workers=6)
    mg_out = train_mg_rcmd_ppo_clean(train_eps, val_eps, pred_cfg, init_cfg["params"], seeds=(101, 202), n_iters=30, eps_per_iter=36, n_workers=6)

    prev_sum["updated_at"] = datetime.now().isoformat(timespec="seconds")
    prev_sum["clean_ppo_elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    prev_sum["pure_ppo_train"] = pure_out
    prev_sum["mg_rcmd_ppo_train"] = mg_out
    p_sum = save_json(EXP_ROOT / "results/stage4_training_and_val_selection.json", prev_sum)
    print(f"\n[DONE Clean PPO Training] Updated summary: {p_sum} (elapsed {round(time.perf_counter()-t0, 1)} s)")


if __name__ == "__main__":
    main()
