"""Step 1 (v014 C4): Train Cross-Condition Physics-Constrained Neural Propagation Operator
strictly on 101..103 (6 training banks, 690 native forward trajectories; zero scenario fault labels),
select hyperparameters & onset grid strictly on 201..203 (6 validation banks + 528 validation cases),
and calibrate R1 confirmation policies strictly on 101..103 (train) + 201..203 (validation healthy).

STRICT ZERO-LEAKAGE ENFORCEMENT:
  - Zero access to bank_*_301..310*, bank_*_501..510*, test labels, or published_v011_pack.npz.
  - All writes checked via v014_common.guard.assert_v014_writable / save_json.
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

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
V014_ROOT = HERE.parent
V6 = _sp.CODE / "relations"
V7 = _sp.local("observations")
V9 = _sp.local("penalties")
V11C4 = _sp.CODE / "fit"

for p in (V014_ROOT, HERE, V11C4, V6):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from v014_common.guard import assert_v014_writable, save_json, snapshot_hashes, verify_hashes  # noqa: E402
from c34.full_protocol import load_config  # noqa: E402
import c4v011_fit as Fit  # noqa: E402
import c4v011_condB2 as B2  # noqa: E402
import c4v011_relations_151 as R151  # noqa: E402
from c4v011_confirm import load_meta_dedup, calibrate_policy, decide, score, summarize  # noqa: E402
import c4v014_operator as Op  # noqa: E402

DEVICE = Op.DEVICE
SEEDS = (17, 29, 43)
TRAIN_KEYS = [("constant", 101), ("constant", 102), ("constant", 103), ("variable", 101), ("variable", 102), ("variable", 103)]
VAL_KEYS = [("constant", 201), ("constant", 202), ("constant", 203), ("variable", 201), ("variable", 202), ("variable", 203)]
N_WORKERS = 6

# Worker globals for fast parallel dev localization
_W_PROJ = None
_W_ROLES = None
_W_CFG = None
_W_GATES151 = None


def _init_dev_worker(gates_151):
    global _W_PROJ, _W_ROLES, _W_CFG, _W_GATES151
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _W_PROJ = Fit.build_projectors()
    _W_ROLES = Fit.blocked_row_roles(Op.T_151)
    _W_CFG = dict(load_config(_sp.local("relations") / "configs" / "c4_final_v006.json"))
    _W_CFG["monitor_mode"] = "observable_zp"
    _W_CFG["relation_window_s"] = 1000.0
    _W_GATES151 = gates_151


def _dev_inv_worker(task):
    (mp, u1, y10, vm10, ex7, ex7m, dp2, dp2m, sc10, fam, nf, rel_pen_clean, cond, bank_kind, bank_payload, ons_grid) = task
    fr, sr, cr = _W_ROLES
    design = _W_PROJ["design_motif_by_fam"][fam]
    bsp = _W_PROJ["B_spline_1d"]

    if bank_kind == "bt":
        b_obj = Op.CardinalBranchTrunkBank(bank_payload["y0"], bank_payload["B1"], bank_payload["B2"], ons_grid)
        is_bt = True
    elif bank_kind == "native":
        b_obj = Fit.FastCollocationBank151(Path(bank_payload["npz_path"]))
        is_bt = False
    elif bank_kind == "nearest":
        ref_fb = Fit.FastCollocationBank151(Path(bank_payload["ref_npz_path"]))
        b_obj = Op.NearestTransferBank(bank_payload["y0"], ref_fb, bank_payload["nearest_key"])
        is_bt = False
    else:
        raise ValueError(bank_kind)

    if cond == "cond_A_complete":
        rec = Fit.reconstruct_v011("motif", y10, vm10, fr, sc10, design, b_obj.healthy_10, bsp, legacy12=False)
        if is_bt:
            res = Op.fit_9_candidates_fast_bt(b_obj, y10, rec, sr[:, None] & vm10, cr[:, None] & vm10, sc10, rel_pen_clean, w_imp=1.0, onset_grid=ons_grid)
        else:
            res = Fit.fit_9_candidates_v011(b_obj, y10, rec, sr[:, None] & vm10, cr[:, None] & vm10, sc10, rel_pen_clean, w_imp=1.0, onset_grid=ons_grid)
        res["solver_summary"] = Fit.compact_solver_summary(rec["solver"], res.pop("solver"))
        return mp, res

    if cond == "cond_B1_fit_dropout_spike":
        y_in, vm_fit = Fit.corrupt_condB(mp, y10, vm10, sc10, fr)
        rec = Fit.reconstruct_v011("motif", y_in, vm_fit, fr, sc10, design, b_obj.healthy_10, bsp, legacy12=False)
        if is_bt:
            res = Op.fit_9_candidates_fast_bt(b_obj, y10, rec, sr[:, None] & vm10, cr[:, None] & vm10, sc10, rel_pen_clean, w_imp=1.0, onset_grid=ons_grid)
        else:
            res = Fit.fit_9_candidates_v011(b_obj, y10, rec, sr[:, None] & vm10, cr[:, None] & vm10, sc10, rel_pen_clean, w_imp=1.0, onset_grid=ons_grid)
        res["solver_summary"] = Fit.compact_solver_summary(rec["solver"], res.pop("solver"))
        return mp, res

    if cond == "cond_B2_full15k_dropout_spike":
        allowed = (fr | sr) & ~cr
        y_b2, vm_b2 = B2.corrupt_condB2_full(mp, y10, vm10, sc10)
        rec = B2.reconstruct_with_rel_view_v011("motif", y_b2, vm_b2, fr, sr, sc10, design, b_obj.healthy_10, bsp, rel_use_curve_on_sel=True)
        gate_doc = _W_GATES151["0.2" if nf > 0.1 else "0.0"]
        lobs = R151.build_local_obs_151(u1, rec["rel_y10"], rec["rel_vm10"], ex7, ex7m, dp2, dp2m, allowed, _W_CFG)
        rel_pen_b2 = R151.compute_rel_pen_151(lobs, gate_doc)
        if is_bt:
            res = Op.fit_9_candidates_fast_bt(b_obj, y_b2, rec, sr[:, None] & vm_b2, cr[:, None] & vm_b2, sc10, rel_pen_b2, w_imp=1.0, onset_grid=ons_grid, eval_loss="soft_l1")
        else:
            res = B2.fit_9_candidates_condB2(b_obj, y_b2, rec, sr[:, None] & vm_b2, cr[:, None] & vm_b2, sc10, rel_pen_b2, w_imp=1.0, eval_loss="soft_l1", onset_grid=ons_grid)
        res["solver_summary"] = Fit.compact_solver_summary(rec["solver"], res.pop("solver"))
        return mp, res

    raise ValueError(cond)


def extract_bank_arrays(bp: Path, u_151: np.ndarray) -> dict[str, Any]:
    fb = Fit.FastCollocationBank151(bp)
    with np.load(bp) as d:
        h12 = np.asarray(d["healthy"][::10], dtype=np.float64)
        lmw = h12[:, 10] / 1e6
        s1d_asc, s2d_asc, s2d_tot = {}, {}, {}
        for ons in Op.ONSET_GRID_3:
            otag = f"o{int(ons):04d}"
            for src in Op.PHYS_SOURCES:
                arr12 = np.asarray(d[f"s1d_{otag}_{src}"][:, ::10, :], dtype=np.float64)
                arr10 = np.stack([fb._to_zp10(arr12[k]) for k in range(len(arr12))], axis=0) - fb.healthy_10[None, :, :]
                s1d_asc[(ons, src)] = arr10[1:6] if src == "RH_resistance" else arr10[4::-1]
            for s1, s2 in Op.DUAL_PAIRS:
                int12 = np.asarray(d[f"s2d_int_{otag}_{s1}__{s2}"][:, :, ::10, :], dtype=np.float64)
                dual_k = np.array([0.64, 0.76, 0.88])
                y1_at = fb.pchip_1d[(ons, s1)](dual_k)
                y2_at = fb.pchip_1d[(ons, s2)](dual_k)
                res_asc = np.zeros((3, 3, 151, 10), dtype=np.float64)
                tot_asc = np.zeros((3, 3, 151, 10), dtype=np.float64)
                for i in range(3):
                    for j in range(3):
                        yij = fb._to_zp10(int12[2 - i, 2 - j])
                        tot_asc[i, j] = yij - fb.healthy_10
                        res_asc[i, j] = yij - y1_at[2 - i] - y2_at[2 - j] + fb.healthy_10
                s2d_asc[(ons, s1, s2)] = res_asc.reshape(9, 151, 10)
                s2d_tot[(ons, s1, s2)] = tot_asc.reshape(9, 151, 10)
    return {"npz_path": str(bp), "u": u_151.copy(), "lmw": lmw, "h10": fb.healthy_10.copy(),
            "fb": fb, "s1d_asc": s1d_asc, "s2d_asc": s2d_asc, "s2d_tot": s2d_tot}


def load_strict_dev_data():
    meta = load_meta_dedup()
    dev_recs = [r for r in meta["records"] if r["role"] in ("train", "validation")]
    assert len(dev_recs) == 1056 and all(r["role"] in ("train", "validation") for r in dev_recs)
    assert all(int(r["seed"]) in (101, 102, 103, 201, 202, 203) for r in dev_recs)

    input_paths = [
        V7 / "cache_c4" / "c4_obs_zp_dataset_v2.pt",
        V7 / "cache_c4" / "c4_obs_zp_meta_v2.json",
        V9 / "cache_c4" / "true_zp_and_local_151_v009.npz",
        V9 / "cache_c4" / "compact_fi_penalties_v009.json",
        _sp.local("fit") / "cache_refit" / "v006_dp2_151.npz",
        _sp.local("fit") / "cache_refit" / "relation_gates_151_w1000.json",
    ]
    for fam, s in TRAIN_KEYS + VAL_KEYS:
        bp = Fit.bank_path(fam, s)
        assert "30" not in bp.name and "50" not in bp.name
        input_paths.append(bp)
    dev_hash_snap = snapshot_hashes(input_paths)

    pack = Fit.load_pack()
    rel_pen = Fit.load_rel_pen()
    m2i = pack["mp_to_idx"]
    sc0 = pack["scale_10"][0].copy()
    z_dp = np.load(_sp.local("fit") / "cache_refit" / "v006_dp2_151.npz")
    dp_vals, dp_mask = z_dp["dp_vals"], z_dp["dp_mask"]
    gates_151 = json.loads((_sp.local("fit") / "cache_refit" / "relation_gates_151_w1000.json").read_text(encoding="utf-8"))

    banks = {}
    for fam, s in TRAIN_KEYS + VAL_KEYS:
        r0 = next(r for r in dev_recs if r["family"] == fam and int(r["seed"]) == s and r["canon_label"] == "healthy" and abs(r["noise"]) < 1e-6)
        u_151 = pack["x_raw"][m2i[r0["manifest"]], :, 0].copy()
        banks[(fam, s)] = extract_bank_arrays(Fit.bank_path(fam, s), u_151)

    return dev_recs, pack, rel_pen, sc0, dp_vals, dp_mask, gates_151, banks, dev_hash_snap


def train_and_select_healthy_no0(banks: dict, sc0: np.ndarray) -> tuple[dict, dict]:
    """Selects (hid, wd_per_param) strictly on 201..203 validation RMSE, then trains all 3 seeds (17, 29, 43)
    with Adam + SciPy L-BFGS-B in float64."""
    u_sat = float(banks[("constant", 101)]["lmw"][0])
    u_tr = np.stack([banks[k]["u"] for k in TRAIN_KEYS])
    h_tr = np.stack([banks[k]["h10"] / sc0[None, :] for k in TRAIN_KEYS])
    u_va = np.stack([banks[k]["u"] for k in VAL_KEYS])
    h_va = np.stack([banks[k]["h10"] / sc0[None, :] for k in VAL_KEYS])

    ut_tr, X_tr = Op.build_u_only_features(u_tr, u_sat)
    ut_va, X_va = Op.build_u_only_features(u_va, u_sat)
    ut0 = ut_tr[:, 0] - 1.15
    W_ss = np.linalg.lstsq(np.column_stack([np.ones_like(ut0), ut0, ut0 ** 2]), h_tr[:, 0, :], rcond=None)[0]
    ss_tr = np.stack([np.ones_like(ut_tr), ut_tr - 1.15, (ut_tr - 1.15) ** 2], axis=-1) @ W_ss
    ss_va = np.stack([np.ones_like(ut_va), ut_va - 1.15, (ut_va - 1.15) ** 2], axis=-1) @ W_ss

    Xt = torch.tensor(X_tr, dtype=torch.float64, device=DEVICE)
    Yt = torch.tensor(h_tr - ss_tr, dtype=torch.float64, device=DEVICE)
    Xv = torch.tensor(X_va, dtype=torch.float64, device=DEVICE)
    Yv = torch.tensor(h_va - ss_va, dtype=torch.float64, device=DEVICE)

    grid_log = []
    best_cfg = None
    for hid in (32, 48):
        for wd in (2e-5, 1e-4, 5e-4, 2e-3):
            torch.manual_seed(SEEDS[0])
            net = Op.ZeroBiasHealthyNet(Xt.shape[-1], hid=hid).to(DEVICE)
            ps = list(net.parameters())
            aud, st_adam, st_lbfgs = Op.optimize_adam_then_scipy_lbfgs(
                net, ps,
                data_loss_fn=lambda: ((net(Xt) - Yt) ** 2).mean(),
                val_metric_fn=lambda: float(torch.sqrt(((net(Xv) - Yv) ** 2).mean()).item()),
                wd_per_param=wd, adam_epochs=300, adam_lr=3e-3, lbfgs_maxiter=500, log_every=100,
            )
            # Pick best between stationary L-BFGS and Adam-best on validation
            use_ckpt = "lbfgs_final" if aud["final_val_metric"] <= aud["adam_best_val_metric"] else "adam_best"
            sel_val = min(aud["final_val_metric"], aud["adam_best_val_metric"])
            grid_log.append({
                "hid": hid, "wd_per_param": wd, "adam_best_val_rmse": aud["adam_best_val_rmse"] if "adam_best_val_rmse" in aud else aud["adam_best_val_metric"],
                "lbfgs_val_rmse": aud["final_val_metric"], "selected_ckpt": use_ckpt, "selected_val_rmse": sel_val,
                "final_grad_l2": aud["final_grad_l2"], "stationary_1e5": aud["stationary_grad_l2_le_1e5"],
            })
            if best_cfg is None or sel_val < best_cfg["selected_val_rmse"]:
                best_cfg = {"hid": hid, "wd_per_param": wd, "ckpt_rule": use_ckpt, "selected_val_rmse": sel_val}

    # Train 3-seed ensemble with selected (hid, wd_per_param, ckpt_rule)
    sel_hid, sel_wd, sel_rule = best_cfg["hid"], best_cfg["wd_per_param"], best_cfg["ckpt_rule"]
    seed_states, seed_audits, seed_preds_va = [], [], []
    all_states_archive = {}
    for sd in SEEDS:
        torch.manual_seed(sd)
        net = Op.ZeroBiasHealthyNet(Xt.shape[-1], hid=sel_hid).to(DEVICE)
        ps = list(net.parameters())
        aud, st_adam, st_lbfgs = Op.optimize_adam_then_scipy_lbfgs(
            net, ps,
            data_loss_fn=lambda: ((net(Xt) - Yt) ** 2).mean(),
            val_metric_fn=lambda: float(torch.sqrt(((net(Xv) - Yv) ** 2).mean()).item()),
            wd_per_param=sel_wd, adam_epochs=350, adam_lr=3e-3, lbfgs_maxiter=600, log_every=25,
        )
        chosen = st_lbfgs if sel_rule == "lbfgs_final" else st_adam
        net.load_state_dict({k: v.to(DEVICE) for k, v in chosen.items()})
        net.eval()
        with torch.no_grad():
            pv = net(Xv).cpu().numpy() + ss_va
        seed_preds_va.append(pv)
        seed_states.append(chosen)
        aud["seed"] = sd
        aud["chosen_checkpoint"] = sel_rule
        aud["chosen_val_rmse_all6"] = float(np.sqrt(np.mean((pv - h_va) ** 2)))
        aud["chosen_val_rmse_var3"] = float(np.sqrt(np.mean((pv[3:] - h_va[3:]) ** 2)))
        seed_audits.append(aud)
        all_states_archive[f"seed_{sd}"] = {"adam_best": st_adam, "lbfgs_final": st_lbfgs, "chosen": chosen}

    ens_va = np.mean(seed_preds_va, axis=0)
    const_rmse = float(np.sqrt(np.mean((ens_va[:3] - h_va[:3]) ** 2)))
    var_rmse = float(np.sqrt(np.mean((ens_va[3:] - h_va[3:]) ** 2)))
    all_rmse = float(np.sqrt(np.mean((ens_va - h_va) ** 2)))
    val_nmse_vs_var = float(np.mean((ens_va - h_va) ** 2) / np.var(h_va))

    print(f"[Healthy NO0 Selected hid={sel_hid}, wd={sel_wd:.0e}, ckpt={sel_rule}] "
          f"3-seed Val RMSE: all={all_rmse:.5f} sc0 (const={const_rmse:.6f}, var={var_rmse:.5f}), NMSE={val_nmse_vs_var:.6f}", flush=True)

    bundle = {
        "u_sat": u_sat, "W_ss": W_ss, "sc0": sc0, "hid": sel_hid,
        "wd_per_param": sel_wd, "ckpt_rule": sel_rule, "seeds": list(SEEDS),
        "seed_states": seed_states, "all_states_archive": all_states_archive,
    }
    report = {
        "u_sat_train_mw": u_sat,
        "hyperparam_grid": grid_log,
        "selected_config": best_cfg,
        "ensemble_val_rmse_sc0_all6": all_rmse,
        "ensemble_val_rmse_sc0_const3": const_rmse,
        "ensemble_val_rmse_sc0_var3": var_rmse,
        "ensemble_val_nmse_vs_cross_cond_variance": val_nmse_vs_var,
        "seed_audits": seed_audits,
    }
    return bundle, report


def train_and_select_perturbation_suite(banks: dict, sc0: np.ndarray, u_sat: float, W_ss: np.ndarray) -> tuple[dict, dict]:
    """Trains Kronecker-Ridge linear control (LinOp1) and 3-seed ResidualBranchNet (NO1) strictly on 101..103,
    selecting (hid, wd_per_param, ckpt_rule) strictly on 201..203 validation forward NMSE."""
    h_all = np.concatenate([banks[k]["h10"] / sc0[None, :] for k in TRAIN_KEYS], axis=0)
    op_cal = {
        "u_sat": u_sat, "W_ss": W_ss,
        "y0_mean": h_all.mean(axis=0), "y0_std": np.maximum(h_all.std(axis=0), 0.05), "sc0": sc0,
    }

    hop_tr = {k: Op.build_h_op(banks[k]["u"], banks[k]["h10"], op_cal) for k in TRAIN_KEYS}
    hop_va = {k: Op.build_h_op(banks[k]["u"], banks[k]["h10"], op_cal) for k in VAL_KEYS}
    phi_by_ons = {ons: Op.fault_forcing_features(ons) for ons in Op.ONSET_GRID_3}

    raw_x = [
        np.concatenate([hop_tr[k], phi_by_ons[ons][0]], axis=-1)[phi_by_ons[ons][1][:, 0] > 0.5]
        for k in TRAIN_KEYS for ons in Op.ONSET_GRID_3
    ]
    x_cat = np.concatenate(raw_x, axis=0)
    x_mean = x_cat.mean(axis=0)
    x_std = np.maximum(x_cat.std(axis=0), 1e-3)
    d_in = int(x_cat.shape[-1])

    def gather_xg(keys, hop_map):
        Xl, Gl = [], []
        for k in keys:
            for ons in Op.ONSET_GRID_3:
                phi, gate = phi_by_ons[ons]
                Xl.append(((np.concatenate([hop_map[k], phi], axis=-1) - x_mean[None, :]) / x_std[None, :]) * gate)
                Gl.append(gate)
        return np.stack(Xl), np.stack(Gl)

    X_tr, G_tr = gather_xg(TRAIN_KEYS, hop_tr)
    X_va, G_va = gather_xg(VAL_KEYS, hop_va)
    X_aug_tr = np.concatenate([G_tr, X_tr], axis=-1)
    X_aug_va = np.concatenate([G_va, X_va], axis=-1)
    Xf_tr = X_aug_tr.reshape(-1, 1 + d_in)
    sx_lin, ux_lin = np.linalg.eigh(Xf_tr.T @ Xf_tr)

    Xt = torch.tensor(X_tr, dtype=torch.float64, device=DEVICE)
    Gt = torch.tensor(G_tr, dtype=torch.float64, device=DEVICE)
    Xv = torch.tensor(X_va, dtype=torch.float64, device=DEVICE)
    Gv = torch.tensor(G_va, dtype=torch.float64, device=DEVICE)

    def fit_one_target(name_id: str, Y_tr_raw: np.ndarray, Y_va_raw: np.ndarray, hid_grid=(32, 48, 64), wd_grid=(1e-5, 5e-5, 2e-4, 1e-3)):
        m_k = int(Y_tr_raw.shape[1])
        sigma_s = float(np.sqrt(np.mean(Y_tr_raw ** 2)))
        Yt_n = np.transpose(Y_tr_raw / sigma_s, (0, 2, 1, 3))  # (18, 151, m_k, 10)
        Yv_n = np.transpose(Y_va_raw / sigma_s, (0, 2, 1, 3))
        denom_va = float(np.mean(Yv_n ** 2))

        # 1. Exact Kronecker-Ridge Linear Control (MG-ACT-LinOp1)
        Yf_tr = Yt_n.reshape(Xf_tr.shape[0], m_k * 10)
        Rhs_rot = ux_lin.T @ (Xf_tr.T @ Yf_tr)
        best_lam, best_lin_nmse, best_W_lin = None, 1e18, None
        lin_grid = []
        for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 5.0, 20.0, 100.0, 500.0):
            Wf = ux_lin @ (Rhs_rot / np.maximum(sx_lin[:, None] + lam, 1e-12))
            P_va = (X_aug_va @ Wf).reshape(Yv_n.shape)
            nm = float(np.mean((P_va - Yv_n) ** 2) / denom_va)
            lin_grid.append({"lam": lam, "val_nmse": nm})
            if nm < best_lin_nmse:
                best_lin_nmse, best_lam = nm, lam
                best_W_lin = Wf.reshape(1 + d_in, m_k, 10)

        Yt_t = torch.tensor(Yt_n, dtype=torch.float64, device=DEVICE)

        # 2. Hyperparameter Grid Search on Validation (Seed 17)
        hp_log = []
        best_hp = None
        for hid in hid_grid:
            for wd in wd_grid:
                torch.manual_seed(SEEDS[0])
                net = Op.ResidualBranchNet(d_in, m_k, best_W_lin, hid=hid).to(DEVICE)
                ps = list(net.mlp.parameters())

                def _dloss():
                    Bp = net(Xt, Gt)
                    dB = Bp[:, 1:] - Bp[:, :-1]
                    return ((Bp - Yt_t) ** 2).mean() + 5e-4 * (dB ** 2).mean()

                def _vmet():
                    Pv = net(Xv, Gv).cpu().numpy()
                    return float(np.mean((Pv - Yv_n) ** 2) / denom_va)

                aud, _, _ = Op.optimize_adam_then_scipy_lbfgs(
                    net, ps, _dloss, _vmet, wd_per_param=wd, adam_epochs=250, adam_lr=2.5e-3, lbfgs_maxiter=400, log_every=125
                )
                ckpt = "lbfgs_final" if aud["final_val_metric"] <= aud["adam_best_val_metric"] else "adam_best"
                sel_v = min(aud["final_val_metric"], aud["adam_best_val_metric"])
                hp_log.append({
                    "hid": hid, "wd_per_param": wd, "adam_best_val_nmse": aud["adam_best_val_metric"],
                    "lbfgs_val_nmse": aud["final_val_metric"], "selected_ckpt": ckpt, "selected_val_nmse": sel_v,
                    "final_grad_l2": aud["final_grad_l2"], "stationary_1e5": aud["stationary_grad_l2_le_1e5"],
                })
                if best_hp is None or sel_v < best_hp["selected_val_nmse"]:
                    best_hp = {"hid": hid, "wd_per_param": wd, "ckpt_rule": ckpt, "selected_val_nmse": sel_v}

        # 3. Full 3-Seed Ensemble Training + SciPy L-BFGS-B Polish at Selected (hid, wd_per_param)
        shid, swd, srule = best_hp["hid"], best_hp["wd_per_param"], best_hp["ckpt_rule"]
        seed_states, seed_audits, seed_preds_va = [], [], []
        all_states_archive = {}
        for sd in SEEDS:
            torch.manual_seed(sd)
            net = Op.ResidualBranchNet(d_in, m_k, best_W_lin, hid=shid).to(DEVICE)
            ps = list(net.mlp.parameters())

            def _dloss_f():
                Bp = net(Xt, Gt)
                dB = Bp[:, 1:] - Bp[:, :-1]
                return ((Bp - Yt_t) ** 2).mean() + 5e-4 * (dB ** 2).mean()

            def _vmet_f():
                Pv = net(Xv, Gv).cpu().numpy()
                return float(np.mean((Pv - Yv_n) ** 2) / denom_va)

            aud, st_adam, st_lbfgs = Op.optimize_adam_then_scipy_lbfgs(
                net, ps, _dloss_f, _vmet_f, wd_per_param=swd, adam_epochs=350, adam_lr=2.5e-3, lbfgs_maxiter=600, log_every=25
            )
            chosen = st_lbfgs if srule == "lbfgs_final" else st_adam
            net.load_state_dict({k: v.to(DEVICE) for k, v in chosen.items()})
            net.eval()
            with torch.no_grad():
                pv = net(Xv, Gv).cpu().numpy()
            seed_preds_va.append(pv)
            seed_states.append(chosen)
            aud["seed"] = sd
            aud["chosen_checkpoint"] = srule
            aud["chosen_val_nmse"] = float(np.mean((pv - Yv_n) ** 2) / denom_va)
            seed_audits.append(aud)
            all_states_archive[f"seed_{sd}"] = {"adam_best": st_adam, "lbfgs_final": st_lbfgs, "chosen": chosen}

        ens_va = np.mean(seed_preds_va, axis=0)
        ens_nmse = float(np.mean((ens_va - Yv_n) ** 2) / denom_va)
        stat_cnt = sum(1 for a in seed_audits if a["stationary_grad_l2_le_1e5"])
        max_g = max(a["final_grad_l2"] for a in seed_audits)
        print(f"  [{name_id:20s}] LinOp1={best_lin_nmse:.6f} (lam={best_lam}) -> NO1_Ens={ens_nmse:.6f} "
              f"(hid={shid}, wd={swd:.0e}, ckpt={srule}, stationary={stat_cnt}/3, max_grad={max_g:.2e})", flush=True)

        spec = {
            "sigma_s": sigma_s, "lin_W": best_W_lin, "lin_lam": best_lam,
            "hid": shid, "wd_per_param": swd, "ckpt_rule": srule,
            "seeds": list(SEEDS), "seed_states": seed_states, "all_states_archive": all_states_archive,
        }
        rep = {
            "sigma_s": sigma_s,
            "lin_lam": best_lam,
            "lin_val_nmse": best_lin_nmse,
            "lin_grid": lin_grid,
            "hp_grid_seed17": hp_log,
            "selected_hp": best_hp,
            "seed_val_nmses": [a["chosen_val_nmse"] for a in seed_audits],
            "ensemble_val_nmse": ens_nmse,
            "seed_audits": seed_audits,
        }
        return spec, rep

    sub_1d, sub_2d = {}, {}
    rep_1d, rep_2d = {}, {}
    for src in Op.PHYS_SOURCES:
        Y_tr = np.stack([banks[k]["s1d_asc"][(ons, src)] / sc0[None, None, :] for k in TRAIN_KEYS for ons in Op.ONSET_GRID_3])
        Y_va = np.stack([banks[k]["s1d_asc"][(ons, src)] / sc0[None, None, :] for k in VAL_KEYS for ons in Op.ONSET_GRID_3])
        sub_1d[src], rep_1d[src] = fit_one_target(f"1D:{src}", Y_tr, Y_va, hid_grid=(32, 48, 64), wd_grid=(1e-5, 5e-5, 2e-4, 1e-3))

    for s1, s2 in Op.DUAL_PAIRS:
        pkey = f"{s1}__{s2}"
        Y_tr = np.stack([banks[k]["s2d_asc"][(ons, s1, s2)] / sc0[None, None, :] for k in TRAIN_KEYS for ons in Op.ONSET_GRID_3])
        Y_va = np.stack([banks[k]["s2d_asc"][(ons, s1, s2)] / sc0[None, None, :] for k in VAL_KEYS for ons in Op.ONSET_GRID_3])
        sub_2d[pkey], rep_2d[pkey] = fit_one_target(f"2D:{pkey}", Y_tr, Y_va, hid_grid=(32, 48), wd_grid=(5e-5, 2e-4, 1e-3, 5e-3))

    bundle = {
        "op_cal": op_cal, "x_mean": x_mean, "x_std": x_std,
        "sub_1d": sub_1d, "sub_2d": sub_2d,
        "train_u_templates": {f"{fam}_{s}": {"family": fam, "seed": s, "u": banks[(fam, s)]["u"], "npz_path": banks[(fam, s)]["npz_path"]}
                              for fam, s in TRAIN_KEYS},
    }
    report = {"sub_1d": rep_1d, "sub_2d": rep_2d}
    return bundle, report


def evaluate_forward_nmse_on_banks(target_banks: dict, target_keys: list, healthy_bundle: dict, op_bundle: dict, train_banks: dict) -> dict:
    """Computes held-out forward trajectory NMSE across all 4 single sources + 2 dual pairs (total & interaction)
    for NO1, NO0, LinOp1, and NearestBank1."""
    sc0 = np.asarray(op_bundle["op_cal"]["sc0"], dtype=np.float64)
    methods = ("MG-ACT-NO1", "MG-ACT-NO0", "MG-ACT-LinOp1", "MG-ACT-NearestBank1")
    err_1d = {m: {s: [0.0, 0.0] for s in Op.PHYS_SOURCES} for m in methods}
    err_2d_tot = {m: {f"{s1}__{s2}": [0.0, 0.0] for s1, s2 in Op.DUAL_PAIRS} for m in methods}
    err_2d_int = {m: {f"{s1}__{s2}": [0.0, 0.0] for s1, s2 in Op.DUAL_PAIRS} for m in methods}
    y0_no0_sq = [0.0, 0.0]

    for k in target_keys:
        bk = target_banks[k]
        u_k, h_true = bk["u"], bk["h10"]
        y0_hat, _ = Op.predict_healthy_no0(u_k, healthy_bundle)
        y0_no0_sq[0] += float(np.sum(((y0_hat - h_true) / sc0[None, :]) ** 2))
        y0_no0_sq[1] += int(h_true.size)

        b_no1 = Op.build_surrogate_bank_from_bundle(op_bundle, u_k, h_true, "neural", Op.ONSET_GRID_3)
        b_no0 = Op.build_surrogate_bank_from_bundle(op_bundle, u_k, y0_hat, "neural", Op.ONSET_GRID_3)
        b_lin = Op.build_surrogate_bank_from_bundle(op_bundle, u_k, h_true, "linear", Op.ONSET_GRID_3)
        nearest_tr = min(TRAIN_KEYS, key=lambda tk: float(np.sum((u_k - train_banks[tk]["u"]) ** 2)))
        b_near = Op.NearestTransferBank(h_true, train_banks[nearest_tr]["fb"], nearest_tr)

        sur_map = {"MG-ACT-NO1": b_no1, "MG-ACT-NO0": b_no0, "MG-ACT-LinOp1": b_lin, "MG-ACT-NearestBank1": b_near}
        for ons in Op.ONSET_GRID_3:
            for src in Op.PHYS_SOURCES:
                knots = (1.072, 1.144, 1.216, 1.288, 1.36) if src == "RH_resistance" else (0.928, 0.856, 0.784, 0.712, 0.64)
                y_gt = bk["s1d_asc"][(ons, src)] / sc0[None, None, :]  # relative to true healthy_10
                y_full_gt = (bk["s1d_asc"][(ons, src)] + h_true[None, :, :]) / sc0[None, None, :]
                for m, b_sur in sur_map.items():
                    preds_dy = []
                    preds_full = []
                    for kv in knots:
                        yp = b_sur.predict({src: kv}, ons)
                        preds_dy.append((yp - b_sur.healthy_10) / sc0[None, :])
                        preds_full.append(yp / sc0[None, :])
                    p_arr = np.stack(preds_full) if m == "MG-ACT-NO0" else np.stack(preds_dy)
                    g_arr = (p_arr * 0 + y_full_gt - h_true[None, :, :] / sc0[None, None, :]) if m != "MG-ACT-NO0" else None
                    # Fair unified metric: error of predicted full trajectory y_hat - y_true normalized by ||y_true - y0_true||^2!
                    err_sq = float(np.sum((np.stack(preds_full) - y_full_gt) ** 2))
                    den_sq = float(np.sum(y_gt ** 2))
                    err_1d[m][src][0] += err_sq
                    err_1d[m][src][1] += den_sq

            for s1, s2 in Op.DUAL_PAIRS:
                pkey = f"{s1}__{s2}"
                dual_asc_knots = (0.88, 0.76, 0.64)  # corresponds to d = [0.30, 0.60, 0.90]
                gt_tot_dy = bk["s2d_tot"][(ons, s1, s2)] / sc0[None, None, :]
                gt_full = gt_tot_dy + (h_true / sc0[None, :])[None, :, :]
                gt_int = bk["s2d_asc"][(ons, s1, s2)] / sc0[None, None, :]
                for m, b_sur in sur_map.items():
                    p_full, p_int = [], []
                    for k1 in dual_asc_knots:
                        for k2 in dual_asc_knots:
                            y12 = b_sur.predict({s1: k1, s2: k2}, ons)
                            y1 = b_sur.predict({s1: k1}, ons)
                            y2 = b_sur.predict({s2: k2}, ons)
                            p_full.append(y12 / sc0[None, :])
                            p_int.append((y12 - y1 - y2 + b_sur.healthy_10) / sc0[None, :])
                    err_2d_tot[m][pkey][0] += float(np.sum((np.stack(p_full) - gt_full) ** 2))
                    err_2d_tot[m][pkey][1] += float(np.sum(gt_tot_dy ** 2))
                    err_2d_int[m][pkey][0] += float(np.sum((np.stack(p_int) - gt_int) ** 2))
                    err_2d_int[m][pkey][1] += float(np.sum(gt_int ** 2))

    out = {"healthy_no0_rmse_sc0": float(np.sqrt(y0_no0_sq[0] / max(y0_no0_sq[1], 1))), "methods": {}}
    for m in methods:
        s1_dict = {s: err_1d[m][s][0] / err_1d[m][s][1] for s in Op.PHYS_SOURCES}
        s2_tot_dict = {p: err_2d_tot[m][p][0] / err_2d_tot[m][p][1] for p in err_2d_tot[m]}
        s2_int_dict = {p: err_2d_int[m][p][0] / err_2d_int[m][p][1] for p in err_2d_int[m]}
        tot_num = sum(err_1d[m][s][0] for s in Op.PHYS_SOURCES) + sum(err_2d_tot[m][p][0] for p in err_2d_tot[m])
        tot_den = sum(err_1d[m][s][1] for s in Op.PHYS_SOURCES) + sum(err_2d_tot[m][p][1] for p in err_2d_tot[m])
        out["methods"][m] = {
            "single_1d_nmse": s1_dict,
            "single_1d_macro_mean_nmse": float(np.mean(list(s1_dict.values()))),
            "dual_total_nmse": s2_tot_dict,
            "dual_interaction_nmse": s2_int_dict,
            "overall_pooled_nmse": float(tot_num / tot_den),
        }
    return out


def main():
    t0 = time.perf_counter()
    assert_v014_writable(_sp.local("operator") / "results" / "_guard_probe.tmp")
    print(f"[Step 1 v014 C4] Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    dev_recs, pack, rel_pen, sc0, dp_vals, dp_mask, gates_151, banks, dev_hash_snap = load_strict_dev_data()
    print(f"[Data Loaded] {len(TRAIN_KEYS)} train banks + {len(VAL_KEYS)} val banks, {len(dev_recs)} dev records (ZERO test access).", flush=True)

    # 1. Train & select HealthyOperatorNO0 on 101..103 -> 201..203
    healthy_bundle, healthy_rep = train_and_select_healthy_no0(banks, sc0)

    # 2. Train & select 6 ResidualBranchNet sub-operators + Kronecker-Ridge LinOp1 on 101..103 -> 201..203
    op_bundle, op_rep = train_and_select_perturbation_suite(banks, sc0, healthy_bundle["u_sat"], healthy_bundle["W_ss"])

    # 3. Evaluate Forward Surrogate NMSE on Validation Banks (201..203)
    val_forward = evaluate_forward_nmse_on_banks(banks, VAL_KEYS, healthy_bundle, op_bundle, banks)

    # 4. Run Dev Localization & Calibrate R1/R4 Confirmation Gates on 101..103 (train) + 201..203 (val)
    all_dev_keys = TRAIN_KEYS + VAL_KEYS
    y0_no0_dev = {k: Op.predict_healthy_no0(banks[k]["u"], healthy_bundle)[0] for k in all_dev_keys}

    method_specs = [
        ("MG-ACT-Oracle", "native", "true", Op.ONSET_GRID_3),
        ("MG-ACT-NO1-7ons", "bt_neural", "true", Op.ONSET_GRID_7),
        ("MG-ACT-NO1-3ons", "bt_neural", "true", Op.ONSET_GRID_3),
        ("MG-ACT-NO0-7ons", "bt_neural", "no0", Op.ONSET_GRID_7),
        ("MG-ACT-NO0-3ons", "bt_neural", "no0", Op.ONSET_GRID_3),
        ("MG-ACT-LinOp1-3ons", "bt_linear", "true", Op.ONSET_GRID_3),
        ("MG-ACT-LinOp1-7ons", "bt_linear", "true", Op.ONSET_GRID_7),
        ("MG-ACT-NearestBank1", "nearest", "true", Op.ONSET_GRID_3),
    ]

    # Build lightweight serializable bank payloads per (method, dev_key)
    bank_payloads = {}
    precompute_ms_by_method = {}
    for mname, mkind, y0_src, ons_grid in method_specs:
        bank_payloads[mname] = {}
        t_pre = 0.0
        for k in all_dev_keys:
            u_k = banks[k]["u"]
            if y0_src == "true":
                y0_k, dt_y0 = banks[k]["h10"], 0.0
            else:
                y0_k, dt_y0 = Op.predict_healthy_no0(u_k, healthy_bundle)
            if mkind == "native":
                bank_payloads[mname][k] = ("native", {"npz_path": banks[k]["npz_path"]})
            elif mkind in ("bt_neural", "bt_linear"):
                mode = "neural" if mkind == "bt_neural" else "linear"
                sb = Op.build_surrogate_bank_from_bundle(op_bundle, u_k, y0_k, mode, ons_grid, extra_precompute_s=dt_y0)
                t_pre += sb.precompute_s
                bank_payloads[mname][k] = ("bt", {"y0": sb.healthy_10, "B1": sb.B1, "B2": sb.B2})
            elif mkind == "nearest":
                # For train keys in NearestBank1: leave-self-out or nearest in TRAIN_KEYS?
                # Note: on unseen conditions (val/test), NearestBank1 picks min_{tk in TRAIN_KEYS} ||u - u_tk||_2!
                # On TRAIN_KEYS themselves, if it picked itself, train_structural_floor would be identical to Oracle!
                # Wait: test both or standard min_{tk in TRAIN_KEYS} (consistent deterministic operator definition)!
                # Wait: let's check! A deterministic operator M(u, y0) maps any (u, y0) to argmin_{tk in TRAIN_KEYS} ||u - u_tk||_2.
                nearest_tr = min(TRAIN_KEYS, key=lambda tk: float(np.sum((u_k - banks[tk]["u"]) ** 2)))
                bank_payloads[mname][k] = ("nearest", {"y0": y0_k, "ref_npz_path": banks[nearest_tr]["npz_path"], "nearest_key": nearest_tr})
        precompute_ms_by_method[mname] = 1000.0 * t_pre / len(all_dev_keys)

    m2i = pack["mp_to_idx"]
    devA_recs = [
        r for r in dev_recs
        if r["role"] == "validation" or (r["role"] == "train" and abs(r["noise"]) < 1e-6 and r["stratum"] != "hp_extension")
    ]
    devB_recs = [
        r for r in dev_recs
        if (r["role"] == "train" and abs(r["noise"]) < 1e-6 and r["stratum"] != "hp_extension")
        or (r["role"] == "validation" and abs(r["noise"] - 0.2) < 1e-6)
    ]

    RULES = {
        "R1_prespecified_margin0_shared": {"agg": "group_max_q95", "margin_fixed": 0.0},
        "R4_margin_pooled_record_q90": {"agg": "pooled_q", "q": 0.90},
    }

    frozen_policies = {rk: {} for rk in RULES}
    val_loc_summary = {}

    print(f"\n[Step 1] Running parallel 9-candidate inversion & R1 calibration on dev set ({N_WORKERS} workers)...", flush=True)
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_dev_worker, initargs=(gates_151,)) as pool:
        for mname, mkind, y0_src, ons_grid in method_specs:
            val_loc_summary[mname] = {"precompute_per_condition_ms": precompute_ms_by_method[mname]}
            # Cond-A (needed for all methods) + Cond-B1 & Cond-B2 (for primary neural methods & Oracle)
            cond_list = [("cond_A_complete", devA_recs)]
            if mname in ("MG-ACT-Oracle", "MG-ACT-NO1-7ons", "MG-ACT-NO1-3ons", "MG-ACT-NO0-7ons", "MG-ACT-NO0-3ons"):
                cond_list.extend([("cond_B1_fit_dropout_spike", devB_recs), ("cond_B2_full15k_dropout_spike", devB_recs)])

            for cond, r_sub in cond_list:
                t_c = time.perf_counter()
                tasks = []
                for r in r_sub:
                    idx = m2i[r["manifest"]]
                    xr, mk = pack["x_raw"][idx], pack["mask"][idx]
                    bk_kind, bk_pay = bank_payloads[mname][(r["family"], int(r["seed"]))]
                    tasks.append((
                        r["manifest"], xr[:, 0].copy(), xr[:, 1:11].copy(), mk[:, 1:11].copy(),
                        xr[:, 11:18].copy(), mk[:, 11:18].copy(), dp_vals[idx].copy(), dp_mask[idx].copy(),
                        pack["scale_10"][idx].copy(), r["family"], float(r["noise"]), rel_pen[r["manifest"]],
                        cond, bk_kind, bk_pay, ons_grid,
                    ))
                rf_map = dict(pool.map(_dev_inv_worker, tasks, chunksize=8))
                wall_ms = 1000.0 * (time.perf_counter() - t_c) / len(r_sub)

                for rk, rspec in RULES.items():
                    for w_rel, w_tag in ((0.05, "local_on"), (0.0, "local_off")):
                        pk = f"{mname}|{cond}|{w_tag}"
                        if cond == "cond_A_complete":
                            pol0 = calibrate_policy(rf_map, r_sub, w_rel, 0.0, rspec)
                            pol2 = calibrate_policy(rf_map, r_sub, w_rel, 0.2, rspec)
                            frozen_policies[rk][pk] = {"0.0": pol0, "0.2": pol2}
                        else:
                            pol2 = calibrate_policy(rf_map, r_sub, w_rel, 0.2, rspec)
                            frozen_policies[rk][pk] = {"0.0": pol2, "0.2": pol2}

                # Summarize validation accuracy under primary R1 + local_on
                p_r1 = frozen_policies["R1_prespecified_margin0_shared"][f"{mname}|{cond}|local_on"]
                if cond == "cond_A_complete":
                    v0 = summarize([score(r, decide(rf_map[r["manifest"]], 0.05, p_r1["0.0"])) for r in r_sub if r["role"] == "validation" and abs(r["noise"]) < 1e-6])
                    v2 = summarize([score(r, decide(rf_map[r["manifest"]], 0.05, p_r1["0.2"])) for r in r_sub if r["role"] == "validation" and abs(r["noise"] - 0.2) < 1e-6])
                    val_loc_summary[mname][cond] = {"nf_0.0": v0, "nf_0.2": v2, "wall_ms_per_rec": wall_ms}
                    print(f"  {mname:20s} | Cond-A | val_0%: {v0['exact_match_pct']:6.2f}% (FA={v0['healthy_fa_pct']:4.1f}%, HP={v0['hp_unknown_reject_pct']:5.1f}%) | "
                          f"val_20%: {v2['exact_match_pct']:6.2f}% (single={v2['single_phys_pct']:5.1f}%, dual={v2['dual_phys_pct']:5.1f}%, "
                          f"FA={v2['healthy_fa_pct']:4.1f}%, HP={v2['hp_unknown_reject_pct']:5.1f}%) | {wall_ms:5.2f} ms/rec", flush=True)
                else:
                    v2 = summarize([score(r, decide(rf_map[r["manifest"]], 0.05, p_r1["0.2"])) for r in r_sub if r["role"] == "validation" and abs(r["noise"] - 0.2) < 1e-6])
                    val_loc_summary[mname][cond] = {"nf_0.2": v2, "wall_ms_per_rec": wall_ms}
                    print(f"  {mname:20s} | {cond[:7]:7s} | val_20%: {v2['exact_match_pct']:6.2f}% (FA={v2['healthy_fa_pct']:4.1f}%, HP={v2['hp_unknown_reject_pct']:5.1f}%)", flush=True)

    # Select primary onset grid strictly by validation Cond-A 20% + 0% exact_match_pct
    no1_7_score = val_loc_summary["MG-ACT-NO1-7ons"]["cond_A_complete"]["nf_0.2"]["exact_match_pct"] + 0.5 * val_loc_summary["MG-ACT-NO1-7ons"]["cond_A_complete"]["nf_0.0"]["exact_match_pct"]
    no1_3_score = val_loc_summary["MG-ACT-NO1-3ons"]["cond_A_complete"]["nf_0.2"]["exact_match_pct"] + 0.5 * val_loc_summary["MG-ACT-NO1-3ons"]["cond_A_complete"]["nf_0.0"]["exact_match_pct"]
    selected_primary_onset_grid = "ONSET_GRID_7" if no1_7_score >= no1_3_score else "ONSET_GRID_3"
    print(f"\n[Validation Selection] Primary neural onset grid selected on 201..203: {selected_primary_onset_grid}", flush=True)

    # Strip all_states_archive from compact deployed checkpoint, save both compact & full archive
    models_dir = assert_v014_writable(_sp.local("operator") / "models")
    models_dir.mkdir(parents=True, exist_ok=True)

    all_archive = {
        "healthy_no0": healthy_bundle.pop("all_states_archive"),
        "sub_1d": {k: op_bundle["sub_1d"][k].pop("all_states_archive") for k in op_bundle["sub_1d"]},
        "sub_2d": {k: op_bundle["sub_2d"][k].pop("all_states_archive") for k in op_bundle["sub_2d"]},
    }
    frozen_pt = assert_v014_writable(models_dir / "c4_v014_operator_frozen.pt")
    archive_pt = assert_v014_writable(models_dir / "c4_v014_operator_all_checkpoints.pt")
    torch.save({"healthy_no0": healthy_bundle, "perturbation_suite": op_bundle, "seeds": list(SEEDS)}, frozen_pt)
    torch.save(all_archive, archive_pt)

    assert verify_hashes(dev_hash_snap), "Read-only input hash changed during Step 1!"

    dev_out = {
        "schema_version": "c4_v014_step1_dev_1.0",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "strict_data_hygiene": {
            "train_templates": [f"{f}_{s}" for f, s in TRAIN_KEYS],
            "val_templates": [f"{f}_{s}" for f, s in VAL_KEYS],
            "n_train_native_trajectories": 6 * (1 + 60 + 54),
            "n_val_native_trajectories": 6 * (1 + 60 + 54),
            "hp_eta_trajectories_used_in_training": 0,
            "scenario_fault_labels_used_in_operator_training": 0,
            "test_301_310_or_501_510_accessed": False,
            "dev_input_hashes_verified_unchanged": True,
        },
        "healthy_operator_no0": healthy_rep,
        "perturbation_operator_suite": op_rep,
        "validation_forward_surrogate_nmse": val_forward,
        "validation_localization_summary": val_loc_summary,
        "selected_primary_onset_grid": selected_primary_onset_grid,
        "frozen_policies": frozen_policies,
        "elapsed_s": time.perf_counter() - t0,
    }
    out_json = save_json(_sp.local("operator") / "results" / "step1_dev_training_and_selection.json", dev_out)
    print(f"[Step 1 Complete] Saved {frozen_pt.name} and {out_json.name} in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
