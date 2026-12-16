"""v011 C4 151-grid local constitutive relation evaluator (zero clean-cache peeking).

Used by Condition B2 (full [0, 15000] s end-to-end dropout + impulsive spike corruption)
and optionally verifiable on Condition A (151-grid).
Calibrates coefficients strictly on v006 0%-noise healthy TRAIN 151-grid observations and
thresholds strictly on v006 noise-matched healthy VALIDATION 151-grid observations.
Includes safe superheated-domain pressure/temperature clamping (matching hp_isentropic_work
in v006 c34/c4_relations.py L326-332) so +-4.5*sigma telemetry spikes in raw observations
never crash steam-table lookups while still registering their physical relation residuals.
"""
from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys
_base = str(_Path(__file__).resolve().parents[1])
if _base not in _sys.path:
    _sys.path.insert(0, _base)
import simulation_paths as _sp


import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
V6 = _sp.CODE / "relations"
if str(V6) not in sys.path:
    sys.path.insert(0, str(V6))
if str(HERE / "v011_common") not in sys.path:
    sys.path.insert(0, str(HERE / "v011_common"))

from c34.c4_relations import (  # noqa: E402
    OBSERVABLE_ZP_CHANNELS,
    DIFF_PRESSURE_CHANNELS,
    _readout,
    calibrate_relations,
    calibrate_relation_thresholds,
    evaluate_relations,
    candidate_relation_penalty,
)
from c34.full_protocol import load_config  # noqa: E402
from cache_keys import assert_writable  # noqa: E402

T_151 = np.linspace(0.0, 15000.0, 151)
CAND_SOURCES = {
    "healthy": [],
    "RH_heat": ["RH_heat"],
    "RH_resistance": ["RH_resistance"],
    "LP_eta": ["LP_eta"],
    "LP_flow": ["LP_flow"],
    "LP_eta+RH_heat": ["LP_eta", "RH_heat"],
    "LP_eta+LP_flow": ["LP_eta", "LP_flow"],
    "TR": ["TR"],
    "RH_heat+TR": ["RH_heat", "TR"],
}

# 18 local channels on 151-grid:
# First 9 come from main y10 slots [0,1,2,3,4,5,6,7,8]:
#   pR->R_p_I, TR->R_T_I, pLPin->LP_A_p, TLPin->LP_T_A, pLPout->LP_B_p, pC->C_p_I, LC->C_L, mLPin->LP_mdot_A, Z_P->Z_P
# Next 7 come from pack x_raw slots [11..17]:
#   R_A_p, R_B_p, R_mdot_A, R_mdot_B, R_T_A, R_T_B, R_T_F
# Last 2 come from local_sensors R_dp_in, R_dp_out:
#   R_dp_in, R_dp_out
LOCAL_18_NAMES = (
    "R_p_I", "R_T_I", "LP_A_p", "LP_T_A", "LP_B_p", "C_p_I", "C_L", "LP_mdot_A", "Z_P",
    "R_A_p", "R_B_p", "R_mdot_A", "R_mdot_B", "R_T_A", "R_T_B", "R_T_F",
    "R_dp_in", "R_dp_out",
)
MAIN_Y10_SLOTS_FOR_LOCAL9 = [0, 1, 2, 3, 4, 5, 6, 7, 8]


def load_or_extract_v006_dp_151(meta_records: list[dict], mp_to_idx: dict[str, int], n_total: int) -> tuple[np.ndarray, np.ndarray]:
    """Read-only extraction of (R_dp_in, R_dp_out) at ::10 (151-grid) from v006 local_sensors/observations.csv,
    cached strictly inside v011/c4/cache_refit/v006_dp2_151.npz."""
    cache_p = _sp.local("fit") / "cache_refit" / "v006_dp2_151.npz"
    if cache_p.is_file():
        z = np.load(cache_p)
        if z["dp_vals"].shape == (n_total, 151, 2):
            return z["dp_vals"], z["dp_mask"]

    rec_by_mid = {}
    for r in meta_records:
        mid = mp_to_idx[r["manifest"]]
        if mid not in rec_by_mid:
            rec_by_mid[mid] = r

    dp_vals = np.zeros((n_total, 151, 2), dtype=np.float64)
    dp_mask = np.zeros((n_total, 151, 2), dtype=bool)

    def _read_one(item):
        mid, r = item
        lc_p = Path(r["mg_act_result_file"]).parent / "local_sensors" / "observations.csv"
        arr = np.zeros((151, 2), dtype=np.float64)
        mk = np.zeros((151, 2), dtype=bool)
        if lc_p.is_file():
            lines = lc_p.read_text(encoding="utf-8-sig").splitlines()
            hdr = lines[0].split(",")
            c_idx = [hdr.index("R_dp_in"), hdr.index("R_dp_out")]
            for k in range(151):
                row_i = 1 + 10 * k
                if row_i >= len(lines):
                    break
                parts = lines[row_i].split(",")
                for j, ci in enumerate(c_idx):
                    s = parts[ci].strip()
                    if s and s.lower() != "nan":
                        v = float(s)
                        if math.isfinite(v):
                            arr[k, j] = v
                            mk[k, j] = True
        return mid, arr, mk

    with ThreadPoolExecutor(max_workers=8) as pool:
        for mid, arr, mk in pool.map(_read_one, rec_by_mid.items()):
            dp_vals[mid] = arr
            dp_mask[mid] = mk

    assert_writable(cache_p)
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_p, dp_vals=dp_vals, dp_mask=dp_mask)
    return dp_vals, dp_mask


def clamp_local_obs_for_eos(y18: np.ndarray, mask18: np.ndarray, config: dict) -> np.ndarray:
    """Safely clamp (p, T) pairs inside the superheated EOS table domain on visible rows
    (mirroring hp_isentropic_work in v006 c34/c4_relations.py L326-332) so +-4.5*sigma spikes
    never raise ValueError in vapor_from_pT or LP_forward_pressure_ratio_required."""
    ro = _readout(config)
    eos = ro.eos
    p_min = float(eos.p[0]) * 1.001
    p_max = float(eos.p[-1]) * 0.999
    out = y18.copy()
    names = list(LOCAL_18_NAMES)
    valid = mask18.all(axis=1) & np.isfinite(out).all(axis=1)
    if not valid.any():
        return out
    ids = np.flatnonzero(valid)
    with torch.no_grad():
        for p_nm, t_nm in (("R_p_I", "R_T_I"), ("R_A_p", "R_T_A"), ("R_B_p", "R_T_B"), ("LP_A_p", "LP_T_A")):
            ip, it = names.index(p_nm), names.index(t_nm)
            pv = np.clip(out[ids, ip], p_min, p_max)
            pt = torch.as_tensor(pv, dtype=torch.float64)
            tsat = eos.lookup(pt, torch.ones_like(pt), "T").numpy()
            tv = np.clip(np.maximum(out[ids, it], tsat + 1.0), 280.0, 1200.0)
            out[ids, ip] = pv
            out[ids, it] = tv
        ip_a, ip_b = names.index("LP_A_p"), names.index("LP_B_p")
        pb = np.clip(out[ids, ip_b], max(p_min, 1e3), p_max * 0.8)
        pa = np.maximum(out[ids, ip_a], pb * 1.02)
        out[ids, ip_a] = np.clip(pa, p_min, p_max)
        out[ids, ip_b] = pb
    return out


def build_local_obs_151(
    u_151: np.ndarray,
    y10_for_rel: np.ndarray,
    vm10_for_rel: np.ndarray,
    extra7_151: np.ndarray,
    extra7_mask: np.ndarray,
    dp2_151: np.ndarray,
    dp2_mask: np.ndarray,
    allowed_rows: np.ndarray,
    config: dict,
    role: str = "test",
    healthy: bool = False,
) -> dict:
    y18 = np.zeros((151, 18), dtype=np.float64)
    m18 = np.zeros((151, 18), dtype=bool)
    y18[:, :9] = y10_for_rel[:, MAIN_Y10_SLOTS_FOR_LOCAL9]
    m18[:, :9] = vm10_for_rel[:, MAIN_Y10_SLOTS_FOR_LOCAL9] & np.isfinite(y18[:, :9])
    y18[:, 9:16] = extra7_151
    m18[:, 9:16] = extra7_mask & np.isfinite(extra7_151)
    y18[:, 16:18] = dp2_151
    m18[:, 16:18] = dp2_mask & np.isfinite(dp2_151)
    m18[~allowed_rows, :] = False
    y18 = clamp_local_obs_for_eos(y18, m18, config)
    y_masked = np.where(m18, y18, np.nan)
    return {
        "role": role,
        "healthy": healthy,
        "t": T_151.copy(),
        "u": np.asarray(u_151, float).reshape(151, 1),
        "y": y_masked,
        "mask": m18,
        "input_names": ["power_demand_MW"],
        "output_names": list(LOCAL_18_NAMES),
        "event_times": [],
    }


def build_or_load_151_relation_gates(meta_records: list[dict], pack: dict, dp_vals: np.ndarray, dp_mask: np.ndarray,
                                     window_s: float = 1000.0) -> dict[float, dict]:
    """Calibrate 151-grid local relation coefficients on 0%-noise healthy TRAIN records and
    noise-matched thresholds on healthy VALIDATION records (0.0 and 0.2)."""
    cache_p = _sp.local("fit") / "cache_refit" / f"relation_gates_151_w{int(window_s)}.json"
    if cache_p.is_file():
        raw = json.loads(cache_p.read_text(encoding="utf-8"))
        return {0.0: raw["0.0"], 0.2: raw["0.2"]}

    cfg = dict(load_config(_sp.local("relations") / "configs" / "c4_final_v006.json"))
    cfg["monitor_mode"] = "observable_zp"
    cfg["relation_window_s"] = float(window_s)

    from c4v011_fit import blocked_row_roles
    fr, sr, cr = blocked_row_roles(T_151)
    allowed = (fr | sr) & ~cr
    m2i = pack["mp_to_idx"]

    def _obs_clean(r):
        i = m2i[r["manifest"]]
        xr = pack["x_raw"][i]
        mk = pack["mask"][i]
        return build_local_obs_151(
            xr[:, :1], xr[:, 1:11], mk[:, 1:11], xr[:, 11:18], mk[:, 11:18],
            dp_vals[i], dp_mask[i], allowed, cfg, role=r["role"], healthy=(r["canon_label"] == "healthy")
        )

    tr_h = [_obs_clean(r) for r in meta_records if r["role"] == "train" and r["canon_label"] == "healthy" and abs(r["noise"]) < 1e-6]
    cal_base = calibrate_relations(tr_h, cfg)
    gates = {}
    for nf in (0.0, 0.2):
        va_h = [_obs_clean(r) for r in meta_records if r["role"] == "validation" and r["canon_label"] == "healthy" and abs(r["noise"] - nf) < 1e-6]
        gates[nf] = calibrate_relation_thresholds(cal_base, va_h, quantile=0.99, noise_fraction=nf)

    assert_writable(cache_p)
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    cache_p.write_text(json.dumps({"0.0": gates[0.0], "0.2": gates[0.2]}, indent=1, default=str), encoding="utf-8")
    return gates


def compute_rel_pen_151(local_obs: dict, gate_doc: dict) -> dict[str, float]:
    """Evaluate local constitutive relations on 151-grid observation; if fewer than 1 complete window
    survives severe dropout, return zero penalties cleanly without crashing."""
    try:
        rel = evaluate_relations(local_obs, gate_doc)
    except ValueError:
        return {cid: 0.0 for cid in CAND_SOURCES}
    return {cid: float(candidate_relation_penalty(src, rel)) for cid, src in CAND_SOURCES.items()}
