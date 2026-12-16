"""Causality-preserving Simscape forward collocation bank for Chapter 4 inverse search.

Every knot in a ``(group_seed, family)`` bank is a genuine continuous native Simscape
trajectory on ``[0, 15000 s]`` driven ONLY by the known public ``power_demand_MW``
command and public unaligned onset/severity collocation knots (zero overlap with
the private generating onset ``5000 s / 6600 s`` or severities ``{0.05, 0.10, 0.15,
0.22, 0.30}``). All ``[0, 20000 s]`` counterfactual restoration branches bypass
this module and execute 100% direct native Simscape simulations.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator

from .c4_relations import ZP_RAW_CHANNELS, hp_isentropic_work, _readout
from .data import json_read, json_write, read_columns, sha256

REFERENCE_END_S = 15000.0
PUBLIC_ONSET_GRID_S = (2250.0, 4500.0, 6750.0)
PROFILE_KIND = "smooth"

DECREASE_1D_SIM_KNOTS = (0.64, 0.712, 0.784, 0.856, 0.928)
INCREASE_1D_SIM_KNOTS = (1.072, 1.144, 1.216, 1.288, 1.36)
DUAL_2D_INTERIOR_KNOTS = (0.64, 0.76, 0.88)

SINGLE_DECREASE_SOURCES = ("RH_heat", "LP_eta", "LP_flow")
SINGLE_INCREASE_SOURCES = ("RH_resistance",)
DUAL_PAIRS = (("RH_heat", "LP_eta"), ("LP_flow", "LP_eta"))

C2_BASE_COLUMNS = (
    "pR", "TR", "pLPin", "TLPin", "pLPout",
    "pC", "LC", "mLPin", "PfluidLP", "TC",
)
BANK_EXTRA_COLUMNS = ("load_power_W", "W_HP_isen")
BANK_ALL_COLUMNS = C2_BASE_COLUMNS + BANK_EXTRA_COLUMNS

_BANK_MEMORY_CACHE: dict[tuple[str, str], "CollocationEvaluator"] = {}


def clip_command(command: dict, duration_s: float = REFERENCE_END_S) -> dict:
    """Truncate a full-history command schedule causally to ``[0, duration_s]``."""
    t = np.asarray(command["time_s"], dtype=float)
    v = np.asarray(command["values"], dtype=float)
    duration = float(duration_s)
    if t[0] != 0.0 or np.any(np.diff(t) <= 0) or t[-1] < duration - 1e-9:
        raise ValueError("Command schedule must start at 0 and cover duration_s")
    keep = t < duration - 1e-9
    interp_mode = command.get("interpolation", "linear")
    if interp_mode == "linear":
        v_end = [float(np.interp(duration, t, v[:, j])) for j in range(v.shape[1])]
    elif interp_mode == "zoh":
        idx = int(np.searchsorted(t, duration, side="right") - 1)
        v_end = v[idx].tolist()
    else:
        raise ValueError(f"Unsupported command interpolation: {interp_mode}")
    out = deepcopy(command)
    out["time_s"] = [*t[keep].tolist(), duration]
    out["values"] = [*v[keep].tolist(), v_end]
    return out


def group_bank_stem(family: str, group_seed: int, *, include_hp_eta: bool = False) -> str:
    suffix = "_hp" if include_hp_eta else ""
    return f"bank_{family}_{int(group_seed)}{suffix}"


def _command_fingerprint(command_15k: dict, coupled_control: dict | None) -> str:
    payload = json.dumps(
        {"command_15k": command_15k, "coupled_control": coupled_control or {}},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _knot_tag(val: float) -> str:
    return f"{int(round(val * 1000)):04d}"


def _job_ready(run_dir: Path) -> bool:
    status_file = run_dir / "status.json"
    if not status_file.is_file():
        return False
    try:
        st = json_read(status_file)
    except Exception:
        return False
    return (
        bool(st.get("success"))
        and (run_dir / "c2_observations.csv").is_file()
        and (run_dir / "observations.csv").is_file()
    )


def build_group_collocation_jobs(
    healthy_case: dict,
    bank_dir: str | Path,
    *,
    include_hp_eta: bool = False,
    warmup_cache_dir: str | Path | None = None,
) -> tuple[list[dict], list[dict]]:
    """Return ``(all_knot_specs, pending_jobs)`` for one ``(group_seed, family)``."""
    if healthy_case.get("degradation"):
        raise ValueError("build_group_collocation_jobs requires a healthy template case")
    bank_root = Path(bank_dir).resolve()
    seed = int(healthy_case["group_seed"])
    family = str(healthy_case["family"])
    runs_root = bank_root / "knot_runs" / f"{family}_{seed}"

    base_job = {
        "plant": "coupled",
        "family": family,
        "group_seed": seed,
        "role": "collocation_forward_knot",
        "duration_s": REFERENCE_END_S,
        "warmup_s": float(healthy_case["warmup_s"]),
        "command": clip_command(healthy_case["command"], REFERENCE_END_S),
        "integration": deepcopy(healthy_case["integration"]),
        "storage_policy": {
            "save_native_simout": False,
            "save_raw_signals": False,
            "save_failed_simout": True,
        },
    }
    if "coupled_control" in healthy_case:
        base_job["coupled_control"] = deepcopy(healthy_case["coupled_control"])
    wdir = warmup_cache_dir or healthy_case.get("warmup_cache_dir")
    if wdir:
        base_job["warmup_cache_dir"] = str(Path(wdir).resolve())

    dec_sources = list(SINGLE_DECREASE_SOURCES) + (["HP_eta"] if include_hp_eta else [])
    all_specs: list[dict] = []
    pending: list[dict] = []

    for onset in PUBLIC_ONSET_GRID_S:
        dur = float(REFERENCE_END_S - onset)
        otag = f"o{int(round(onset)):04d}"
        # 1D decrease knots
        for src in dec_sources:
            for k in DECREASE_1D_SIM_KNOTS:
                cid = f"colloc_{family}_{seed}_{otag}_{src}_{_knot_tag(k)}"
                rdir = runs_root / cid
                job = deepcopy(base_job)
                job.update(
                    case_id=cid,
                    output_dir=str(rdir),
                    degradation={
                        src: {
                            "kind": PROFILE_KIND,
                            "onset_s": float(onset),
                            "duration_s": dur,
                            "final_factor": float(k),
                            "exponent": 2.0,
                        }
                    },
                )
                spec = {"kind": "1d", "onset_s": float(onset), "source": src, "knot": float(k), "job": job}
                all_specs.append(spec)
                if not _job_ready(rdir):
                    pending.append(job)
        # 1D increase knots
        for src in SINGLE_INCREASE_SOURCES:
            for k in INCREASE_1D_SIM_KNOTS:
                cid = f"colloc_{family}_{seed}_{otag}_{src}_{_knot_tag(k)}"
                rdir = runs_root / cid
                job = deepcopy(base_job)
                job.update(
                    case_id=cid,
                    output_dir=str(rdir),
                    degradation={
                        src: {
                            "kind": PROFILE_KIND,
                            "onset_s": float(onset),
                            "duration_s": dur,
                            "final_factor": float(k),
                            "exponent": 2.0,
                        }
                    },
                )
                spec = {"kind": "1d", "onset_s": float(onset), "source": src, "knot": float(k), "job": job}
                all_specs.append(spec)
                if not _job_ready(rdir):
                    pending.append(job)
        # 2D interior knots
        for s1, s2 in DUAL_PAIRS:
            for k1 in DUAL_2D_INTERIOR_KNOTS:
                for k2 in DUAL_2D_INTERIOR_KNOTS:
                    cid = f"colloc_{family}_{seed}_{otag}_{s1}_{_knot_tag(k1)}__{s2}_{_knot_tag(k2)}"
                    rdir = runs_root / cid
                    job = deepcopy(base_job)
                    job.update(
                        case_id=cid,
                        output_dir=str(rdir),
                        degradation={
                            s1: {
                                "kind": PROFILE_KIND,
                                "onset_s": float(onset),
                                "duration_s": dur,
                                "final_factor": float(k1),
                                "exponent": 2.0,
                            },
                            s2: {
                                "kind": PROFILE_KIND,
                                "onset_s": float(onset),
                                "duration_s": dur,
                                "final_factor": float(k2),
                                "exponent": 2.0,
                            },
                        },
                    )
                    spec = {
                        "kind": "2d",
                        "onset_s": float(onset),
                        "pair": (s1, s2),
                        "knots": (float(k1), float(k2)),
                        "job": job,
                    }
                    all_specs.append(spec)
                    if not _job_ready(rdir):
                        pending.append(job)
    return all_specs, pending


def _extract_12ch_curve(run_dir: Path, readout_obj) -> tuple[np.ndarray, np.ndarray]:
    """Read ``[0, 15000 s]`` 10 C2 channels + ``(load_power_W, W_HP_isen)``."""
    c2_arr = read_columns(run_dir / "c2_observations.csv", ["t", *C2_BASE_COLUMNS])
    keep = c2_arr[:, 0] <= REFERENCE_END_S + 1e-9
    t = c2_arr[keep, 0]
    y10 = c2_arr[keep, 1:]
    obs_arr = read_columns(run_dir / "observations.csv", ["t", *ZP_RAW_CHANNELS])
    obs_keep = obs_arr[:, 0] <= REFERENCE_END_S + 1e-9
    if not np.allclose(t, obs_arr[obs_keep, 0], atol=1e-9):
        raise ValueError(f"Mismatched time grids in {run_dir}")
    zp_vals = {name: obs_arr[obs_keep, j + 1] for j, name in enumerate(ZP_RAW_CHANNELS)}
    w_hp = hp_isentropic_work(
        zp_vals["Super_p_I"],
        zp_vals["Super_T_I"],
        zp_vals["HP_A_p"],
        zp_vals["HP_B_p"],
        zp_vals["HP_mdot_A"],
        readout=readout_obj,
    )
    load_w = 1e6 * zp_vals["load_power_MW"]
    y12 = np.column_stack([y10, load_w, w_hp])
    if not np.isfinite(y12).all():
        raise RuntimeError(f"Nonfinite trajectory in {run_dir}")
    return t, y12


def compile_group_bank(
    healthy_case: dict,
    bank_dir: str | Path,
    *,
    assets_manifest: str | Path | None = None,
    include_hp_eta: bool = False,
) -> dict:
    """Compile completed knot runs + healthy trajectory into ``bank_<family>_<seed>.npz``."""
    bank_root = Path(bank_dir).resolve()
    bank_root.mkdir(parents=True, exist_ok=True)
    all_specs, pending = build_group_collocation_jobs(
        healthy_case, bank_root, include_hp_eta=include_hp_eta
    )
    if pending:
        raise RuntimeError(
            f"Cannot compile bank for ({healthy_case['family']}, {healthy_case['group_seed']}): "
            f"{len(pending)} knot simulations still pending"
        )
    ro = _readout({"assets_manifest": assets_manifest} if assets_manifest else {})
    healthy_dir = Path(healthy_case["output_dir"])
    if not _job_ready(healthy_dir):
        raise RuntimeError(f"Healthy trajectory missing or incomplete: {healthy_dir}")
    t_ref, y_healthy = _extract_12ch_curve(healthy_dir, ro)

    dec_sources = list(SINGLE_DECREASE_SOURCES) + (["HP_eta"] if include_hp_eta else [])
    arrays: dict[str, np.ndarray] = {
        "t": t_ref,
        "healthy": y_healthy,
        "onsets": np.asarray(PUBLIC_ONSET_GRID_S, dtype=float),
        "decrease_knots": np.asarray([*DECREASE_1D_SIM_KNOTS, 1.0], dtype=float),
        "increase_knots": np.asarray([1.0, *INCREASE_1D_SIM_KNOTS], dtype=float),
        "dual_knots": np.asarray([*DUAL_2D_INTERIOR_KNOTS, 1.0], dtype=float),
    }

    by_1d: dict[tuple[float, str, float], Path] = {}
    by_2d: dict[tuple[float, str, str, float, float], Path] = {}
    for sp in all_specs:
        rdir = Path(sp["job"]["output_dir"])
        if sp["kind"] == "1d":
            by_1d[(sp["onset_s"], sp["source"], sp["knot"])] = rdir
        else:
            s1, s2 = sp["pair"]
            k1, k2 = sp["knots"]
            by_2d[(sp["onset_s"], s1, s2, k1, k2)] = rdir

    for onset in PUBLIC_ONSET_GRID_S:
        otag = f"o{int(round(onset)):04d}"
        for src in dec_sources:
            stack = []
            for k in DECREASE_1D_SIM_KNOTS:
                tk, yk = _extract_12ch_curve(by_1d[(onset, src, k)], ro)
                if not np.allclose(tk, t_ref, atol=1e-9):
                    raise ValueError("Collocation knot time grid mismatch")
                stack.append(yk)
            stack.append(y_healthy)
            arrays[f"s1d_{otag}_{src}"] = np.stack(stack, axis=0)
        for src in SINGLE_INCREASE_SOURCES:
            stack = [y_healthy]
            for k in INCREASE_1D_SIM_KNOTS:
                tk, yk = _extract_12ch_curve(by_1d[(onset, src, k)], ro)
                if not np.allclose(tk, t_ref, atol=1e-9):
                    raise ValueError("Collocation knot time grid mismatch")
                stack.append(yk)
            arrays[f"s1d_{otag}_{src}"] = np.stack(stack, axis=0)
        for s1, s2 in DUAL_PAIRS:
            grid = np.empty((len(DUAL_2D_INTERIOR_KNOTS), len(DUAL_2D_INTERIOR_KNOTS), len(t_ref), len(BANK_ALL_COLUMNS)), dtype=float)
            for i, k1 in enumerate(DUAL_2D_INTERIOR_KNOTS):
                for j, k2 in enumerate(DUAL_2D_INTERIOR_KNOTS):
                    tk, yk = _extract_12ch_curve(by_2d[(onset, s1, s2, k1, k2)], ro)
                    if not np.allclose(tk, t_ref, atol=1e-9):
                        raise ValueError("Collocation 2D knot time grid mismatch")
                    grid[i, j] = yk
            arrays[f"s2d_int_{otag}_{s1}__{s2}"] = grid

    stem = group_bank_stem(healthy_case["family"], healthy_case["group_seed"], include_hp_eta=include_hp_eta)
    npz_path = bank_root / f"{stem}.npz"
    np.savez_compressed(npz_path, **arrays)
    cmd_15k = clip_command(healthy_case["command"], REFERENCE_END_S)
    manifest = {
        "schema_version": 1,
        "family": str(healthy_case["family"]),
        "group_seed": int(healthy_case["group_seed"]),
        "include_hp_eta": bool(include_hp_eta),
        "reference_end_s": REFERENCE_END_S,
        "public_onset_grid_s": list(PUBLIC_ONSET_GRID_S),
        "profile_kind": PROFILE_KIND,
        "decrease_knots": [*DECREASE_1D_SIM_KNOTS, 1.0],
        "increase_knots": [1.0, *INCREASE_1D_SIM_KNOTS],
        "dual_interior_knots": list(DUAL_2D_INTERIOR_KNOTS),
        "columns": list(BANK_ALL_COLUMNS),
        "command_fingerprint": _command_fingerprint(cmd_15k, healthy_case.get("coupled_control")),
        "npz_file": npz_path.name,
        "npz_sha256": sha256(npz_path),
        "knot_simulation_count": len(all_specs),
        "zero_alignment_with_private_truth": True,
    }
    manifest_path = bank_root / f"{stem}.json"
    json_write(manifest_path, manifest)
    return manifest


class CollocationEvaluator:
    """In-memory Boolean-sum PCHIP evaluator with exact nested-model consistency."""

    def __init__(self, npz_path: Path, manifest: dict):
        self.npz_path = Path(npz_path).resolve()
        self.manifest = deepcopy(manifest)
        self.npz_sha256 = str(manifest["npz_sha256"])
        if sha256(self.npz_path) != self.npz_sha256:
            raise RuntimeError(f"Collocation bank SHA-256 mismatch: {self.npz_path}")
        with np.load(self.npz_path) as data:
            self.t = np.asarray(data["t"], dtype=float)
            self.healthy = np.asarray(data["healthy"], dtype=float)
            self.onsets = tuple(float(x) for x in data["onsets"])
            dec_knots = np.asarray(data["decrease_knots"], dtype=float)
            inc_knots = np.asarray(data["increase_knots"], dtype=float)
            self.dual_knots = np.asarray(data["dual_knots"], dtype=float)
            self._pchip_1d: dict[tuple[float, str], PchipInterpolator] = {}
            self._pchip_2d_int_ax0: dict[tuple[float, str, str], PchipInterpolator] = {}

            sources_1d = list(SINGLE_DECREASE_SOURCES) + list(SINGLE_INCREASE_SOURCES)
            if manifest.get("include_hp_eta"):
                sources_1d.append("HP_eta")

            for onset in self.onsets:
                otag = f"o{int(round(onset)):04d}"
                for src in sources_1d:
                    arr = np.asarray(data[f"s1d_{otag}_{src}"], dtype=float)
                    knots = inc_knots if src in SINGLE_INCREASE_SOURCES else dec_knots
                    self._pchip_1d[(onset, src)] = PchipInterpolator(knots, arr, axis=0, extrapolate=True)
                for s1, s2 in DUAL_PAIRS:
                    interior = np.asarray(data[f"s2d_int_{otag}_{s1}__{s2}"], dtype=float)
                    n_int = len(self.dual_knots) - 1
                    # Pure interaction residual: zero along theta_1 == 1 and theta_2 == 1 edges!
                    delta_grid = np.zeros(
                        (len(self.dual_knots), len(self.dual_knots), len(self.t), len(BANK_ALL_COLUMNS)),
                        dtype=float,
                    )
                    p1 = self._pchip_1d[(onset, s1)]
                    p2 = self._pchip_1d[(onset, s2)]
                    y1_at = p1(self.dual_knots[:n_int])  # (3, T, 12)
                    y2_at = p2(self.dual_knots[:n_int])  # (3, T, 12)
                    for i in range(n_int):
                        for j in range(n_int):
                            delta_grid[i, j] = interior[i, j] - y1_at[i] - y2_at[j] + self.healthy
                    self._pchip_2d_int_ax0[(onset, s1, s2)] = PchipInterpolator(
                        self.dual_knots, delta_grid, axis=0, extrapolate=True
                    )

    @classmethod
    def load_for_template(cls, bank_dir: str | Path, template: dict) -> "CollocationEvaluator":
        bank_root = Path(bank_dir).resolve()
        cmd_15k = clip_command(template["command"], REFERENCE_END_S)
        fp = _command_fingerprint(cmd_15k, template.get("coupled_control"))
        matched_manifest = None
        matched_json = None
        for jf in sorted(bank_root.glob("bank_*.json")):
            m = json_read(jf)
            if m.get("command_fingerprint") == fp:
                # Prefer include_hp_eta=True bank when both exist
                if matched_manifest is None or (m.get("include_hp_eta") and not matched_manifest.get("include_hp_eta")):
                    matched_manifest = m
                    matched_json = jf
        if matched_manifest is None or matched_json is None:
            raise FileNotFoundError(
                f"No compiled collocation bank in {bank_root} matches command fingerprint {fp[:16]}"
            )
        npz_path = matched_json.parent / matched_manifest["npz_file"]
        cache_key = (str(npz_path.resolve()), str(matched_manifest["npz_sha256"]))
        if cache_key not in _BANK_MEMORY_CACHE:
            _BANK_MEMORY_CACHE[cache_key] = cls(npz_path, matched_manifest)
        return _BANK_MEMORY_CACHE[cache_key]

    def evaluate(
        self,
        theta: dict[str, float],
        onset_s: float,
        horizon_s: float,
        output_columns: list[str] | tuple[str, ...],
        *,
        eta_hp_nominal: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, str]:
        horizon = float(horizon_s)
        if horizon > REFERENCE_END_S + 1e-9:
            raise ValueError(f"CollocationEvaluator supports horizon <= {REFERENCE_END_S}, got {horizon}")
        active = {k: float(v) for k, v in theta.items() if k in (*SINGLE_DECREASE_SOURCES, *SINGLE_INCREASE_SOURCES, "HP_eta") and abs(float(v) - 1.0) > 1e-14}
        if not active:
            curve12 = self.healthy
            key_tag = f"colloc_healthy_{self.npz_sha256[:16]}"
        else:
            onset_match = next((o for o in self.onsets if abs(o - float(onset_s)) < 1e-6), None)
            if onset_match is None:
                raise ValueError(f"Onset {onset_s} not in public collocation grid {self.onsets}")
            if len(active) == 1:
                src, val = next(iter(active.items()))
                if (onset_match, src) not in self._pchip_1d:
                    raise KeyError(f"Source {src} not compiled in collocation bank {self.npz_path.name}")
                curve12 = self._pchip_1d[(onset_match, src)](val)
                key_tag = f"colloc1d_{self.npz_sha256[:12]}_{int(onset_match)}_{src}_{val:.6f}"
            elif len(active) == 2:
                pair_found = None
                for s1, s2 in DUAL_PAIRS:
                    if set(active.keys()) == {s1, s2}:
                        pair_found = (s1, s2)
                        break
                if pair_found is None:
                    raise KeyError(f"Dual physical pair {sorted(active)} not in registered 2D collocation pairs")
                s1, s2 = pair_found
                v1, v2 = active[s1], active[s2]
                y1 = self._pchip_1d[(onset_match, s1)](v1)
                y2 = self._pchip_1d[(onset_match, s2)](v2)
                slice_ax0 = self._pchip_2d_int_ax0[(onset_match, s1, s2)](v1)
                delta_int = PchipInterpolator(self.dual_knots, slice_ax0, axis=0, extrapolate=True)(v2)
                curve12 = self.healthy + (y1 - self.healthy) + (y2 - self.healthy) + delta_int
                key_tag = f"colloc2d_{self.npz_sha256[:12]}_{int(onset_match)}_{s1}_{v1:.6f}_{s2}_{v2:.6f}"
            else:
                raise ValueError(f"CollocationEvaluator supports at most 2 physical sources, got {sorted(active)}")

        keep = self.t <= horizon + 1e-9
        t_out = self.t[keep]
        c_slice = curve12[keep]
        col_indices = []
        out_cols = []
        for col in output_columns:
            if col == "Z_P":
                if eta_hp_nominal is None:
                    raise ValueError("eta_hp_nominal is required in estimator config when predicting Z_P")
                idx_load = BANK_ALL_COLUMNS.index("load_power_W")
                idx_whp = BANK_ALL_COLUMNS.index("W_HP_isen")
                out_cols.append(c_slice[:, idx_load] - float(eta_hp_nominal) * c_slice[:, idx_whp])
            else:
                idx = BANK_ALL_COLUMNS.index(col)
                out_cols.append(c_slice[:, idx])
        return t_out, np.column_stack(out_cols), key_tag
