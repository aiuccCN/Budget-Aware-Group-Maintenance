"""Full-history native inverse/forecast interface; importing starts no process.

Calling ``fit`` or ``predict`` is expensive and explicitly executes a prebuilt
Simscape model. The optimizer is local. A successful numerical termination is not a claim of
global identifiability, global optimality, or independent causal validation.

Physical candidate parameters alter constitutive equations. ``sensor_bias_X``
is a separate observation model, expressed in physical units of output X; it
never changes the plant state or its control feedback. Prediction takes known
inputs only; it does not copy any simulator-truth degradation from the template.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import uuid
import os
import time
import socket
from contextlib import contextmanager
from typing import Any, Mapping

import numpy as np
from scipy.optimize import least_squares

from . import native
from .data import json_read, json_write, read_columns, sha256, validate_observation


PHYSICAL = ("RH_heat", "RH_resistance", "RH_res_in", "RH_res_out", "HP_eta", "LP_eta", "LP_flow")
_TEMPLATE_FIELDS = ("plant", "command", "warmup_s", "integration", "preexisting_degradation", "storage_policy", "coupled_control")
_FORBIDDEN = {"truth", "theta_true", "ground_truth", "fault_onset", "source_label", "y_clean", "degradation"}


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    return value


def _fingerprint(value):
    payload = json.dumps(_plain(value), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _safe_suffix(value):
    return re.sub(r"[^A-Za-z0-9_-]", "_", str(value))[:60] or "request"


def _pid_alive(pid):
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return ctypes.get_last_error() == 5
        status = wintypes.DWORD()
        try:
            return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(status))) and status.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


@contextmanager
def _exclusive_cache_lock(path, timeout_s=14400):
    """Wait on a live owner and preserve stale lock metadata before retrying."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    deadline = time.monotonic()+float(timeout_s)
    payload = dict(pid=os.getpid(), host=socket.gethostname(), token=token, created_at=time.time())
    while True:
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
            with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                json.dump(payload, stream)
            break
        except FileExistsError:
            try:
                raw = path.read_text(encoding='utf-8')
                owner = json.loads(raw)
                stale = owner.get('host') == socket.gethostname() and not _pid_alive(owner['pid'])
                if stale and path.read_text(encoding='utf-8') == raw:
                    path.rename(path.with_name(path.name+'.stale_'+uuid.uuid4().hex))
                    continue
            except (OSError, ValueError, KeyError):
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError('Native prediction cache is owned by an active or unresolved process: '+str(path))
            time.sleep(.1)
    try:
        yield
    finally:
        try:
            if json_read(path).get('token') == token:
                path.unlink()
        except FileNotFoundError:
            pass


def _native_code_fingerprint():
    return _fingerprint({
        "native": sha256(Path(native.__file__)),
        "sources": sha256(native.NATIVE / "source_manifest.json"),
        "native_helpers": {p.name: sha256(p) for p in native.NATIVE.glob("*.m")},
        "components": {str(p.relative_to(native.NATIVE)): sha256(p)
                       for p in (native.NATIVE / "source").rglob("*.ssc")},
    })


def _resolve_native_observation_file(directory, columns, chosen=None):
    """Resolve exported observations without reading private diagnostics."""
    import csv
    files = [chosen] if chosen else ["observations.csv", "c2_observations.csv"]
    for name in files:
        if name not in {"observations.csv", "c2_observations.csv"}:
            raise ValueError("Native observations cannot be loaded from a private diagnostics file")
        path = Path(directory) / name
        if not path.is_file():
            continue
        with path.open(encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream))
        if {"t", *columns} <= set(header):
            return name
    raise ValueError("Declared output columns are absent from native observation contracts")


def run_cached_native_job(job, cache_dir, output_columns, *,
                          native_observation_file=None, matlab_executable=None,
                          cache_wait_timeout_s=14400, code_hash=None):
    """Run one physical job once and reuse only checksum-verified successes.

    Readers wait for a live per-job owner. A failed execution remains under
    its unique attempt directory, and a retry creates another directory.
    Labels and destination paths do not affect the physical cache identity.
    """
    normalized = native.validate_job(job)
    columns = list(output_columns)
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("A nonempty distinct exported channel contract is required")
    build_file = native.build_status_path(normalized["plant"], normalized.get("coupled_control"))
    identity = {
        "job": {k: v for k, v in normalized.items() if k not in {"case_id", "output_dir"}},
        "code_hash": code_hash or _native_code_fingerprint(),
        "build_status_sha256": sha256(build_file) if build_file.is_file() else "not_built",
        "output_columns": columns,
    }
    if native_observation_file:
        identity["native_observation_file"] = native_observation_file
    key = _fingerprint(identity)
    root = Path(cache_dir).resolve()
    entry = root / key
    meta_file = entry / "prediction_cache.json"
    with _exclusive_cache_lock(root / "locks" / (key + ".lock"), cache_wait_timeout_s):
        cache_hit = meta_file.is_file()
        if cache_hit:
            meta = json_read(meta_file)
            directory = Path(meta.get("run_dir", str(entry)))
            if meta.get("fingerprint") != key or meta.get("identity") != identity:
                raise RuntimeError("Native cache identity mismatch: " + str(entry))
            status = json_read(directory / "status.json")
            if not status.get("success"):
                raise RuntimeError("Native cache points to an unsuccessful run: " + str(directory))
            if sha256(directory / meta["observation_file"]) != meta["observations_sha256"]:
                raise RuntimeError("Native cached observations changed: " + str(directory))
            if sha256(directory / "job.json") != meta["job_sha256"]:
                raise RuntimeError("Native cached job changed: " + str(directory))
            for name, expected in meta.get("observation_files_sha256", {}).items():
                if sha256(directory / name) != expected:
                    raise RuntimeError("Native cached export changed: " + str(directory / name))
        else:
            directory = entry / "attempts" / uuid.uuid4().hex
            normalized.update(case_id="native_" + key[:32], output_dir=str(directory))
            native.run_job(normalized, execute=True, matlab_executable=matlab_executable)
            observation_file = _resolve_native_observation_file(
                directory, columns, native_observation_file)
            status = json_read(directory / "status.json")
            if not status.get("success"):
                raise RuntimeError("Native solve did not complete: " + str(directory))
            values = read_columns(directory / observation_file, ["t", *columns])
            if not np.isfinite(values).all() or np.any(np.diff(values[:, 0]) <= 0):
                raise RuntimeError("Invalid native prediction trajectory: " + str(directory))
            meta = dict(fingerprint=key, identity=identity, run_dir=str(directory),
                        observation_file=observation_file,
                        observations_sha256=sha256(directory / observation_file),
                        job_sha256=sha256(directory / "job.json"),
                        observation_files_sha256={name: sha256(directory / name)
                            for name in ("observations.csv", "c2_observations.csv")
                            if (directory / name).is_file()})
            pending = entry / ("prediction_cache." + uuid.uuid4().hex + ".json")
            json_write(pending, meta)
            os.replace(pending, meta_file)
    return dict(status, status="complete", output_dir=str(directory),
                observation_file=meta["observation_file"],
                observation_csv=str(directory / meta["observation_file"]),
                job_file=str(directory / "job.json"),
                status_file=str(directory / "status.json"),
                job_sha256=meta["job_sha256"], native_cache_key=key,
                native_cache_hit=cache_hit, simulation_invoked=not cache_hit)


class NativeEstimator:
    """Fit candidate endpoint factors with actual continuous native simulations.

    ``template`` contributes ONLY plant/known command/warmup/integration.
    ``contract`` supplies input_names/output_names and native output_columns.
    ``bounds`` maps physical or sensor_bias_<output_name> parameters to (lo,hi).
    ``config`` options:
      profile_kind: linear (default), smooth, accelerated, or constant;
      profile_onset_s: fixed public hypothesis, default 0;
      onset_grid_s: optional competing *unknown* onset hypotheses using fit data;
      forecast_policy: hold (default) or continue_slope for a linear profile;
      bias_onset_s: observation bias onset hypothesis, default 0;
      max_nfev/ftol/xtol/gtol/diff_step/loss/f_scale: least_squares settings;
      regularization: nonnegative healthy-prior penalty (default 0);
      initial_theta: optional externally calibrated starting parameters.

    There is one shared physical onset hypothesis per candidate. Independent
    source onset identification is a separate extension, not claimed here.
    Use the returned ``parameters`` bundle for forecasts and counterfactuals;
    use restore_parameters() to retain the fitted history and introduce recovery
    only after the declared intervention time. Every branch replays all states.
    """

    def __init__(self, template, contract, output_scale, cache_dir, bounds, config):
        self.template = {k: deepcopy(template[k]) for k in _TEMPLATE_FIELDS if k in template}
        if "plant" not in self.template or "command" not in self.template:
            raise ValueError("Native estimator requires an explicit plant and known command")
        if self.template["plant"] not in native.PARAMETERS:
            raise ValueError("Unsupported plant")
        self.contract = deepcopy(dict(contract))
        self.names = list(self.contract["output_names"])
        self.columns = list(self.contract["output_columns"])
        if len(self.names) != len(self.columns) or len(set(self.names)) != len(self.names):
            raise ValueError("Distinct output names and one native column per output are required")
        self.scale = np.asarray(output_scale, dtype=float)
        if self.scale.shape != (len(self.names),) or not np.isfinite(self.scale).all() or np.any(self.scale <= 0):
            raise ValueError("Positive source-only output scales are required")
        self.cache_dir = Path(cache_dir).resolve()
        self.bounds = deepcopy(dict(bounds or {}))
        self.config = deepcopy(dict(config or {}))
        if self.template.get("preexisting_degradation", False):
            self.config["profile_kind"] = "constant"
            self.config["profile_onset_s"] = 0.
        if _FORBIDDEN & self.config.keys():
            raise ValueError("Simulator truth may not be supplied as estimator configuration")
        kind = self.config.get("profile_kind", "linear")
        if kind not in {"constant", "linear", "smooth", "accelerated"}:
            raise ValueError("Estimator profiles must be constant, linear, smooth, or accelerated")
        if self.config.get("forecast_policy", "hold") not in {"hold", "continue_slope"}:
            raise ValueError("Unknown physical forecast policy")
        if self.config.get("forecast_policy") == "continue_slope" and kind != "linear":
            raise ValueError("continue_slope is defined only for the linear fitted profile")
        self.allowed = [p for p in PHYSICAL if p in native.PARAMETERS[self.template["plant"]]]
        self.bias_names = {f"sensor_bias_{name}": i for i, name in enumerate(self.names)}
        unknown_bounds = set(self.bounds) - set(self.allowed) - set(self.bias_names)
        if unknown_bounds:
            raise ValueError(f"Unknown parameter bounds: {sorted(unknown_bounds)}")
        self._code_hash = _native_code_fingerprint()

    def _pair(self, name):
        if name in self.bias_names:
            width = 5 * self.scale[self.bias_names[name]]
            default = (-width, width)
        elif name in ("RH_resistance", "RH_res_in", "RH_res_out"):
            default = (.5, 3.)
        elif name.endswith("eta"):
            default = (.2, 1 / .9)
        else:
            default = (.2, 1.5)
        pair = np.asarray(self.bounds.get(name, default), float)
        if pair.shape != (2,) or not np.isfinite(pair).all() or pair[0] >= pair[1]:
            raise ValueError(f"Invalid bounds for {name}")
        if name in self.allowed and pair[0] <= 0:
            raise ValueError(f"Physical factors must stay positive: {name}")
        if name.endswith("eta") and pair[1] > 1 / .9 + 1e-12:
            raise ValueError(f"Efficiency bounds exceed physical nominal limit: {name}")
        return float(pair[0]), float(pair[1])

    def _observation(self, observation, *, fitting):
        if _FORBIDDEN & observation.keys():
            raise ValueError(f"Truth may not enter native estimation: {_FORBIDDEN & observation.keys()}")
        # Validation reads only permitted measurements; predict never inspects y.
        if fitting:
            validate_observation(observation)
        t = np.asarray(observation["t"], dtype=float)
        if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0) or t[0] < 0:
            raise ValueError("Prediction times must increase and preserve absolute post-warmup time")
        if t[-1] <= 0:
            raise ValueError("Native solve must cover a positive observation duration")
        if list(observation["output_names"]) != self.names:
            raise ValueError("Output-name order does not match the frozen contract")
        if list(observation["input_names"]) != list(self.contract["input_names"]):
            raise ValueError("Input-name order does not match the frozen contract")
        return t

    def _command(self, observation, horizon):
        # A future plan must provide the complete known input history, not just
        # future points or controller outputs inferred from future measurements.
        c = deepcopy(observation.get("known_command", self.template["command"]))
        t = np.asarray(c["time_s"], float)
        v = np.asarray(c["values"], float)
        if t.ndim != 1 or len(t) < 2 or t[0] != 0 or np.any(np.diff(t) <= 0):
            raise ValueError("Known command must contain complete history starting at zero")
        if v.ndim != 2 or len(v) != len(t) or not np.isfinite(t).all() or not np.isfinite(v).all():
            raise ValueError("Invalid known command grid")
        if t[-1] < horizon:
            raise ValueError("Future input is unknown: supply full-history known_command through horizon")
        interpolation = c.get("interpolation", "linear")
        keep = t < horizon
        if interpolation == "linear":
            last = np.array([np.interp(horizon, t, v[:, i]) for i in range(v.shape[1])])
        elif interpolation == "zoh":
            last = v[np.searchsorted(t, horizon, side="right") - 1]
        else:
            raise ValueError("Known command interpolation must be linear or zoh")
        return {"time_s": np.r_[t[keep], horizon].tolist(),
                "values": np.vstack((v[keep], last)).tolist(),
                "input_names": list(c["input_names"]), "interpolation": interpolation}

    def _bundle(self, theta, onset, fit_end, *, bias_onset_s=None):
        ref_end = float(self.config.get("profile_reference_end_s", fit_end))
        if not self.config.get("collocation_bank_dir") or float(fit_end) > ref_end + 1e-9:
            ref_end = float(fit_end)
        b_onset = float(self.config.get("bias_onset_s", 0.) if bias_onset_s is None else bias_onset_s)
        kind = self.config.get("profile_kind", "linear")
        exp_val = float(self.config.get("profile_exponent", 2.))
        z_fit = float(np.clip((float(fit_end) - float(onset)) / max(ref_end - float(onset), 1e-9), 0., 1.))
        if kind == "smooth":
            shape_fit = 3. * z_fit * z_fit - 2. * z_fit * z_fit * z_fit
        elif kind == "accelerated":
            shape_fit = z_fit ** exp_val
        elif kind == "constant":
            shape_fit = 1.0 if float(fit_end) >= float(onset) else 0.0
        else:
            shape_fit = z_fit
        theta_at_fit_end = {}
        for k, v in theta.items():
            if k in self.allowed:
                theta_at_fit_end[k] = float(1.0 + (float(v) - 1.0) * shape_fit)
            else:
                theta_at_fit_end[k] = float(v)
        return {"schema_version": 1, "theta": dict(theta),
                "theta_at_fit_end": theta_at_fit_end,
                "observed_fit_end_s": float(fit_end),
                "profile": {"kind": kind,
                            "onset_s": float(onset), "fit_end_s": float(ref_end),
                            "exponent": exp_val},
                "forecast_policy": self.config.get("forecast_policy", "hold"),
                "bias_onset_s": b_onset,
                "bias_units": "physical_output_units"}

    def _profiles(self, parameters, horizon):
        theta, profile = parameters["theta"], parameters["profile"]
        onset, end = float(profile["onset_s"]), float(profile["fit_end_s"])
        if onset < 0 or end <= onset:
            raise ValueError("Physical fit interval must end after the public onset hypothesis")
        profiles = {}
        for name in self.allowed:
            endpoint = float(theta.get(name, 1.))
            if endpoint == 1:
                continue
            lo, hi = self._pair(name)
            if not np.isfinite(endpoint) or not lo <= endpoint <= hi:
                raise ValueError(f"Parameter outside physical bounds: {name}")
            if horizon <= onset:
                continue
            kind = profile["kind"]
            if parameters.get("forecast_policy", "hold") == "continue_slope" and horizon > end:
                if kind != "linear":
                    raise ValueError("Slope continuation only supports linear fitted histories")
                rate = (endpoint - 1) / (end - onset)
                limit = hi if rate > 0 else lo
                hit = onset + (limit - 1) / rate
                stop = min(horizon, max(end, hit))
                final = float(np.clip(1 + rate * (stop - onset), lo, hi))
                knots, levels = [0., end - onset], [1., endpoint]
                if stop > end:
                    knots.append(stop - onset); levels.append(final)
                if horizon > stop:
                    knots.append(horizon - onset); levels.append(final)
                profiles[name] = {"kind": "piecewise", "onset_s": onset,
                    "duration_s": knots[-1], "final_factor": levels[-1],
                    "knots_s": knots, "factors": levels}
            else:
                profiles[name] = {"kind": kind, "onset_s": onset,
                    "duration_s": end - onset, "final_factor": endpoint,
                    "exponent": float(profile.get("exponent", 2.))}
        restoration = parameters.get("restoration")
        if restoration:
            time_s = float(restoration["time_s"])
            if time_s <= horizon:
                for name in restoration["parameters"]:
                    if name in profiles:
                        profiles[name]["recovery"] = {"time_s": time_s,
                            "duration_s": float(restoration["duration_s"])}
        return profiles

    def restore_parameters(self, parameters, selected, *, intervention_time_s, recovery_duration_s):
        """Freeze a fitted bundle; preserve all forcing until intervention.

        Smoothly attenuate only selected source departures towards healthy.
        Nonselected source profiles and all known inputs are identical. This
        represents estimated history, not verified simulator ground truth.
        """
        p = deepcopy(parameters.get("parameters", parameters))
        if "restoration" in p:
            raise ValueError("Start restoration branches from the factual bundle")
        names = list(selected)
        if not names or set(names)-set(self.allowed)-set(self.bias_names):
            raise ValueError("Explicit supported restoration parameters required")
        ti, duration = float(intervention_time_s), float(recovery_duration_s)
        if not np.isfinite([ti, duration]).all() or duration <= 0 or ti < p["profile"]["fit_end_s"]:
            raise ValueError("Recovery must follow the fitted history and have positive duration")
        p["restoration"] = dict(parameters=names, time_s=ti, duration_s=duration,
                                factual_bundle_sha256=_fingerprint(p), history_kind="estimated")
        return p

    def _native_curve(self, observation, parameters, horizon):
        bank_dir = self.config.get("collocation_bank_dir")
        if (bank_dir and self.template["plant"] == "coupled"
                and "restoration" not in parameters
                and parameters.get("forecast_policy", "hold") == "hold"
                and parameters["profile"]["kind"] == "smooth"
                and float(horizon) <= 15000.0 + 1e-9):
            from .c4_collocation import CollocationEvaluator
            ev = CollocationEvaluator.load_for_template(bank_dir, self.template)
            return ev.evaluate(
                parameters["theta"],
                float(parameters["profile"]["onset_s"]),
                float(horizon),
                self.columns,
                eta_hp_nominal=self.config.get("eta_hp_nominal"),
            )
        job = deepcopy(self.template)
        job.update(case_id="native_pending", role="inverse_candidate",
                   duration_s=float(horizon), command=self._command(observation, horizon),
                   degradation=self._profiles(parameters, horizon),
                   output_dir=str(self.cache_dir / "unused"))
        if self.config.get('warmup_cache_dir'):
            job['warmup_cache_dir'] = str(Path(self.config['warmup_cache_dir']).resolve())
        if self.config.get('storage_policy') is not None:
            job['storage_policy'] = deepcopy(self.config['storage_policy'])
        root = self.config.get('shared_simulation_cache_dir', self.cache_dir/'native')
        raw_columns = ["PfluidLP" if c == "Z_P" else c for c in self.columns]
        result = run_cached_native_job(job, root, raw_columns,
            native_observation_file=self.contract.get('native_observation_file'),
            matlab_executable=self.config.get('matlab_executable'),
            cache_wait_timeout_s=self.config.get('cache_wait_timeout_s', 14400),
            code_hash=self._code_hash)
        a = read_columns(result['observation_csv'], ['t', *raw_columns])
        if not np.isfinite(a).all() or np.any(np.diff(a[:, 0]) <= 0):
            raise RuntimeError('Invalid native prediction trajectory: '+result['output_dir'])
        ry = a[:, 1:].copy()
        if "Z_P" in self.columns:
            from .c4_relations import ZP_RAW_CHANNELS, compute_zp_series
            eta_hp = self.config.get("eta_hp_nominal")
            if eta_hp is None:
                raise ValueError("eta_hp_nominal required in estimator config when predicting Z_P")
            obs_arr = read_columns(Path(result['output_dir']) / 'observations.csv', ['t', *ZP_RAW_CHANNELS])
            zp_vals = {name: np.interp(a[:, 0], obs_arr[:, 0], obs_arr[:, j + 1]) for j, name in enumerate(ZP_RAW_CHANNELS)}
            zp_cfg = {"assets_manifest": self.config["assets_manifest"]} if self.config.get("assets_manifest") else None
            ry[:, self.columns.index("Z_P")] = compute_zp_series(zp_vals, eta_hp, zp_cfg)
        return a[:, 0], ry, result['native_cache_key']

    def _observation_file(self, directory):
        return _resolve_native_observation_file(directory, self.columns,
            self.contract.get('native_observation_file'))

    def _predict_bundle(self, observation, parameters, *, horizon=None):
        t = np.asarray(observation["t"], float)
        if horizon is None:
            horizon = float(t[-1])
        rt, ry, key = self._native_curve(observation, parameters, horizon)
        if t[0] < rt[0] - 1e-10 or t[-1] > rt[-1] + 1e-10:
            raise ValueError("Prediction request exceeds the simulated full history")
        yhat = np.column_stack([np.interp(t, rt, ry[:, k]) for k in range(ry.shape[1])])
        for name, value in parameters["theta"].items():
            if name not in self.allowed and name not in self.bias_names:
                raise ValueError(f"Unsupported parameter: {name}")
            if name in self.bias_names:
                lo, hi = self._pair(name)
                if not np.isfinite(value) or not lo <= value <= hi:
                    raise ValueError(f"Observation bias outside bounds: {name}")
                effect = np.where(t >= parameters.get("bias_onset_s", 0.), value, 0.)
                recovery = parameters.get("restoration", {})
                if name in recovery.get("parameters", []):
                    z = np.clip((t-recovery["time_s"])/recovery["duration_s"], 0., 1.)
                    effect *= 1-3*z*z+2*z*z*z
                yhat[:, self.bias_names[name]] += effect
        return yhat, key

    def predict(self, observation, parameters, *, suffix="prediction"):
        """Run a full native history and return yhat on the requested time grid.

        Observed y/mask are not read. Future inputs must already be declared in
        the template command or a full-history observation['known_command'].
        Post-history restoration uses restore_parameters(), which retains all
        pre-intervention physical and observation-model history.
        """
        t = self._observation(observation, fitting=False)
        p = deepcopy(dict(parameters))
        if "parameters" in p:
            p = p["parameters"]
        if "theta" not in p:
            # Endpoint-only convenience for the current interval. For a future
            # horizon use the fitted bundle to avoid changing past degradation.
            p = self._bundle(p, float(self.config.get("profile_onset_s", 0.)), float(t[-1]))
        yhat, key = self._predict_bundle(observation, p)
        log = self.cache_dir / "requests" / f"{_safe_suffix(suffix)}_{uuid.uuid4().hex}.json"
        json_write(log, {"kind": "prediction", "parameters": p, "native_cache_key": key,
                         "requested_times_sha256": _fingerprint(t), "n_rows": len(t)})
        return yhat

    def fit(self, observation, candidate):
        """Fit only permitted mask entries; later values never enter residuals.

        The fit result's y_hat covers the complete provided grid. A masked
        future suffix is predicted using the chosen forecast policy after all
        optimization decisions. The returned objective is normalized visible
        data MSE, separate from the optional healthy-prior regularization.
        """
        t = self._observation(observation, fitting=True)
        active = list(candidate.get("active_parameters", []))
        if len(set(active)) != len(active) or set(active) - set(self.allowed) - set(self.bias_names):
            raise ValueError("Candidate contains duplicate or unsupported active parameters")
        y = np.asarray(observation["y"], float)
        mask = np.asarray(observation["mask"], bool) & np.isfinite(y)
        visible_rows = np.flatnonzero(mask.any(axis=1))
        if not len(visible_rows) or mask.sum() < max(2, len(active) + 1):
            raise ValueError("Insufficient visible measurements for the candidate")
        fit_end = float(t[visible_rows[-1]])
        if fit_end <= 0:
            raise ValueError("Visible history must cover a positive duration")
        keep = t <= fit_end
        past = dict(observation)
        for name in ("t", "u", "y", "mask"):
            past[name] = np.asarray(observation[name])[keep]
        past_mask, past_y = mask[keep], y[keep]
        scales = np.broadcast_to(self.scale, past_y.shape)[past_mask]
        baseline = dict.fromkeys(self.allowed, 1.)
        baseline.update({name: 0. for name in active if name in self.bias_names})
        lower, upper = np.array([self._pair(k) for k in active], float).reshape(-1, 2).T
        x0 = np.array([self.config.get("initial_theta", {}).get(k, baseline[k]) for k in active], float)
        if not np.isfinite(x0).all() or np.any(x0 < lower) or np.any(x0 > upper):
            raise ValueError("Initial candidate parameters violate declared bounds")
        xscale = np.array([self.scale[self.bias_names[k]] if k in self.bias_names else 1. for k in active])
        onset_grid = self.config.get("onset_grid_s", [self.config.get("profile_onset_s", 0.)])
        if not any(name in self.allowed for name in active):
            onset_grid = [0.]
        onsets = sorted(set(float(z) for z in onset_grid))
        if not onsets or not np.isfinite(onsets).all():
            raise ValueError("An explicit finite onset hypothesis set is required")
        weight = float(self.config.get("regularization", 0.))
        if not np.isfinite(weight) or weight < 0:
            raise ValueError("regularization must be finite and nonnegative")
        fit_id = f"{_safe_suffix(candidate.get('id', 'candidate'))}_{uuid.uuid4().hex}"
        fit_dir = self.cache_dir / "fits" / fit_id
        fit_dir.mkdir(parents=True, exist_ok=False)
        compact_logs = bool(self.config.get("compact_fit_logs", False))
        bias_onset_grid = self.config.get("bias_onset_grid_s")
        profile_bias_analytically = bias_onset_grid is not None and any(k in self.bias_names for k in active)
        bias_onsets = (
            sorted(set(float(z) for z in bias_onset_grid if float(z) < fit_end))
            if profile_bias_analytically
            else [float(self.config.get("bias_onset_s", 0.))]
        )
        if not bias_onsets:
            bias_onsets = [0.0]
        active_phys = [k for k in active if k in self.allowed] if profile_bias_analytically else active
        active_bias = [k for k in active if k in self.bias_names] if profile_bias_analytically else []
        opt_idx = [active.index(k) for k in active_phys]
        opt_lower = lower[opt_idx]
        opt_upper = upper[opt_idx]
        opt_x0 = x0[opt_idx]
        opt_xscale = xscale[opt_idx]
        past_t = np.asarray(past["t"], dtype=float)
        context = {"candidate": {"id": candidate.get("id"), "active_parameters": active},
                   "observation_fingerprint": _fingerprint({"t": t, "mask": mask,
                       "visible_y": y[mask], "output_names": self.names}),
                   "fit_end_s": fit_end, "onset_grid_s": onsets,
                   "bias_onset_grid_s": bias_onsets, "config": self.config,
                   "code_hash": self._code_hash, "optimizer": "local scipy least_squares"}
        json_write(fit_dir / "request.json", context)
        evaluations, trials = [], []
        best = None
        for onset in onsets:
            if onset < 0 or onset >= fit_end:
                trials.append({"onset_s": onset, "status": "invalid_fit_interval"})
                continue
            successful = 0
            best_sample = None
            nres = int(past_mask.sum()) + (len(active) if weight else 0)

            def unpack(x_opt):
                theta = dict(baseline)
                theta.update(zip(active_phys, map(float, x_opt)))
                return self._bundle(theta, onset, fit_end)

            def residual(x_opt):
                nonlocal successful, best_sample
                base_params = unpack(x_opt)
                record = {"onset_s": onset, "theta": dict(base_params["theta"])}
                try:
                    pred_phys, key = self._predict_bundle(past, base_params, horizon=fit_end)
                    if active_bias:
                        best_b_cost = None
                        best_b_onset = bias_onsets[0]
                        best_b_vals = {}
                        best_pred = pred_phys
                        for bo in bias_onsets:
                            cur_pred = pred_phys.copy()
                            cur_b = {}
                            reg_b_sum = 0.0
                            for bk in active_bias:
                                j = self.bias_names[bk]
                                lo_b, hi_b = self._pair(bk)
                                sj = self.scale[j]
                                a_rows = past_mask[:, j] & (past_t >= bo)
                                n_a = int(a_rows.sum())
                                if n_a > 0:
                                    b_hat = float(np.sum(past_y[a_rows, j] - pred_phys[a_rows, j]) / (n_a + weight))
                                    b_hat = float(np.clip(b_hat, lo_b, hi_b))
                                else:
                                    b_hat = 0.0
                                cur_b[bk] = b_hat
                                if b_hat != 0.0:
                                    cur_pred[past_t >= bo, j] += b_hat
                                if weight:
                                    reg_b_sum += weight * ((b_hat / sj) ** 2)
                            rr_try = (cur_pred[past_mask] - past_y[past_mask]) / scales
                            cost_try = float(np.sum(rr_try ** 2)) + reg_b_sum
                            if best_b_cost is None or cost_try < best_b_cost:
                                best_b_cost = cost_try
                                best_b_onset = bo
                                best_b_vals = cur_b
                                best_pred = cur_pred
                        full_theta = dict(base_params["theta"])
                        full_theta.update(best_b_vals)
                        parameters = self._bundle(full_theta, onset, fit_end, bias_onset_s=best_b_onset)
                        pred = best_pred
                        record["theta"] = dict(parameters["theta"])
                        record["bias_onset_s"] = float(best_b_onset)
                    else:
                        parameters = base_params
                        pred = pred_phys
                    rr = (pred[past_mask] - past_y[past_mask]) / scales
                    if not np.isfinite(rr).all():
                        raise RuntimeError("Nonfinite native residual")
                    successful += 1
                    record.update(status="valid", cache_key=key, data_mse=float(np.mean(rr ** 2)))
                    if weight:
                        x_full = np.array([parameters["theta"][k] for k in active], dtype=float)
                        prior = np.array([baseline[k] for k in active], dtype=float)
                        rr = np.r_[rr, np.sqrt(weight) * (x_full - prior) / xscale]
                    selection_cost = float(np.sum(rr ** 2))
                    if best_sample is None or selection_cost < best_sample['selection_cost']:
                        best_sample = dict(selection_cost=selection_cost, objective=record['data_mse'],
                                           parameters=parameters, native_cache_key=key)
                except (RuntimeError, ValueError, OSError) as exc:
                    record.update(status="failed", error=str(exc))
                    # Failed simulations are explicit rejected likelihoods.
                    # Numerical termination on this constant penalty is NOT success.
                    rr = np.full(nres, float(self.config.get("failure_residual", 1e6)))
                evaluations.append(record)
                if not compact_logs:
                    json_write(fit_dir / f"evaluation_{len(evaluations):05d}.json", record)
                return rr

            try:
                if active_phys:
                    result = least_squares(residual, opt_x0, bounds=(opt_lower, opt_upper), x_scale=opt_xscale,
                        max_nfev=int(self.config.get("max_nfev", 40)),
                        ftol=float(self.config.get("ftol", 1e-5)),
                        xtol=float(self.config.get("xtol", 1e-5)),
                        gtol=float(self.config.get("gtol", 1e-5)),
                        diff_step=float(self.config.get("diff_step", 1e-3)),
                        loss=self.config.get("loss", "linear"),
                        f_scale=float(self.config.get("f_scale", 1.)))
                    x = result.x
                    optim = {"success": bool(result.success), "status_code": int(result.status),
                             "message": str(result.message), "nfev": int(result.nfev),
                             "optimality": float(result.optimality), "cost": float(result.cost)}
                    if not successful:
                        trials.append({"onset_s": onset, "status": "native_failed", "optimizer": optim})
                        continue
                else:
                    x = np.empty(0)
                    residual(x)
                    msg = "analytical_bias_profile_over_healthy" if active_bias else "fixed healthy/null hypothesis"
                    optim = {"success": successful > 0, "message": msg, "nfev": 1}
                    if not successful:
                        trials.append({"onset_s": onset, "status": "native_failed", "optimizer": optim})
                        continue
                if best_sample is None:
                    trials.append({"onset_s": onset, "status": "no_finite_evaluation", "optimizer": optim})
                    continue
                trial_status = "complete" if optim['success'] else "completed_budget"
                trial = dict(best_sample, onset_s=onset, status=trial_status, optimizer=optim,
                             optimization_converged=bool(optim['success']),
                             evaluation_budget_exhausted=optim.get('status_code') == 0,
                             successful_native_evaluations=successful)
                trials.append(trial)
                if best is None or trial["selection_cost"] < best["selection_cost"]:
                    best = trial
            except (RuntimeError, ValueError, OSError) as exc:
                trials.append({"onset_s": onset, "status": "failed", "error": str(exc)})
        if best is None:
            answer = {"theta": baseline, "parameters": None, "y_hat": np.full_like(y, np.nan),
                      "status": "failed", "success": False, "objective": float("inf"),
                      "trials": trials, "fit_directory": str(fit_dir), "n_evaluations": len(evaluations)}
        else:
            try:
                yhat, key = self._predict_bundle(observation, best["parameters"])
                answer = {"theta": best["parameters"]["theta"], "parameters": best["parameters"],
                          "y_hat": yhat, "status": best['status'], "success": True,
                          "candidate_evaluable": True,
                          "optimization_converged": best['optimization_converged'],
                          "evaluation_budget_exhausted": best['evaluation_budget_exhausted'],
                          "objective": best["objective"], "optimizer": best["optimizer"],
                          "native_cache_key": key, "trials": trials,
                          "fit_directory": str(fit_dir), "n_evaluations": len(evaluations),
                          "physical_parameter_count": sum(k in self.allowed for k in active),
                          "bias_parameter_count": sum(k in self.bias_names for k in active),
                          "onset_hypothesis_count": len(onsets), "global_optimum_claimed": False,
                          "selection_rule": "lowest finite fitted objective within the declared budget"}
            except (RuntimeError, ValueError, OSError) as exc:
                answer = {"theta": best["parameters"]["theta"], "parameters": best["parameters"],
                          "y_hat": np.full_like(y, np.nan), "status": "prediction_failed",
                          "success": False, "objective": best["objective"], "error": str(exc),
                          "trials": trials, "fit_directory": str(fit_dir), "n_evaluations": len(evaluations)}
        # data.json_write preserves failed/nonfinite quantities as JSON null.
        json_write(fit_dir / "fit_result.json", {k: v for k, v in answer.items() if k != "y_hat"})
        return answer
