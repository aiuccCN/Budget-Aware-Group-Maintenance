"""Explicit native preparation/execution. Importing this module starts nothing.

All case times are seconds after warmup. By default one solve includes both;
an explicit warmup cache continues physical states with provenance recorded.
An execute=True call is an execution request, never a probe or a dry run.
"""
from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys
_base = str(_Path(__file__).resolve().parents[2])
if _base not in _sys.path:
    _sys.path.insert(0, _base)
import simulation_paths as _sp


import copy
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import uuid
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
NATIVE = _sp.local("relations","native")
PARAMETERS = {"reheater": {"RH_heat", "RH_resistance", "RH_res_in", "RH_res_out"},
              "coupled": {"RH_heat", "RH_resistance", "RH_res_in", "RH_res_out", "HP_eta", "LP_eta", "LP_flow"}}
INPUT_NAMES = {"reheater": ["pA_Pa", "TA_K", "pB_Pa", "Tf_K"],
               "coupled": ["power_demand_MW"]}
KINDS = {"constant", "linear", "smooth", "accelerated", "piecewise"}


def build_status_path(plant: str, coupled_control: Mapping[str, Any] | None = None) -> Path:
    """Resolve the immutable native topology selected by the public job."""
    if plant != "coupled":
        return NATIVE / "built" / plant / "build_status.json"
    control = coupled_control or json.loads((NATIVE / "control_design.json").read_text(encoding="utf-8"))
    slots = {"condenser_boiler_cascade_v1": "coupled",
             "condenser_buffer_dual_pump_v2": "coupled_buffer",
             "condenser_buffer_pressure_v3": "coupled_pressure"}
    return NATIVE / "built" / slots[control["scheme"]] / "build_status.json"


def _finite(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name}: boolean is not a physical number")
    v = float(value)
    if not math.isfinite(v) or (positive and v <= 0):
        raise ValueError(f"{name}: finite {'positive ' if positive else ''}number required")
    return v


def validate_job(job: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize a JSON-only native job without file writes."""
    j = copy.deepcopy(dict(job))
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", str(j.get("case_id", ""))):
        raise ValueError("case_id must contain 1-100 letters, digits, underscores or hyphens")
    if not isinstance(j.get("role"), str) or not j["role"]:
        raise ValueError("An explicit data role is required")
    plant = j.get("plant")
    if plant not in PARAMETERS:
        raise ValueError("plant must be reheater or coupled")
    if plant == "coupled":
        control = j.get("coupled_control", json.loads((NATIVE / "control_design.json").read_text(encoding="utf-8")))
        if control.get("scheme") in ("condenser_buffer_dual_pump_v2", "condenser_buffer_pressure_v3"):
            required = {"condenser_setpoint", "boiler_nominal", "condensate_nominal_kg_s",
                        "condensate_pump_min", "condensate_pump_max", "condenser_kp",
                        "condenser_ki", "antiwindup_gain", "pump_lag_s", "buffer_volume_m3",
                        "buffer_initial_level", "buffer_initial_pressure_MPa"}
            if control["scheme"] == "condenser_buffer_pressure_v3":
                required |= {"pressure_setpoint_MPa", "furnace_nominal_C", "furnace_min_C",
                             "furnace_max_C", "pressure_kp_C_per_MPa", "pressure_ki_C_per_MPa_s",
                             "pressure_antiwindup_gain", "furnace_lag_s"}
            if set(control) != required | {"scheme"}:
                raise ValueError("Incomplete or unknown coupled_control fields")
            for key in required:
                control[key] = _finite(control[key], "coupled_control." + key)
            for key in ("condenser_setpoint", "boiler_nominal", "buffer_initial_level"):
                if not 0.01 < control[key] < 0.99:
                    raise ValueError("Liquid fraction setting outside physical limits")
            for key in ("condenser_kp", "condenser_ki", "antiwindup_gain", "pump_lag_s",
                        "buffer_volume_m3", "buffer_initial_pressure_MPa"):
                if control[key] <= 0:
                    raise ValueError("Positive buffer and controller parameters required")
            if not control["condensate_pump_min"] == 0 < control["condensate_nominal_kg_s"] < control["condensate_pump_max"]:
                raise ValueError("Invalid condensate pump limits")
            if control["boiler_nominal"] != 0.7:
                raise ValueError("Preserve original boiler level setpoint")
            if control["scheme"] == "condenser_buffer_pressure_v3":
                if not 0 < control["furnace_min_C"] < control["furnace_nominal_C"] <= control["furnace_max_C"] <= 1500:
                    raise ValueError("Furnace limits must preserve original maximum heating temperature")
                for key in ("pressure_setpoint_MPa", "pressure_kp_C_per_MPa", "pressure_ki_C_per_MPa_s",
                            "pressure_antiwindup_gain", "furnace_lag_s"):
                    if control[key] <= 0:
                        raise ValueError("Positive pressure control settings required")
        elif control.get("scheme") == "condenser_boiler_cascade_v1":
            required = {"condenser_setpoint", "boiler_nominal", "boiler_min", "boiler_max",
                        "outer_kp", "outer_ki", "antiwindup_gain", "pump_min", "pump_max", "pump_margin"}
            if set(control) != required | {"scheme"}:
                raise ValueError("Incomplete or unknown coupled_control fields")
            for key in required:
                control[key] = _finite(control[key], "coupled_control." + key)
            if not (0.01 < control["boiler_min"] < control["boiler_nominal"] < control["boiler_max"] < 0.99):
                raise ValueError("Boiler reference must stay within physical liquid fraction limits")
            if not (0.01 < control["condenser_setpoint"] < 0.99):
                raise ValueError("Condenser reference must stay within physical liquid fraction limits")
            if any(control[k] <= 0 for k in ("outer_kp", "outer_ki", "antiwindup_gain", "pump_margin")):
                raise ValueError("Positive controller gains and guard margin required")
            if not (control["pump_min"] == 0 and control["pump_max"] == 2 and control["pump_margin"] < 1):
                raise ValueError("Preserve the existing native feedwater pump range 0 to 2 kg/s")
        else:
            raise ValueError("Unknown coupled inventory control scheme")
        j["coupled_control"] = control
    j["duration_s"] = _finite(j["duration_s"], "duration_s", positive=True)
    j["warmup_s"] = _finite(j.get("warmup_s", 0), "warmup_s")
    if j["warmup_s"] < 0:
        raise ValueError("warmup_s must be nonnegative")
    output = Path(j["output_dir"]).expanduser()
    if not output.is_absolute():
        raise ValueError("output_dir must be absolute")
    j["output_dir"] = str(output.resolve())
    if j.get("warmup_cache_dir"):
        cache = Path(j["warmup_cache_dir"]).expanduser()
        if not cache.is_absolute():
            raise ValueError("warmup_cache_dir must be absolute")
        j["warmup_cache_dir"] = str(cache.resolve())
    c = j["command"]
    if c.get("input_names") != INPUT_NAMES[plant]:
        raise ValueError(f"Expected command.input_names={INPUT_NAMES[plant]}")
    t = [_finite(x, "command.time_s") for x in c["time_s"]]
    if len(t) < 2 or t[0] != 0 or t[-1] != j["duration_s"] or any(b <= a for a, b in zip(t, t[1:])):
        raise ValueError("Command times must strictly increase from 0 to duration_s")
    v = [[_finite(x, "command.values", positive=True) for x in row] for row in c["values"]]
    if len(v) != len(t) or any(len(row) != len(INPUT_NAMES[plant]) for row in v):
        raise ValueError("command.values must have shape (len(time_s), len(input_names))")
    c.update(time_s=t, values=v, interpolation=c.get("interpolation", "linear"))
    if c["interpolation"] not in {"linear", "zoh"}:
        raise ValueError("command.interpolation must be linear or zoh")
    if plant == "reheater" and any(row[0] <= row[2] for row in v):
        raise ValueError("Reheater boundary requires pA_Pa > pB_Pa")
    j.setdefault("degradation", {})
    if not isinstance(j.get("preexisting_degradation", False), bool):
        raise ValueError("preexisting_degradation must be boolean")
    j["preexisting_degradation"] = j.get("preexisting_degradation", False)
    for key, p in j["degradation"].items():
        if key not in PARAMETERS[plant]:
            raise ValueError(f"Unsupported physical parameter for {plant}: {key}")
        if p.get("kind") not in KINDS:
            raise ValueError(f"Unsupported degradation kind: {p.get('kind')}")
        p["onset_s"] = _finite(p.get("onset_s", 0), "onset_s")
        if not 0 <= p["onset_s"] <= j["duration_s"]:
            raise ValueError("onset_s must lie within the observation interval")
        if j["preexisting_degradation"]:
            if p["kind"] != "constant" or p["onset_s"] != 0:
                raise ValueError("Preexisting batch degradation requires constant profiles with onset_s=0")
            p["preexisting"] = True
        elif p.get("preexisting", False):
            raise ValueError("Set preexisting_degradation at job level")
        p["duration_s"] = _finite(p.get("duration_s", 1), "profile duration", positive=True)
        p["final_factor"] = _finite(p["final_factor"], "final_factor", positive=True)
        p["exponent"] = _finite(p.get("exponent", 2), "exponent", positive=True)
        if p["exponent"] < 1:
            raise ValueError("Acceleration exponent must be >= 1")
        if p["kind"] == "piecewise":
            kt = [_finite(x, "knots_s") for x in p["knots_s"]]
            kv = [_finite(x, "factors", positive=True) for x in p["factors"]]
            if len(kt) < 2 or len(kt) != len(kv) or kt[0] != 0 or any(b <= a for a, b in zip(kt, kt[1:])):
                raise ValueError("piecewise knots_s must increase from 0; factors must match")
            if kv[0] != 1 or not math.isclose(kv[-1], p["final_factor"], rel_tol=1e-12):
                raise ValueError("piecewise factors must start at 1 and end at final_factor")
            if not math.isclose(kt[-1], p["duration_s"], rel_tol=1e-12):
                raise ValueError("piecewise final knot must equal profile duration_s")
            p.update(knots_s=kt, factors=kv)
        if "recovery" in p:
            recovery = p["recovery"]
            recovery["time_s"] = _finite(recovery["time_s"], "recovery.time_s")
            recovery["duration_s"] = _finite(recovery["duration_s"], "recovery.duration_s", positive=True)
            if not 0 <= recovery["time_s"] <= j["duration_s"]:
                raise ValueError("Recovery must start within the observation interval")
        # Bound by actual nominal efficiency 0.9 in the source model.
        fs = p.get("factors", [1, p["final_factor"]])
        if key.endswith("eta") and max(fs) > 1 / 0.9:
            raise ValueError("Requested factor would make nominal efficiency exceed one")
    defaults = ({"solver": "ode15s", "relative_tolerance": 1e-6,
                 "absolute_tolerance": 1e-8, "max_step_s": .001, "timeout_s": 3600,
                 "output_step_s": .0035} if plant == "reheater" else
                {"solver": "VariableStepAuto", "relative_tolerance": 1e-3,
                 "absolute_tolerance": 1e-3, "max_step_s": 5., "timeout_s": 7200,
                 "output_step_s": 10.})
    supplied = j.get("integration", {})
    if set(supplied) - set(defaults) - {"warmup_max_step_s", "initial_step_s", "min_step_violation_limit"}:
        raise ValueError(f"Unknown integration options: {set(supplied) - set(defaults)}")
    defaults.update(supplied)
    defaults["warmup_max_step_s"] = supplied.get("warmup_max_step_s", defaults["max_step_s"])
    defaults["min_step_violation_limit"] = supplied.get("min_step_violation_limit", 32)
    if defaults["solver"] not in {"ode15s", "ode23t", "ode23tb", "VariableStepAuto"}:
        raise ValueError("Choose an explicit supported stiff native solver")
    for name in set(defaults) - {"solver"}:
        defaults[name] = _finite(defaults[name], name, positive=True)
    if not defaults['min_step_violation_limit'].is_integer():
        raise ValueError('min_step_violation_limit must be an integer')
    j["integration"] = defaults
    policy = dict(save_native_simout=True, save_raw_signals=True, save_failed_simout=True)
    requested = j.get('storage_policy', {})
    if not isinstance(requested, dict) or set(requested) - set(policy):
        raise ValueError('Unknown native storage policy')
    if any(not isinstance(value, bool) for value in requested.values()):
        raise ValueError('Native storage policy values must be boolean')
    policy.update(requested)
    j['storage_policy'] = policy
    j["schema_version"] = 1
    return j


def _quote_matlab(path: Path) -> str:
    return "'" + str(path).replace("'", "''") + "'"


def _executable(value: str | Path | None) -> str:
    if value is not None:
        return str(value)
    return json.loads((NATIVE / "source_manifest.json").read_text(encoding="utf-8"))["matlab_executable"]


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def build_native(plant: str, *, execute: bool = False,
                 matlab_executable: str | Path | None = None) -> dict[str, Any]:
    """Return a compilation plan; build models only with execute=True."""
    if plant not in PARAMETERS:
        raise ValueError("Unknown plant")
    command = f"addpath({_quote_matlab(NATIVE)}); c34_build_native('{plant}');"
    argv = [_executable(matlab_executable), "-batch", command]
    result = {"status": "planned", "plant": plant, "argv": argv,
              "status_file": str(build_status_path(plant))}
    if execute:
        cp = subprocess.run(argv, cwd=NATIVE, check=False, shell=False)
        status_path = Path(result["status_file"])
        if status_path.is_file():
            result.update(json.loads(status_path.read_text(encoding="utf-8")))
        if cp.returncode or not result.get("success", False):
            raise RuntimeError(f"Native build failed; inspect {status_path}")
        result["status"] = "built"
    return result


def run_job(job: Mapping[str, Any], *, execute: bool = False,
            matlab_executable: str | Path | None = None) -> dict[str, Any]:
    """Prepare an immutable job and argv; optionally execute a prebuilt model.

    Reusing identical prepared jobs is allowed; any status from a simulation,
    including failure, prevents replacement. Build is never triggered here.
    """
    j = validate_job(job)
    dr = Path(j["output_dir"])
    status_path = dr / "status.json"
    if status_path.exists() or (dr / "execution.started").exists():
        raise FileExistsError(f"Preserve existing attempted case: {dr}")
    if dr.exists() and any(p.name not in {"job.json", "execution_plan.json"} for p in dr.iterdir()):
        raise FileExistsError(f"Preserve existing files in case destination: {dr}")
    dr.mkdir(parents=True, exist_ok=True)
    jf = dr / "job.json"
    if jf.exists():
        if json.loads(jf.read_text(encoding="utf-8")) != j:
            raise FileExistsError(f"Prepared case has different settings: {jf}")
    else:
        _write_json(jf, j)
    command = f"addpath({_quote_matlab(NATIVE)}); c34_run_job({_quote_matlab(jf)});"
    argv = [_executable(matlab_executable), "-batch", command]
    result = {"status": "prepared", "output_dir": str(dr),
              "observation_csv": str(dr / "observations.csv"), "status_file": str(status_path),
              "job_file": str(jf), "argv": argv, "simulation_invoked": False,
              "job_sha256": hashlib.sha256(jf.read_bytes()).hexdigest()}
    if j["plant"] == "coupled":
        result["c2_observation_csv"] = str(dr / "c2_observations.csv")
    _write_json(dr / "execution_plan.json", result)
    if not execute:
        return result
    build_status = build_status_path(j["plant"],j.get("coupled_control"))
    if not build_status.exists() or not json.loads(build_status.read_text(encoding="utf-8")).get("success"):
        raise RuntimeError("Model not built. Call build_native(plant, execute=True) explicitly first.")
    # Atomic reservation prevents concurrent use of the same destination.
    with (dr / "execution.started").open("x", encoding="utf-8") as f:
        f.write(result["job_sha256"] + "\n")
    with (dr / "matlab.log").open("w", encoding="utf-8") as log:
        try:
            cp = subprocess.run(argv, cwd=NATIVE, stdout=log, stderr=subprocess.STDOUT,
                                check=False, shell=False)
        except OSError as exc:
            _write_json(status_path, {"status": "launch_failed", "success": False,
                                     "simulation_invoked": False, "error": str(exc)})
            raise
    if not status_path.exists():
        _write_json(status_path, {"status": "process_failed", "success": False,
                                 "simulation_invoked": "unknown", "returncode": cp.returncode,
                                 "error": "MATLAB exited without a runner status"})
    result.update(json.loads(status_path.read_text(encoding="utf-8")))
    if cp.returncode or not result.get("success", False):
        raise RuntimeError(f"Native case failed or incomplete; inspect {status_path}")
    result["status"] = "complete"
    return result


def run_jobs(jobs, *, execute: bool = False,
             matlab_executable: str | Path | None = None) -> dict[str, Any]:
    """Prepare independent jobs; optionally run them in one MATLAB process.

    Cases keep distinct output directories and cold starts. Failed cases are
    preserved and do not prevent later cases from running. No build is implied.
    """
    normalized = [validate_job(job) for job in jobs]
    if not normalized or len({j['output_dir'] for j in normalized}) != len(normalized):
        raise ValueError('A nonempty batch requires distinct output directories')
    if len({j['case_id'] for j in normalized}) != len(normalized):
        raise ValueError('Batch case identifiers must be distinct')
    plans = [run_job(job, execute=False, matlab_executable=matlab_executable) for job in normalized]
    if not execute:
        return {'status': 'prepared', 'simulation_invoked': False, 'cases': plans}
    for built in {build_status_path(j['plant'],j.get('coupled_control')) for j in normalized}:
        if not built.is_file() or not json.loads(built.read_text(encoding='utf-8')).get('success'):
            raise RuntimeError(f'Build {built.parent.name} explicitly before batch execution')
    batch_dir = NATIVE / 'batches' / uuid.uuid4().hex
    batch_dir.mkdir(parents=True, exist_ok=False)
    status_file = batch_dir / 'status.json'
    batch_file = batch_dir / 'batch.json'
    _write_json(batch_file, {'job_files': [p['job_file'] for p in plans], 'status_file': str(status_file)})
    reserved = []
    try:
        for p in plans:
            marker = Path(p['output_dir']) / 'execution.started'
            with marker.open('x', encoding='utf-8') as stream:
                stream.write(p['job_sha256'] + '\n')
            reserved.append(p)
    except OSError as exc:
        for p in reserved:
            _write_json(Path(p['status_file']), {'status': 'batch_reservation_failed', 'success': False,
                'simulation_invoked': False, 'error': str(exc)})
        raise
    command = f"addpath({_quote_matlab(NATIVE)}); c34_run_batch({_quote_matlab(batch_file)});"
    argv = [_executable(matlab_executable), '-batch', command]
    _write_json(batch_dir / 'execution_plan.json', {'argv': argv, 'cases': plans})
    try:
        with (batch_dir / 'matlab.log').open('w', encoding='utf-8') as log:
            result = subprocess.run(argv, cwd=NATIVE, stdout=log, stderr=subprocess.STDOUT,
                                    check=False, shell=False)
        returncode = result.returncode
    except OSError as exc:
        returncode = None
        _write_json(status_file, {'status': 'launch_failed', 'success': False,
                                 'simulation_invoked': False, 'error': str(exc)})
    cases = []
    for plan in plans:
        target = Path(plan['status_file'])
        if not target.is_file():
            _write_json(target, {'status': 'batch_process_failed', 'success': False,
                'simulation_invoked': 'unknown', 'error': 'No runner status; inspect batch log'})
        case = dict(plan)
        case.update(json.loads(target.read_text(encoding='utf-8')))
        cases.append(case)
    return {'status': 'complete' if all(c.get('success') for c in cases) else 'partial_or_failed',
            'success': all(c.get('success') for c in cases), 'returncode': returncode,
            'batch_dir': str(batch_dir), 'status_file': str(status_file), 'cases': cases}
