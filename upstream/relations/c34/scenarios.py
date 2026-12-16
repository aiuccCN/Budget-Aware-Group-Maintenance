"""Declare paired experiments without simulating a plant or reading test outputs."""
from __future__ import annotations
from copy import deepcopy
from itertools import combinations
import numpy as np


PARAMETERS = ("RH_heat", "RH_resistance", "RH_res_in", "RH_res_out", "HP_eta", "LP_eta", "LP_flow")


def profile_value(t, spec):
    """Dimensionless physical multiplier; only the native generator uses truth."""
    t = np.asarray(t, float)
    kind = spec.get("kind", "constant")
    start = float(spec.get("onset_s", 0.0))
    duration = float(spec.get("duration_s", 1.0))
    final = float(spec.get("final_factor", 1.0))
    if duration <= 0 or final <= 0:
        raise ValueError("Positive duration and physical multiplier required")
    x = np.clip((t - start) / duration, 0.0, 1.0)
    if kind == "constant":
        shape = np.ones_like(t) if spec.get("preexisting", False) else (t >= start).astype(float)
    elif kind == "linear":
        shape = x
    elif kind == "smooth":
        shape = x * x * (3 - 2 * x)
    elif kind == "accelerated":
        shape = x ** float(spec.get("exponent", 2.0))
    elif kind == "saturating":
        rate = float(spec.get("rate", 3.0))
        if rate <= 0:
            raise ValueError("Saturation rate must be positive")
        shape = -np.expm1(-rate * x) / -np.expm1(-rate)
    elif kind == "piecewise":
        knots = np.asarray(spec["knots_s"], float)
        values = np.asarray(spec["factors"], float)
        if len(knots) != len(values) or knots[0] != 0 or np.any(np.diff(knots) <= 0):
            raise ValueError("Piecewise profile requires ordered seconds from onset")
        return np.interp(t-start, knots, values, left=1.0, right=values[-1])
    elif kind == "recovery":
        # Explicit maintenance / reversible-operation control, never pooled with
        # irreversible deterioration when imposing a monotonic tracking prior.
        recovery_start = float(spec.get("recovery_start_s", start + duration))
        recovery_duration = float(spec.get("recovery_duration_s", duration * .25))
        if recovery_duration <= 0:
            raise ValueError("Recovery duration must be positive")
        shape = x * (1 - np.clip((t - recovery_start) / recovery_duration, 0, 1))
    else:
        raise ValueError(f"Unknown physical profile {kind}")
    return 1.0 + (final - 1.0) * shape


def command_schedule(duration_s, *, family, level=1.15, seed=0, transitions=6, plant="coupled"):
    """Continuous ramps followed by plateaus; end point is held, never repeated."""
    if plant == "reheater":
        rng = np.random.default_rng(seed)
        meanp, drop = rng.uniform(.99,1.01)*1.006e6, rng.uniform(.95,1.05)*1882
        base = np.array([meanp+drop/2, 600+rng.uniform(-6,6), meanp-drop/2, 1773+rng.uniform(-40,40)])
        time, values, events = [0.], [base.tolist()], []
        if family == "variable":
            for onset in np.linspace(duration_s*.08, duration_s*.8, transitions):
                pressure, drop = rng.uniform(.98, 1.02)*1.006e6, rng.uniform(.9, 1.1)*1882
                target = [pressure+drop/2, 600+rng.uniform(-18,18), pressure-drop/2, 1773+rng.uniform(-120,120)]
                time.extend([float(onset), float(onset+duration_s*.01)])
                values.extend([values[-1], target]); events.append(float(onset))
        elif family != "constant":
            raise ValueError("Unknown operating family")
        time.append(float(duration_s)); values.append(values[-1])
        return dict(time_s=time, values=values, event_times=events,
                    input_names=["pA_Pa", "TA_K", "pB_Pa", "Tf_K"], interpolation="linear")
    if family == "constant":
        level = float(level+np.random.default_rng(seed).uniform(-.001,.001))
        return dict(time_s=[0.0, float(duration_s)], values=[[level], [level]],
                    input_names=["power_demand_MW"], event_times=[])
    if family != "variable":
        raise ValueError("Only constant and variable operating families are defined")
    rng = np.random.default_rng(seed)
    points = np.linspace(duration_s * .08, duration_s * .80, transitions)
    time, values, events = [0.0], [[level]], []
    current = level
    for onset in points:
        target = float(rng.uniform(1.10, 1.20))
        ramp = float(rng.uniform(.01, .035) * duration_s)
        time.extend([float(onset), float(onset + ramp)])
        values.extend([[current], [target]])
        current = target
        events.append(float(onset))
    time.append(float(duration_s)); values.append([current])
    return dict(time_s=time, values=values, input_names=["power_demand_MW"], event_times=events)


def build_case_plan(config, *, suite="core"):
    """Health, source and sensor variants share one group/split and input history.

    Returns job descriptions only. The independent source truth lives under
    `degradation` in native jobs; observation publication excludes it entirely.
    """
    design = config["design"]
    if suite not in design["suites"]:
        raise ValueError(f"Unknown suite {suite}")
    selected = design["suites"][suite]
    plant = selected.get("plant", "coupled")
    duration, warmup = selected["duration_s"], selected["warmup_s"]
    sources = selected["sources"]
    source_sets = [tuple(s) for s in selected.get("source_sets", [(s,) for s in sources])]
    if any(not s or len(set(s)) != len(s) or set(s)-set(sources) for s in source_sets):
        raise ValueError("Explicit source sets must be nonempty unique subsets of sources")
    if selected.get("double_sources") and "source_sets" not in selected:
        source_sets.extend(combinations(sources, 2))
    records = []
    for role, seeds in design["group_seeds"].items():
        for seed in seeds:
            for family in selected.get("families", ["constant", "variable"]):
                gid = f"{plant}_{family}_{seed}"
                levels = selected.get("constant_levels_by_role", {}).get(role,
                    [1.125, 1.175] if role == "test" else design.get("constant_levels_MW", [1.15]))
                command = command_schedule(duration, family=family, seed=seed,
                                           level=levels[seed % len(levels)], plant=plant)
                common = dict(group_id=gid, role=role, plant=plant, duration_s=duration,
                              family=family, group_seed=seed,
                              warmup_s=warmup, command=command, integration=config["integration"][plant],
                              storage_policy=dict(config.get('native_storage_policy', {})))
                if plant == "coupled" and config.get("coupled_control") is not None:
                    common["coupled_control"] = deepcopy(config["coupled_control"])
                if config.get('native_warmup_cache_dir'):
                    common['warmup_cache_dir'] = str(config['native_warmup_cache_dir'])
                healthy = dict(common, case_id=f"{suite}_{gid}_healthy", degradation={})
                records.append(healthy)
                for profile in selected["profiles"]:
                    for severity in selected.get("severities_by_role", {}).get(role, selected["severities"]):
                        for source_set in source_sets:
                            onset = duration * design.get("onset_fraction", .25)
                            specs = {}
                            for position, source in enumerate(source_set):
                                direction = 1 if source in {"RH_resistance", "RH_res_in", "RH_res_out"} else -1
                                specs[source] = dict(kind=profile,
                                    onset_s=onset + position * duration * design.get("double_source_lag_fraction", .08),
                                    duration_s=duration * design.get("degradation_fraction", .5),
                                    final_factor=1 + direction * severity)
                                if profile == "piecewise":
                                    span = specs[source]["duration_s"]
                                    specs[source].update(knots_s=[0., span*.5, span],
                                        factors=[1., 1+direction*severity*.2, 1+direction*severity])
                            name = "_".join(source_set)
                            records.append(dict(common, case_id=f"{suite}_{gid}_{name}_{profile}_{int(round(severity*1000))}",
                                                degradation=specs, paired_healthy_id=healthy["case_id"]))
    # Verify the actual physical input/parameter history rather than trusting
    # a differently named row. Identical histories cannot cross dataset roles.
    import hashlib, json
    roles = {}
    for record in records:
        key = hashlib.sha256(json.dumps({k:record[k] for k in
            ("plant","duration_s","warmup_s","command","degradation","coupled_control") if k in record},
            sort_keys=True).encode()).hexdigest()
        if key in roles and roles[key] != record["role"]:
            raise ValueError("Identical physical history crosses dataset roles")
        roles[key] = record["role"]
        record["physical_history_sha256"] = key
    return records


def measurement_variants(config, suite="core"):
    design = config["design"]["suites"][suite]
    for noise in design.get("noise_fractions", [0, .2]):
        seeds = config["design"]["noise_seeds"] if noise else [config["design"]["noise_seeds"][0]]
        for seed in seeds:
            for stride in design.get("sampling_strides", [1, 10]):
                for fault in design.get("sensor_cases", [None]):
                    yield dict(noise_fraction=noise, noise_seed=seed, stride=stride, sensor_case=fault)


def sensor_corruption(times, names, spec, scales):
    """Record-side faults; cannot be used to generate a physical source label."""
    t = np.asarray(times, float)
    values = np.zeros((len(t), len(names)))
    channel = names.index(spec["channel"])
    level = float(spec["scale_units"]) * float(scales[channel])
    onset = float(spec["onset_s"])
    if spec["kind"] == "bias":
        values[t >= onset, channel] = level
    elif spec["kind"] == "drift":
        values[:, channel] = level * np.clip((t - onset) / spec["duration_s"], 0, 1)
    elif spec["kind"] == "pulse":
        values[(t >= onset) & (t <= onset + spec["duration_s"]), channel] = level
    else:
        raise ValueError("Unknown sensor corruption")
    return values


def counterfactual_job(original_job, fitted_profiles, restore_sources, *, suffix):
    """Same external command and real controller, with named sources restored.

    Used for model-based explanation AFTER inference. Unknown source schedules
    from the original truth job are replaced entirely, never partly copied.
    """
    job = deepcopy(original_job)
    job["degradation"] = {k: deepcopy(v) for k, v in fitted_profiles.items() if k not in restore_sources}
    job["case_id"] = original_job["case_id"] + "_cf_" + suffix
    job["role"] = "counterfactual"
    job["counterfactual_restored_sources"] = list(restore_sources)
    return job
