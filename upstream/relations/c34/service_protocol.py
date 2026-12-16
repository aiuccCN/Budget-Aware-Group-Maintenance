"""Slow service-age sequences of independent, pre-degraded fast-time records.

Scenario labels remain in the private plan. Shared healthy prefixes and identical
physical records are simulated once, while all sequence memberships are retained.
"""
from copy import deepcopy
import hashlib
import json
import numpy as np
from .scenarios import command_schedule, profile_value


def physical_digest(job):
    keys = ("plant", "duration_s", "warmup_s", "command", "degradation",
            "integration", "preexisting_degradation")
    return hashlib.sha256(json.dumps({k: job.get(k) for k in keys},
                                    sort_keys=True).encode()).hexdigest()


def build_service_cases(config, *, include_extensions=False):
    p = config["protocol"]
    setting = p["c3"]["service_batches"]
    count = int(setting["count"])
    duration = float(setting["record_duration_s"])
    onset = int(setting["degradation_start_batch"])
    profiles = [p["main_profile"]]
    if include_extensions:
        profiles += p["extensions"]["c3_profiles"]
    roles = deepcopy(p["groups"])
    roles["calibration"] = p["healthy_calibration_seeds"]
    cases, sequences, cache = [], [], {}
    for role, seeds in roles.items():
        for seed in seeds:
            for family in p["families"]:
                levels = p.get("test_severities", p["severities"]) if role == "test" else p["severities"]
                variants = [("healthy", 0., None)]
                if role != "calibration":
                    variants += [(s, v, f) for f in profiles for s in p["c3"]["sources"] for v in levels]
                for source, severity, profile in variants:
                    group = "extension" if profile and profile != p["main_profile"] else "core"
                    seqid = f"service_{family}_{seed}_{source}_{profile or 'baseline'}_{round(severity*1000):03d}"
                    sequence = dict(sequence_id=seqid, role=role, group_seed=seed,
                                    family=family, source=source, severity=severity,
                                    profile=profile, experiment_group=group, batches=[])
                    for batch in range(count):
                        # Constant-condition sequences use the same boundary level;
                        # variable-condition sequences change their command history.
                        command_seed = int(seed) if family == "constant" else int(seed)*1000+batch
                        transitions = int(np.random.default_rng(command_seed).integers(3, 8))
                        command = command_schedule(duration, family=family, seed=command_seed,
                                                   transitions=transitions, plant="reheater")
                        degradation = {}
                        if profile:
                            direction = 1 if source.startswith("RH_res") else -1
                            spec = dict(kind=profile, onset_s=onset,
                                        duration_s=count-1-onset, final_factor=1+direction*severity)
                            if profile == "piecewise":
                                span = spec["duration_s"]
                                spec.update(knots_s=[0., span*.5, span],
                                            factors=[1., 1+direction*severity*.2, 1+direction*severity])
                            factor = float(profile_value(batch, spec))
                            if abs(factor-1.) > 1e-12:
                                degradation[source] = dict(kind="constant", onset_s=0.,
                                                           duration_s=duration, final_factor=factor)
                        job = dict(plant="reheater", duration_s=duration,
                                   warmup_s=float(p["c3"]["warmup_s"]), command=command,
                                   degradation=degradation, preexisting_degradation=True,
                                   integration=deepcopy(config["integration"]["reheater"]),
                                   chapter="C3", experiment_group=group, role=role,
                                   family=family, group_seed=seed, batch_index=batch,
                                   service_time=float(batch),
                                   group_id=f"reheater_input_{seed}",
                                   noise_pair_id=f"reheater_input_{seed}_batch_{batch}",
                                   protocol_kind="service_batch")
                        key = physical_digest(job)
                        if key not in cache:
                            job["case_id"] = f"c3b_{family}_{seed}_{key[:16]}"
                            job["physical_history_sha256"] = key
                            # Health prefixes always belong to the core simulation
                            # pool, even when reused by extension sequences.
                            if not degradation:
                                job["experiment_group"] = "core"
                            job["batch_indices"] = []
                            cache[key] = job
                            cases.append(job)
                        elif cache[key]["role"] != role:
                            raise ValueError("Identical physical history crosses data roles")
                        if batch not in cache[key]["batch_indices"]:
                            cache[key]["batch_indices"].append(batch)
                        sequence["batches"].append(dict(batch_index=batch, service_time=float(batch),
                                                        case_id=cache[key]["case_id"]))
                    sequences.append(sequence)
    # Pair every degraded record with the same commanded healthy record.
    healthy = {}
    for case in cases:
        if not case["degradation"]:
            healthy[json.dumps(case["command"], sort_keys=True)] = case["case_id"]
    for case in cases:
        if case["degradation"]:
            key = json.dumps(case["command"], sort_keys=True)
            case["paired_healthy_id"] = healthy[key]
    reference_command=config.get("service_forecasting",{}).get("reference_command")
    if reference_command:
        reference_by_case={}
        for case in list(cases):
            job=deepcopy(case)
            job.update(command=deepcopy(reference_command),role="reference",experiment_group="reference",
                       family="standard_reference",protocol_kind="private_reference",batch_indices=[])
            job.pop("paired_healthy_id",None)
            key=physical_digest(job)
            if key not in cache:
                job.update(case_id="c3_reference_"+key[:20],physical_history_sha256=key,group_id="reference_"+key[:20])
                cache[key]=job;cases.append(job)
            reference_by_case[case["case_id"]]=cache[key]["case_id"]
        for sequence in sequences:
            for batch in sequence["batches"]:
                batch["reference_case_id"]=reference_by_case[batch["case_id"]]
        reference_health=next(c["case_id"] for c in cases if c["experiment_group"]=="reference" and not c["degradation"])
        for case in cases:
            if case["experiment_group"]=="reference" and case["degradation"]:
                case["paired_healthy_id"]=reference_health
    return cases, sequences
