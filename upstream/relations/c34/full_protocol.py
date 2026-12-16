"""Frozen, non-executing C3/C4 physical/observation/task protocol builder.

Physical histories, corrupted observations and numerical fits have separate
counts. Test data never supply the healthy reference. Building this DAG reads
configuration only; it never invokes a solver or loads an observation CSV.
"""
from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys
_base = str(_Path(__file__).resolve().parents[2])
if _base not in _sys.path:
    _sys.path.insert(0, _base)
import simulation_paths as _sp

from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from .data import json_read, json_write, sha256
from .scenarios import build_case_plan
from .native import validate_job

ROOT = Path(__file__).resolve().parents[1]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode()).hexdigest()


def merge(base, patch):
    out = deepcopy(base)
    for key, value in patch.items():
        out[key] = merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else deepcopy(value)
    return out


def implementation_snapshot(source_root=None):
    """Hash executable package sources and the external-asset registry.

    Relative paths make the inventory readable; both added/removed source
    files and modified bytes change the fingerprint. No numerical code runs.
    """
    source_root=Path(source_root or ROOT).resolve()
    files=set((source_root/"c34").glob("*.py"))
    files.update((source_root/"native").glob("*.m"))
    files.update((source_root/"native/source").rglob("*.ssc"))
    files.update([source_root/"c34/full_protocol.py"])
    control_declaration = source_root/"native/control_design.json"
    if control_declaration.is_file():
        files.add(control_declaration)
    missing=[str(p.relative_to(source_root)) for p in files if not p.is_file()]
    if missing: raise FileNotFoundError("Implementation inventory missing required file: "+str(missing))
    records=[dict(path=p.relative_to(source_root).as_posix(),sha256=sha256(p))
             for p in sorted(files,key=lambda p:p.relative_to(source_root).as_posix())]
    for key in ("configs/c2_assets.json", "native/control_design.json"):
        p = _sp.local("relations", key)
        if p.is_file():
            records.append(dict(path=key, sha256=sha256(p)))
    return dict(implementation_sha256=digest(records),implementation_sources=records)


def validate_implementation(plan, source_root=None):
    current=implementation_snapshot(source_root)
    if (current["implementation_sha256"]!=plan.get("implementation_sha256") or
            current["implementation_sources"]!=plan.get("implementation_sources")):
        raise ValueError("Frozen implementation or asset registry changed; create a new plan/output directory before execution")
    library_integrity = plan.get("coupled_library_integrity", {})
    if library_integrity and library_integrity != plan["configuration"].get("frozen_coupled_asset_hashes"):
        raise ValueError("P5 coupled asset hashes differ from the frozen task configuration")
    for path, expected in library_integrity.items():
        if not Path(path).is_file() or sha256(path) != expected:
            raise ValueError("Frozen P5 coupled library or topology changed: " + path)
    return True


def load_config(path=None):
    path = Path(path or _sp.local("relations","configs","full_experiment.json")).resolve()
    declaration = json_read(path)
    cfg = merge(json_read(path.parent/declaration["base_config"]), declaration.get("overrides", {}))
    # Candidate dictionaries are replaced, not recursively merged with legacy HP.
    cfg["localization"]["source_parameters"] = deepcopy(declaration["overrides"]["localization"]["source_parameters"])
    cfg["execution_scope"] = deepcopy(declaration["overrides"]["execution_scope"])
    cfg["protocol"] = declaration["protocol"]
    cfg["assets_manifest"] = _sp.local("relations", "configs", "c2_assets.json").as_posix()
    cfg["protocol_schema_version"] = declaration["schema_version"]
    cfg["status"] = "PREPARED_NOT_EXECUTED"
    cfg["design"]["group_seeds"] = deepcopy(cfg["protocol"]["groups"])
    cfg["design"]["noise_seeds"] = list(cfg["protocol"]["noise_seeds"])
    if cfg["protocol"]["c3"].get("service_batches"):
        from .scenarios import command_schedule
        cfg.setdefault("service_forecasting",{})["reference_command"]=command_schedule(
            8.,family="variable",seed=900001,transitions=5,plant="reheater")
    return cfg


def _suite(cfg, chapter, profiles, severities, sources=None):
    p = cfg["protocol"]; s = deepcopy(p[chapter.lower()])
    s.update(plant="reheater" if chapter == "C3" else "coupled", families=p["families"],
             profiles=profiles, severities=severities)
    if sources is not None:
        s["sources"] = sources; s["source_sets"] = [[name] for name in sources]
        s.pop("severities_by_role", None)
    return s


def build_protocol(config, destination, *, include_extensions=False):
    cfg = deepcopy(config); p = cfg["protocol"]; root = Path(destination).resolve()
    chapters = tuple(p.get("chapters", ("C3", "C4")))
    if not chapters or len(set(chapters)) != len(chapters) or set(chapters) - {"C3", "C4"}:
        raise ValueError("protocol.chapters must contain distinct C3/C4 chapter names")
    cfg['localization']['native_fit']['warmup_cache_dir']=str(root/'warmup_cache')
    cache_base=p.get('execution_storage',{}).get('native_prediction_cache_base')
    cache_root=Path(cache_base).resolve()/root.name if cache_base else root
    cfg['localization']['native_fit']['shared_simulation_cache_dir']=str(cache_root/'native_prediction_cache')
    if p.get('c4',{}).get('use_collocation_bank',False):
        cfg['localization']['native_fit']['collocation_bank_dir']=str(
            Path(p['c4'].get('collocation_bank_dir') or (cache_root/'c4_collocation_banks')).resolve())
        cfg.setdefault('c4',{})['c2_fit_cache_dir']=str((cache_root/'c4_c2_fit_cache').resolve())
    cases, observations, tasks = [], [], []
    service_sequences = []
    sources = [(chapter, "core", _suite(cfg, chapter, [p["main_profile"]], p["severities"]))
               for chapter in chapters]
    if include_extensions:
        if "C3" in chapters:
            sources.append(("C3", "extension", _suite(cfg, "C3", p["extensions"]["c3_profiles"], p["severities"])))
        if "C4" in chapters:
            sources.append(("C4", "extension", _suite(cfg, "C4", [p["main_profile"]], p["extensions"]["c4_hp_severities"], ["HP_eta"])))
    if "C3" in chapters and p["c3"].get("service_batches"):
        from .service_protocol import build_service_cases
        cases, service_sequences = build_service_cases(cfg, include_extensions=include_extensions)
        sources = [s for s in sources if s[0] != "C3"]
        for case in cases:
            case["output_dir"] = str(root/"native"/case["case_id"])
            case["storage_policy"]=deepcopy(cfg.get('native_storage_policy',{}))
            case["warmup_cache_dir"]=str(root/'warmup_cache')
            validate_job(case)
        if p["c3"].get("continuous_stress"):
            stress = _suite(cfg, "C3", [p["main_profile"]], p["severities"])
            stress.pop("service_batches", None)
            sources.append(("C3", "stress", stress))
    history_ids, healthy_ids = {c["physical_history_sha256"]:c["case_id"] for c in cases}, {}
    for chapter, group, suite in sources:
        suite_id = chapter.lower()+"_"+group
        temporary = deepcopy(cfg); temporary["design"]["suites"] = {suite_id:suite}
        for case in build_case_plan(temporary, suite=suite_id):
            history = case["physical_history_sha256"]
            health_key = (chapter, case["family"], case["group_seed"])
            if history in history_ids:
                continue
            case.update(chapter=chapter, experiment_group=group,
                        group_id=f"{case['plant']}_input_{case['group_seed']}",
                        output_dir=str(root/"native"/case["case_id"]))
            case["storage_policy"]=deepcopy(cfg.get('native_storage_policy',{}))
            case["warmup_cache_dir"]=str(root/'warmup_cache')
            if not case["degradation"]:
                healthy_ids[health_key] = case["case_id"]
            else:
                case["paired_healthy_id"] = healthy_ids[health_key]
            validate_job(case)
            history_ids[history] = case["case_id"]; cases.append(case)
    by_case = {c["case_id"]: c for c in cases}

    def add(action, block, case=None, variant=None, deps=(), args=None, role=None, group="core"):
        identity = [action, block, case, variant]
        tid = action+"_"+digest(identity)[:20]
        out = root/"tasks"/tid
        result_name="result.json.xz" if action in ("service-forecast","service-arx") else "result.json"
        task = dict(task_id=tid, action=action, block=block, case_id=case,
                    variant=variant, role=role or (by_case[case]["role"] if case else "shared"),
                    experiment_group=by_case[case]["experiment_group"] if case else group,
                    dependencies=list(deps), args=args or {}, output_dir=str(out),
                    result_file=str(out/result_name))
        tasks.append(task); return task

    physical = {}
    for case in cases:
        t = add("simulate",case["chapter"]+".physical",case["case_id"],args={"job":case})
        physical[case["case_id"]] = t
    base_variants = [dict(noise_fraction=0.,noise_seed=p["noise_seeds"][0],stride=p["sampling_stride"],sensor_case=None,gaps_fraction=[])]
    base_variants += [dict(noise_fraction=.2,noise_seed=s,stride=p["sampling_stride"],sensor_case=None,gaps_fraction=[]) for s in p["noise_seeds"]]
    representative = p["representative"]
    def is_representative(c):
        return (c["experiment_group"] == "core" and c["group_seed"] in representative["seeds"]
                and c["family"] == representative["family"] and (not c["degradation"] or
                all(abs(abs(v["final_factor"]-1)-representative["severity"])<1e-8 for v in c["degradation"].values())))

    for case in cases:
        if case["experiment_group"] == "reference":
            continue
        case_variants = [dict(v, stride=p["c4"].get("sampling_stride", 1) if case["chapter"] == "C4" else v["stride"],
                             gaps_fraction=p["c3"].get("reserved_intervals_fraction", [])
                             if case.get("protocol_kind") == "service_batch" else [])
                         for v in base_variants]
        if case.get("protocol_kind") == "service_batch":
            case_variants = [dict(v,service_batch_index=b) for b in sorted(case["batch_indices"])
                             for v in case_variants]
        variants = [("base",v) for v in case_variants]
        if case["chapter"] == "C3" and is_representative(case):
            variants += [("missing",dict(v,gaps_fraction=v["gaps_fraction"]+p["missing_gaps_fraction"])) for v in case_variants]
        if case["chapter"] == "C4" and case["experiment_group"] == "core":
            single = case["degradation"]
            if not single or (list(single) == ["RH_heat"] and abs(single["RH_heat"]["final_factor"]-.85)<1e-8):
                variants += [("sensor",dict(v,sensor_case=p["c4_sensor_bias"])) for v in case_variants]
        for kind, variant in variants:
            oid = hashlib.sha256(json.dumps([case["case_id"],variant],sort_keys=True).encode()).hexdigest()[:16]
            pub = add("publish",case["chapter"]+".observations",case["case_id"],oid,
                      deps=[physical[case["case_id"]]["task_id"]],args={"measurement":variant})
            observation = dict(observation_id=oid,case_id=case["case_id"],kind=kind,measurement=variant,
                manifest=str(Path(pub["output_dir"])/"published"/oid/"manifest.json"),
                private_index=str(Path(pub["output_dir"])/"private_evaluation_index.json"),
                publication_task=pub["task_id"],chapter=case["chapter"],role=case["role"],
                experiment_group=case["experiment_group"])
            observations.append(observation)

    references = {}
    for chapter in chapters:
        for noise in (0., .2):
            health = [o for o in observations if o["chapter"] == chapter and o["role"] == "train"
                      and not by_case[o["case_id"]]["degradation"] and o["kind"] == "base"
                      and o["measurement"]["noise_fraction"] == noise
                      and by_case[o["case_id"]]["experiment_group"] == "core"]
            references[(chapter, noise)] = add("healthy-reference",chapter+".healthy_reference",variant=str(noise),
                deps=[o["publication_task"] for o in health],args={"manifests":[o["manifest"] for o in health],"chapter":chapter,
                    "noise_fraction":noise,
                    "native_monitoring":[str(Path(by_case[o["case_id"]]["output_dir"])/"observations.csv") for o in health]},role="train")

    c4_modes = tuple(p.get("c4", {}).get("monitor_modes", ("simulation_registered", "observable")))
    use_train_floor = bool(p.get("c4", {}).get("include_train_healthy_in_confirmation_floor", False)
                           or p.get("c4", {}).get("include_train_structural_in_confirmation_floor", False))
    train_structural_noise0 = [o for o in observations if o["chapter"] == "C4" and o["role"] == "train"
                               and o["kind"] == "base" and o["measurement"]["noise_fraction"] == 0.0
                               and o["experiment_group"] == "core"]
    relation_gates, confirmation_gates = {}, {}
    for noise in ((0., .2) if "C4" in chapters else ()):
        health = [o for o in observations if o["chapter"] == "C4" and o["role"] == "validation"
                  and o["kind"] == "base" and o["measurement"]["noise_fraction"] == noise
                  and not by_case[o["case_id"]]["degradation"]]
        ref = references[("C4",noise)]
        ref_noise0 = references[("C4", 0.0)]
        for mode in c4_modes:
            gate = add("relation-calibrate","C4.relation_calibration",variant=f"{noise}_{mode}",
                deps=[ref["task_id"]]+[o["publication_task"] for o in health],role="validation",
                args=dict(reference=ref["result_file"],monitor_mode=mode,noise_fraction=noise,
                          observations=[dict(manifest=o["manifest"],case_id=o["case_id"]) for o in health]))
            relation_gates[(noise,mode)] = gate
            gate_noise0 = relation_gates[(0.0, mode)]
            for reconstruction in (False,True):
                ranked=[]
                for o in health:
                    ct=add("c4-case","C4.confirmation_training",o["case_id"],o["observation_id"]+"_"+mode+"_"+str(reconstruction),
                        deps=[gate["task_id"]],args=dict(manifest=o["manifest"],reference=ref["result_file"],
                            relation_gate=gate["result_file"],private_index=o["private_index"],
                            monitor_mode=mode,calibration_mode=True,reconstruction=reconstruction))
                    ranked.append(ct)
                train_ranked=[]
                if use_train_floor:
                    if (0.0, mode, reconstruction, "train_floor") not in confirmation_gates:
                        tf_tasks = []
                        for o in train_structural_noise0:
                            tct=add("c4-case","C4.confirmation_training",o["case_id"],o["observation_id"]+"_trainfloor_"+mode+"_"+str(reconstruction),
                                deps=[o["publication_task"], gate_noise0["task_id"]],
                                args=dict(manifest=o["manifest"],reference=ref_noise0["result_file"],
                                    relation_gate=gate_noise0["result_file"],private_index=o["private_index"],
                                    monitor_mode=mode,calibration_mode=True,reconstruction=reconstruction))
                            tf_tasks.append(tct)
                        confirmation_gates[(0.0, mode, reconstruction, "train_floor")] = tf_tasks
                    train_ranked = confirmation_gates[(0.0, mode, reconstruction, "train_floor")]
                cg_args = dict(
                    records=[dict(result_file=t["result_file"],role="validation",healthy=True,
                             group_id=by_case[t["case_id"]]["group_id"]) for t in ranked],
                    noise_fraction=noise,
                )
                if train_ranked:
                    cg_args["training_records"] = [
                        dict(result_file=t["result_file"],role="train",healthy=not bool(by_case[t["case_id"]]["degradation"]),
                             group_id=by_case[t["case_id"]]["group_id"]) for t in train_ranked
                    ]
                confirmation_gates[(noise,mode,reconstruction)]=add("confirmation-calibrate","C4.confirmation_calibration",
                    variant=f"{noise}_{mode}_{reconstruction}",
                    deps=[t["task_id"] for t in ranked + train_ranked],role="validation",
                    args=cg_args)

    method_references={}
    for name,settings in (p["methods"].items() if "C3" in chapters else ()):
        for noise in (0.,.2):
            ref=references[("C3",noise)]
            healthy=[o for o in observations if o["chapter"]=="C3" and o["role"]=="train"
                     and o["kind"]=="base" and o["experiment_group"]=="core"
                     and o["measurement"]["noise_fraction"]==noise
                     and not by_case[o["case_id"]]["degradation"]]
            fitted=[]
            for o in healthy:
                ht=add("represent","C3.healthy_training_fit",o["case_id"],o["observation_id"]+"_"+name,
                    deps=[o["publication_task"],ref["task_id"]],
                    args=dict(manifest=o["manifest"],reference=ref["result_file"],settings=settings,method_name=name))
                fitted.append(ht)
            method_references[(name,noise)]=add("method-reference","C3.method_reference",variant=name+"_"+str(noise),
                deps=[t["task_id"] for t in fitted],role="train",
                args=dict(reference=ref["result_file"],method_name=name,noise_fraction=noise,
                    records=[dict(input=t["result_file"],group_id=by_case[t["case_id"]]["group_id"]) for t in fitted]))

    representation_tasks=[]
    for o in observations:
        c = by_case[o["case_id"]]; chapter = c["chapter"]; case = c["case_id"]; oid = o["observation_id"]
        ref = references[(chapter, o["measurement"]["noise_fraction"])]
        common = dict(manifest=o["manifest"],reference=ref["result_file"])
        deps = [o["publication_task"],ref["task_id"]]
        if chapter == "C3":
            for name, settings in p["methods"].items():
                if c["family"]=="constant" and name!="motif_update":
                    continue  # v004: representation comparison is variable-input only.
                method_ref=method_references[(name,o["measurement"]["noise_fraction"])]
                method_common=dict(manifest=o["manifest"],reference=method_ref["result_file"])
                method_deps=[o["publication_task"],method_ref["task_id"]]
                settings=deepcopy(settings)
                diagnostic_target=(is_representative(c) and o["kind"] == "base" and o["measurement"]["noise_fraction"] == 0
                                   and name in ("motif_update","spline_update","slow_update"))
                if diagnostic_target:
                    settings["diagnostics_config"]={"rank_rtol":1e-8,"fd_step":1e-5}
                t = add("represent","C3."+("missing" if o["kind"] == "missing" else "representation"),case,oid+"_"+name,
                        deps=method_deps,args=dict(method_common,settings=settings,method_name=name))
                representation_tasks.append(dict(task=t,observation=o,method_name=name))
                add("score","C3.representation_score",case,oid+"_"+name,deps=[t["task_id"]],
                    args=dict(manifest=o["manifest"],input=t["result_file"],private_index=o["private_index"]))
                if not p["c3"].get("service_batches"):
                    future = add("effective-forecast","C3.future",case,oid+"_"+name,deps=[t["task_id"]],
                        args=dict(common,input=t["result_file"],settings=settings))
                    add("future-score","C3.future_score",case,oid+"_"+name,deps=[future["task_id"]],
                        args=dict(manifest=o["manifest"],input=future["result_file"],private_index=o["private_index"]))
                if diagnostic_target:
                    for diagnostic in ("local_sensitivity","five_coefficient_fit"):
                        add("diagnostic","C3."+diagnostic,case,oid+"_"+name,deps=[t["task_id"]],
                            args=dict(method_common,kind=diagnostic,settings=settings,input=t["result_file"]))
                    add("diagnostic-private","C3.hgrid",case,oid+"_"+name,deps=[t["task_id"]],
                        args=dict(method_common,kind="hgrid",input=t["result_file"]))
                    if name == "motif_update":
                        add("diagnostic-private","C3.hydraulic_oracle",case,oid,deps=[t["task_id"]],
                            args=dict(common,kind="hydraulic_oracle",input=t["result_file"]))
            if is_representative(c) and o["kind"] == "base" and o["measurement"]["noise_fraction"] == 0:
                health_id=c.get("paired_healthy_id",case)
                add("diagnostic-private","C3.thermal_mapping",case,oid,deps=[o["publication_task"],physical[health_id]["task_id"]],
                    args=dict(kind="thermal_mapping"))
                if c["role"] != "test":
                    for axis,values in p["sensitivity"].items():
                        for value in values:
                            t = add("represent","C3.sensitivity",case,oid+"_"+axis+"_"+str(value),deps=deps,
                                args=dict(common,settings={"method":"mg_joint",axis:value},method_name="sensitivity_"+axis))
                            add("score","C3.sensitivity_score",case,oid+"_"+axis+"_"+str(value),deps=[t["task_id"]],
                                args=dict(manifest=o["manifest"],input=t["result_file"],private_index=o["private_index"]))
                t = add("native-track","C3.native_parameters",case,oid,deps=deps,args=common)
                add("score","C3.native_score",case,oid,deps=[t["task_id"]],
                    args=dict(manifest=o["manifest"],input=t["result_file"],private_index=o["private_index"],native_tracking=True))
        else:
            for mode in c4_modes:
                rg=relation_gates[(o["measurement"]["noise_fraction"],mode)]
                cg=confirmation_gates[(o["measurement"]["noise_fraction"],mode,True)]
                cd=deps+[rg["task_id"],cg["task_id"]]
                ca=dict(common,private_index=o["private_index"],monitor_mode=mode,reconstruction=True,
                        relation_gate=rg["result_file"],confirmation_gate=cg["result_file"],c4={"perform_restoration":False})
                add("c4-case","C4.localize_propagate_restore",case,oid+"_"+mode,deps=cd,args=ca)
                if is_representative(c) and c["role"]=="test":
                    add("c4-case","C4.restoration",case,oid+"_"+mode+"_recovery",deps=cd,
                        args={**ca,"c4":{"perform_restoration":True,"native_restoration_execute":True}})
                    for r_end in p.get("c4", {}).get("rolling_horizons_s", []):
                        if len(c["degradation"]) == 2 and o["kind"] == "base":
                            add("c4-case","C4.rolling_emergence",case,f"{oid}_{mode}_end{int(r_end)}",deps=cd,
                                args={**ca,"c4":{"perform_restoration":False,"intervention_time_s":float(r_end)}})
                if c["experiment_group"] == "extension":
                    add("c4-case","C4.closed_set_extension",case,oid+"_closed_"+mode,deps=cd,
                        args=dict(ca,closed_set_extension=True))
                if is_representative(c) and o["measurement"]["noise_fraction"] == 0:
                    for name,settings in p["c4_ablations"].items():
                        acg=confirmation_gates[(o["measurement"]["noise_fraction"],mode,settings.get("reconstruction",True))]
                        acd=deps+[rg["task_id"],acg["task_id"]]
                        aca={**ca,**settings,"ablation_name":name,"confirmation_gate":acg["result_file"]}
                        add("c4-case","C4.ablations",case,oid+"_"+mode+"_"+name,deps=acd,args=aca)

    # One frozen detector per method and noise level. Healthy validation data
    # calibrate thresholds; private test labels enter only the evaluator.
    detection_gates={}
    for name in (p["methods"] if "C3" in chapters else ()):
        for noise in sorted({v["noise_fraction"] for v in base_variants}):
            calibration_rows=[r for r in representation_tasks if r["method_name"]==name
                and r["observation"]["role"]==("calibration" if service_sequences else "validation") and r["observation"]["kind"]=="base"
                and r["observation"]["experiment_group"]=="core"
                and r["observation"]["measurement"]["noise_fraction"]==noise
                and not by_case[r["observation"]["case_id"]]["degradation"]]
            records=[dict(result_file=r["task"]["result_file"],manifest_file=r["observation"]["manifest"],
                healthy=True,group_id=by_case[r["observation"]["case_id"]]["group_id"]) for r in calibration_rows]
            calibration=add("detection-calibrate","C3.detection_calibration",variant=name+"_noise_"+str(noise),
                deps=[r["task"]["task_id"] for r in calibration_rows],role="validation",
                args=dict(records=records,reference=method_references[(name,noise)]["result_file"],method_name=name,noise_fraction=noise))
            detection_gates[(name,noise)]=calibration
            for r in representation_tasks:
                o=r["observation"]
                if r["method_name"]!=name or o["role"]!="test" or o["measurement"]["noise_fraction"]!=noise:
                    continue
                add("detection-evaluate","C3.detection_score",o["case_id"],o["observation_id"]+"_"+name,
                    deps=[r["task"]["task_id"],calibration["task_id"]],
                    args=dict(input=r["task"]["result_file"],manifest=o["manifest"],
                        calibration=calibration["result_file"],private_index=o["private_index"],method_name=name))

    baseline_models={}
    for chapter in chapters:
        for noise in (0.,.2):
            obs = [o for o in observations if o["chapter"] == chapter and o["kind"] == "base"
                   and o["experiment_group"] == "core" and o["measurement"]["noise_fraction"] == noise
                   and (o["role"] == "test" or o["role"] in ("train","validation")
                        and not by_case[o["case_id"]]["degradation"])]
            baseline=add("baseline",chapter+".baselines",variant=str(noise),deps=[o["publication_task"] for o in obs],
                args={"noise_fraction":noise,"chapter":chapter,
                      "indexes":{role:[o["manifest"] for o in obs if o["role"] == role] for role in p["groups"]}},role="test")
            baseline_models[(chapter,noise)]=baseline
            add("baseline-score",chapter+".baseline_score",variant=str(noise),deps=[baseline["task_id"]],
                args=dict(input=baseline["result_file"],noise_fraction=noise,
                          private_indexes=[o["private_index"] for o in obs if o["role"] == "test"],
                          manifests=[o["manifest"] for o in obs if o["role"] == "test"]),role="test")
    identifiability=p["same_model_identifiability"]
    for constant in (identifiability["constant_temperature"] if "C3" in chapters else ()):
        for noise in identifiability["noise_fractions"]:
            add("diagnostic-private","C3.same_model_identifiability",variant=f"constant_{int(constant)}_noise_{noise}",
                args={"kind":"same_model_recovery","settings":{"constant_temperature":constant,
                    "noise_fraction":noise,"seed":identifiability["seed"]}},role="train")
    if service_sequences:
        lookup = {(r["observation"]["case_id"], r["observation"]["measurement"]["noise_fraction"],
                   r["observation"]["measurement"]["noise_seed"],
                   r["observation"]["measurement"].get("service_batch_index"), r["method_name"]):r
                  for r in representation_tasks if r["observation"]["kind"] == "base"}
        for sequence in service_sequences:
            if sequence["role"] == "calibration":
                continue
            for variant in base_variants:
                for name, settings in p["methods"].items():
                    if sequence["family"]=="constant" and name!="motif_update":
                        continue
                    rows = [lookup[(b["case_id"], variant["noise_fraction"], variant["noise_seed"],b["batch_index"], name)]
                            for b in sequence["batches"]]
                    spec = dict(kind="service_batch_sequence", sequence_id=sequence["sequence_id"],
                                method_name=name, noise_fraction=variant["noise_fraction"],
                                records=[dict(batch_index=b["batch_index"], service_time=b["service_time"],
                                    available_at=b["service_time"], representation_file=r["task"]["result_file"],
                                    manifest_file=r["observation"]["manifest"])
                                    for b,r in zip(sequence["batches"], rows)])
                    st = add("service-forecast", "C3.service_forecast", variant=sequence["sequence_id"]+"_"+name+"_"+str(variant),
                             deps=list(dict.fromkeys(r["task"]["task_id"] for r in rows)),
                             args=dict(spec=spec, settings=settings), role=sequence["role"],group=sequence["experiment_group"])
                    reference_evaluation={str(b["batch_index"]):dict(
                        reference_clean_csv=str(Path(by_case[b["reference_case_id"]]["output_dir"])/"observations.csv"),
                        reference_contract=cfg["contracts"]["reheater"])
                        for b in sequence["batches"] if b.get("reference_case_id")}
                    reference_deps=list(dict.fromkeys(physical[b["reference_case_id"]]["task_id"]
                                         for b in sequence["batches"] if b.get("reference_case_id")))
                    add("service-score", "C3.service_score", variant=st["task_id"], deps=[st["task_id"]]+reference_deps,
                        args=dict(input=st["result_file"],spec=spec,group_id=f"reheater_input_{sequence['group_seed']}",
                                  reference_evaluation=reference_evaluation,
                                  evaluation_metadata={k:sequence[k] for k in ("family","source","severity","profile")},
                                  private_indexes=[r["observation"]["private_index"] for r in rows]),
                        role=sequence["role"],group=sequence["experiment_group"])
                    if name=="motif_update" and sequence["role"]=="test":
                        baseline=baseline_models[("C3",variant["noise_fraction"])]
                        arx=add("service-arx","C3.service_arx",variant=st["task_id"],
                            deps=list(dict.fromkeys([baseline["task_id"]]+[r["observation"]["publication_task"] for r in rows])),
                            args=dict(spec=spec,input=baseline["result_file"]),role="test",group=sequence["experiment_group"])
                        add("service-arx-score","C3.service_arx_score",variant=st["task_id"],deps=[arx["task_id"]]+reference_deps,
                            args=dict(input=arx["result_file"],spec=spec,reference_evaluation=reference_evaluation,
                                private_indexes=[r["observation"]["private_index"] for r in rows],
                                evaluation_metadata={k:sequence[k] for k in ("family","source","severity","profile")},
                                group_id=f"reheater_input_{sequence['group_seed']}"),role="test",group=sequence["experiment_group"])
                    if sequence["role"] == "test":
                        dg=detection_gates[(name,variant["noise_fraction"])]
                        add("service-detection","C3.service_detection",variant=st["task_id"],
                            deps=list(dict.fromkeys([r["task"]["task_id"] for r in rows]+[dg["task_id"]])),
                            args=dict(spec=spec,calibration=dg["result_file"],group_id=f"reheater_input_{sequence['group_seed']}",
                                evaluation_metadata={k:sequence[k] for k in ("family","source","severity","profile")},
                                private_indexes=[r["observation"]["private_index"] for r in rows]),
                            role="test",group=sequence["experiment_group"])
    for chapter in chapters:
        scored=[t for t in tasks if t["block"].startswith(chapter+".") and t["action"] in ("score","future-score","c4-case","detection-evaluate","service-score","service-detection","service-arx-score","baseline-score")]
        add("aggregate",chapter+".aggregate",deps=[t["task_id"] for t in scored],
            args={"result_tasks":[t["task_id"] for t in scored]},role="shared")
    result = dict(schema_version=3,status="planned_not_run",experiments_executed=False,
        configuration=cfg,configuration_sha256=digest(cfg),include_extensions=include_extensions,
        root=str(root),cases=cases,observations=observations,tasks=tasks,service_sequences=service_sequences)
    result.update(implementation_snapshot())
    result["counts"] = protocol_counts(result)
    validate_protocol(result)
    return result


def protocol_counts(plan):
    return dict(physical=len(plan["cases"]),observations=len(plan["observations"]),numerical_tasks=len(plan["tasks"]),
        physical_by_chapter_group=dict(Counter(c["chapter"]+"."+c["experiment_group"] for c in plan["cases"])),
        physical_by_role=dict(Counter(c["chapter"]+"."+c["role"] for c in plan["cases"] if c["experiment_group"]=="core")),
        healthy_by_chapter=dict(Counter(c["chapter"] for c in plan["cases"] if not c["degradation"])),
        observations_by_kind=dict(Counter(o["chapter"]+"."+o["experiment_group"]+"."+o["kind"] for o in plan["observations"])),
        tasks_by_block=dict(Counter(t["block"] for t in plan["tasks"])),
        internal_native_candidate_calls="not_included_depends_on_convergence_and_selected_candidates")


def validate_protocol(plan):
    cases=plan["cases"]; tasks=plan["tasks"]; seen=set(); roles={}
    if len({c["physical_history_sha256"] for c in cases}) != len(cases):
        raise ValueError("Duplicate physical history in protocol")
    for c in cases:
        if c["group_id"] in roles and roles[c["group_id"]] != c["role"]:
            raise ValueError("Input group crosses data roles")
        roles[c["group_id"]]=c["role"]
    for task in tasks:
        if task["task_id"] in seen or not set(task["dependencies"]) <= seen:
            raise ValueError("Duplicate task or non-topological/missing dependency")
        seen.add(task["task_id"])
    if plan["configuration_sha256"] != digest(plan["configuration"]):
        raise ValueError("Configuration digest mismatch")
    if plan.get("implementation_sha256") != digest(plan.get("implementation_sources")):
        raise ValueError("Implementation inventory digest mismatch")
    core=plan["counts"]["physical_by_chapter_group"]
    if plan["configuration"].get("protocol_schema_version",3) < 4 and (core.get("C3.core") != 154 or core.get("C4.core") != 418):
        raise ValueError("Frozen core design must contain C3=154 and C4=418 physical cases")
    return True


def save_protocol(config, destination, *, include_extensions=False):
    result=build_protocol(config,destination,include_extensions=include_extensions)
    target=Path(destination)/"full_plan.json"
    if target.exists():
        if json_read(target) != result:
            raise FileExistsError("Existing plan differs; use a fresh destination")
    else:
        json_write(target,result)
    return result
