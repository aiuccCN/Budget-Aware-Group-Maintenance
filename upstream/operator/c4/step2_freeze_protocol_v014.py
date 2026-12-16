"""Step 2 (v014 C4): Freeze all v014 Chapter 4 code modules, trained operator weights, scalers,
hyperparameters, and R1/R4 confirmation policies into results/frozen_protocol_c4_v014.json
with SHA-256 digests BEFORE running any test evaluation on 501..510 or 301..310.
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

import hashlib
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
V014_ROOT = HERE.parent
if str(V014_ROOT) not in sys.path:
    sys.path.insert(0, str(V014_ROOT))

from v014_common.guard import assert_v014_writable, save_json  # noqa: E402


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    assert_v014_writable(_sp.local("operator") / "results" / "frozen_protocol_c4_v014.json")
    step1_p = _sp.local("operator") / "results" / "step1_dev_training_and_selection.json"
    step1 = json.loads(step1_p.read_text(encoding="utf-8"))

    locked_rel_paths = [
        "c4v014_operator.py",
        "step1_train_and_select_dev.py",
        "step2_freeze_protocol_v014.py",
        "models/c4_v014_operator_frozen.pt",
        "models/c4_v014_operator_all_checkpoints.pt",
        "results/step1_dev_training_and_selection.json",
    ]
    locked_sha256 = {rel: sha256_file((HERE if rel.endswith(".py") else _sp.local("operator")) / rel) for rel in locked_rel_paths}

    frozen_doc = {
        "schema_version": "c4_v014_frozen_protocol_1.0",
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "frozen_before_test_501_510_and_301_310_evaluation": True,
        "training_and_selection_scope": {
            "operator_training_data": "Strictly v006 collocation banks 101..103 (constant_101..103 + variable_101..103; simulated trajectories; zero HP_eta trajectories, zero scenario fault labels).",
            "operator_selection_data": "Strictly v006 collocation banks 201..203 + validation scenario records (constant_201..203 + variable_201..203; simulated validation records).",
            "confirmation_calibration_data": "Strictly v006 train 0%-noise structural floor (101..103, 1.25x q95) + validation healthy quantile (201..203, R1 prespecified margin=0.0).",
            "zero_access_to_301_310_or_501_510": True,
        },
        "seeds": [17, 29, 43],
        "selected_primary_onset_grid": step1["selected_primary_onset_grid"],
        "onset_grids": {
            "ONSET_GRID_3": [2250.0, 4500.0, 6750.0],
            "ONSET_GRID_7": [1500.0, 3000.0, 4500.0, 6000.0, 7500.0, 9000.0, 10500.0],
        },
        "selected_hyperparameters": {
            "healthy_no0": step1["healthy_operator_no0"]["selected_config"],
            "sub_1d": {k: step1["perturbation_operator_suite"]["sub_1d"][k]["selected_hp"] for k in step1["perturbation_operator_suite"]["sub_1d"]},
            "sub_2d": {k: step1["perturbation_operator_suite"]["sub_2d"][k]["selected_hp"] for k in step1["perturbation_operator_suite"]["sub_2d"]},
            "linop1_ridge_lambda": {
                **{k: step1["perturbation_operator_suite"]["sub_1d"][k]["lin_lam"] for k in step1["perturbation_operator_suite"]["sub_1d"]},
                **{k: step1["perturbation_operator_suite"]["sub_2d"][k]["lin_lam"] for k in step1["perturbation_operator_suite"]["sub_2d"]},
            },
        },
        "primary_confirmation_rule": "R1_prespecified_margin0_shared",
        "secondary_confirmation_rule": "R4_margin_pooled_record_q90",
        "local_relation_weight_primary": 0.05,
        "frozen_policies": step1["frozen_policies"],
        "locked_sha256": locked_sha256,
    }

    out_p = save_json(_sp.local("operator") / "results" / "frozen_protocol_c4_v014.json", frozen_doc)
    print(f"[Protocol Frozen] Wrote {out_p} locking {len(locked_sha256)} SHA-256 digests.", flush=True)
    for k, v in locked_sha256.items():
        print(f"  {k:48s}: {v[:16]}...", flush=True)


if __name__ == "__main__":
    main()
