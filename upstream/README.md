# Simulation training source

This directory contains source code for the upstream synthetic maintenance model. Use the main evaluation code for the manuscript comparisons. The training environment in this directory preserves the earlier training formulation. In particular, the observation timing and load treatment differ from the later evaluation environment.

## What runs without any external files

Use Python 3.13 with NumPy, SciPy, pandas and PyTorch. From this directory run

~~~sh
python -B check_algorithms.py
~~~

The test imports the numerical modules and creates all its inputs in memory. It fits a small robust regression, checks the fit and validation masks, compares operator derivatives against finite differences, checks the shared setup cost and duration, and generates 16 independent synthetic episodes twice. It compares each episode's load, process innovations and recovery draws. No input records, weights, property tables or network connection are needed. This test checks implementation details only. It does not reproduce a trained policy or a scientific result.

## Source layout

| Directory | Purpose |
| --- | --- |
| basis_training | Builds a shared basis from synthetic trajectories, estimates response coefficients, and applies the dimension selection rule. |
| relations/c34 | Defines simulated commands, model interfaces, thermal relations, observation handling and collocation routines. |
| fit | Fits local relations, constructs motif and spline projectors, and fits response candidates under simulated perturbations. |
| operator/c4 | Trains the response operator and records the selected training configuration. |
| training | Calibrates the four-state predictor, trains the cost and weight coordinators, and implements their original maintenance model, rolling planner and comparison policies. |

## External inputs for complete training

Use trusted synthetic inputs only. Set MAINT_SIM_ROOT to an absolute working directory outside the repository before loading the modules. It defaults to a separate directory named .maintenance-sim under the current home directory. The input map is in simulation_paths.py. A relative root and a workspace inside the repository are rejected. Never put input files, generated caches or training output under source control.

| Path relative to MAINT_SIM_ROOT | Contents supplied or generated locally |
| --- | --- |
| basis_training | A simulation protocol, registration, synthetic case trajectories and reference thermodynamic inputs. The separate basis_evaluation directory can hold simulated holdout cases. |
| basis | The selected basis.npz and basis.json, exported from the chosen synthetic model. |
| relations/configs | The simulation declaration c4_final_v006.json and its base configuration. The local c2_assets.json registry identifies the matching decoder, native parameters and steam property table. The decoder source is in basis_training/src/coupled_readout.py. |
| relations/native | Optional compiled simulator components and execution manifest for the native solver interface. |
| banks | Response banks computed from simulated operating points. |
| observations/cache_c4, penalties/cache_c4 | Synthetic observations, model reference arrays and penalties used by the training routines. |
| fit/cache_refit | Generated local pressure features and fitted relation gates. |
| operator/models, operator/results | Generated operator checkpoints, selection summaries and training protocol. |
| training/models, training/results | The predictor, coordinator checkpoints and results. |

Set MAINT_SIM_ETA_HP to the nominal efficiency fitted from the local synthetic model when building the response bank. The value must lie in (0, 1]. No fitted efficiency is embedded in the source. Only load checkpoints, dynamic decoder modules and solver manifests you control and trust.

The typical order is basis selection, calibration of the thermal relations, operator fitting, predictor calibration and coordinator training. The implementation provides these separate steps for an existing simulation environment. Native solver assets, property tables, training datasets, fitted calibration files and checkpoints are intentionally absent. Training from scratch requires those local resources. The local freeze step hashes the source and artifacts available for operator training in this version. Its hashes will differ from the original development environment. No original training results or historical run identifiers are asserted by this code.
