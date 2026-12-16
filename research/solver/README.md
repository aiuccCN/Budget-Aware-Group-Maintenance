# Five-period scheduling benchmark

This directory contains only synthetic cases. Forty distinct simulated states, ten in each of four scenarios, are evaluated at four setup charges. Each of the 160 forecasts has a fixed five-period horizon. The benchmark checks short-term optimization and makes no claim about the cost of a full operating cycle.

## Verify the archived decisions

Use Python 3.11 or later with NumPy, pandas and SciPy. Run these commands from the repository root with assertions enabled.

```sh
python -B research/solver/check.py --milp --example
python -B research/reproduction/search_repeat.py --workers 4
```

The first command rebuilds each feasible decision tree, solves the mixed-integer linear programs and compares enumeration, backward induction and the stored minima. It checks all 6,400 plan records and all intermediate decisions, reruns one stochastic trial and cross-checks two calculations of the stratified bootstrap intervals. Each of the 20,000 resamples preserves the four charges and all optimizer restarts for a given history.

The second command repeats every search. It checks 9,565 issued schedules and 191,296,800 state transitions against the archived results. Both commands read the original files without creating output files. Use `--workers 1` on a machine with limited memory.

## Inputs and algorithms

- `selected.csv` identifies the 40 starting states. The `S` flag denotes simulated load requests.
- `inputs.zip` contains only numeric and Boolean NumPy arrays for the 160 synthetic forecasting problems. The archive contains the input matrices before the load-dependent correction implemented in `prepare.py`.
- `exact.csv` gives the corrected optimum and the MILP certificate. `verified_paths.csv` stores initial and replanned schedules. `solver_calls.csv` records each stochastic search and its seed. Elapsed times depend on the host.
- `forecast_tree.py` enumerates feasible paths. `kernel.py` implements backward induction and particle swarm optimization with one or ten swarms. `policy.py` implements proximal policy optimization. `audit.py` independently reconstructs feasibility, costs and state changes.

## Optional regeneration

Use a scratch copy of this folder for scripts that write files. Run `prepare.py`, `run.py` and `audit.py` in sequence to regenerate the numerical records. Run `summarize.py` to create analysis tables and `plot.py` to draw a diagnostic chart using Matplotlib, Pillow, PyMuPDF and Times New Roman. The read-only checks above require none of these plotting packages.

`compare_engine.py` is an optional local provenance check. It requires the simulation engine, its physical resources and synthetic starting-state snapshots. Point `SYNTHETIC_ENGINE` and `SYNTHETIC_SNAPSHOTS` to their local directories. The two verification commands use the included matrices directly.
