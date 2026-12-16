# Methods and reproduction guide

The [root verification program](../verify.py) runs the self-contained checks. The other source files preserve the implementation of the experiments, including workflows that require confidential inputs or an external simulator. Use a separate working copy outside the Git checkout for any restricted run.

## Runnable with the included data

Run commands from the repository root. Use the versions in [requirements.txt](../requirements.txt). The scripts were tested with Python 3.13.9.

| Paper component | Command | Scope |
| --- | --- | --- |
| Policy comparisons, weight selection, grouping rule | `python -B simulation/run.py` | Synthetic development and validation cohorts, baseline panel and 15 complete branch replays |
| Scheduled outage | `python -B research/portable/cycle.py` | Regenerate the decisions for the 48 periods of history 71030 using frozen responses |
| Physical limits | `python -B research/thermal_check/verify.py` | Verify pressure, temperature and power margins and their derivatives |
| Component recovery | `python -B research/legacy_fig/verify_fig4_fig6.py` | Recalculate the 247 synthetic cases and check the timing diagram |
| Shared motif coefficients | `python -B research/motif/verify_motif.py` | Refit the channel reconstruction experiment from synthetic windows |
| Repair and uncertainty | `python -B research/event_b/verify_filter14.py` | Independently recalculate 2,244 post-repair estimates |
| Scheduling algorithms | `python -B research/solver/check.py --milp --example` | Check enumeration, backward induction, mixed-integer solutions and sample searches |
| Independent search repeat | `python -B research/reproduction/search_repeat.py --workers 4` | Recreate all synthetic solver searches, including adjustments after the first action |
| Confidential input interface | `python -B research/field/test_synthetic.py` | Test with artificial inputs in memory |
| Results chart | `python -B figures/summary.py` | Regenerate the repository chart after installing [requirements-figures.txt](../requirements-figures.txt) |

The [simulation guide](../simulation/README.md) explains branch codes and seed selection. The [solver guide](solver/README.md) describes the five-period problems. The full single-cycle evaluation has 48 periods. The separate training smoke test uses PyTorch and is described in [upstream](../upstream/README.md).

## Algorithm sources

- [Operating states](engine_b/c5_v004_domain_and_physics.py), [maintenance actions](engine_b/c5_v004_equipment_actions.py), [state reconstruction, environment and filtering](engine_b/c5_v004_env_and_inheritance.py), [rolling MILP](engine_b/c5_v004_static_planner_milp.py) and [baselines and cost accounting](engine_b/c5_v004_metrics_and_baselines.py) implement the evaluation environment.
- [Coordination weights](engine_b/fastppo_net.py) and [fixed-weight tuning](tuned_b/run_tuning.py) specify distinct choices of the rolling objective. The five-period direct search algorithms in [solver](solver/) answer a different question.
- [Panel control](panel_b.py), [paired analysis](analyze_b.py), [three continuations](replay_clean/run_budget14.py), [decision rule](holdout/score.py) and [retained-fund diagnostics](holdout/reversal.py) provide the original scientific workflows. Repeated environment files record the code used for each study.
- [Threshold checks](cutoffs/), [fee changes](fee_check/), [inspection phases](phase/), [fixed-weight comparison](holdout_fixed/), [factorial comparisons](factorial/), [drift uncertainty](variance_full/) and [motif sensitivity](motif_cycle/) contain additional analyses. Files listed in [synthetic_ledgers.json](synthetic_ledgers.json) contain only synthetic runs. Counts describe records and can include repeated controls.
- [Input processing](field/), [chronological sensitivity](futureH2/), [raw-reading checks](rawcheck/) and [figure and table scripts](writing/) document the corresponding methods. Historical mode codes H, H1 and H2 denote external profile inputs, called F1 and F2 in the manuscript. No external profiles are bundled.

## Reproduction limits

The source for the original paired analyses expects both profiles, the original experiment locks and a complete working directory. In particular, `research/verify14.py` is the archival check for the original combined experiment. Use [verify.py](../verify.py) at the repository root for this distribution. The frozen example responses apply to the recorded states only. For new simulations the author must provide the compatible upstream assets and thermodynamic property database locally. No commercial libraries are redistributed.

The field interface accepts arrays and settings supplied in memory. Archived features and identifying details have been excluded. The original figure scripts that require external profiles read from an authorized location selected with `BGM_PRIVATE_ROOT`. Write those figures outside the repository. The original rank-mapping checks require `BGM_REFERENCE_COUNT` from the private configuration. Field-derived statistics cannot be reconstructed from these files.

The root checksum file covers a fixed revision. Run verification before editing or regenerating tracked outputs. Files checked at this revision use the exact archived line endings.
