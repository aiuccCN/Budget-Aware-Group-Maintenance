# Synthetic maintenance simulations

Run the following from the repository root with Python 3.11 or newer, NumPy, pandas and SciPy. The tested versions are Python 3.13.9, NumPy 2.3.5, pandas 2.3.3 and SciPy 1.16.3. No network connection, model download or credentials are needed.

```bash
python -B -X utf8 simulation/run.py
python -B -X utf8 simulation/run.py --quick
python -B -X utf8 simulation/run.py --replay-only
```

The first command runs every check. The second skips the period ledgers and numerical replays. The third resolves five examples, each with three continuations. `SHA256SUMS` covers the 27 data files. Run with Python assertions enabled.

## What the data represent

Every trajectory here uses the synthetic S generator. There are no recorded load sequences or results driven by them. Each seed initializes two independent phases and Gaussian noise with standard deviation 0.008 MW. The request before clipping is 1.145 MW plus two sinusoids of amplitudes 0.042 and 0.022 MW with periods of 6 and 24 steps, respectively, plus noise. The limits are 1.08 and 1.21 MW. The program regenerates the requests, checks the energy totals and verifies that online loads agree with the requested load or the permitted reductions after clipping. Each cycle has 48 steps of 72 hours. Costs use normalized model units.

| Directory under data | Scope |
|---|---|
| tuning | 42 constant-weight settings on 40 training seeds. The selected setting and the default were checked on 40 different seeds. |
| panel | 14,240 policy cycles with 683,520 period ledgers. The reference comparison uses the same 240 synthetic histories for every policy. Separate settings vary cost, budget, observation interval and timing. |
| development_fixed and development | Two controllers on the same 720 development seeds. Their first eligible opportunities can differ. The fixed controller requires an initial joint proposal. |
| validation and validation_tuned | The original adaptive and tuned constant weights on another 720 seeds. The two controllers share the synthetic inputs. |
| responses | State-indexed outputs for five selected synthetic examples and fixed model coefficients. |

The periodic, corrective and two lifetime-based rules have a narrower range of actions than the rolling planner. Comparisons describe entire policies. The preset and selected fixed weights coincide. These two rows provide a consistency check on the same setting.

## Interpreting the validation

At the first eligible opportunity, clean the reheater together with the low-pressure turbine section if fewer than 25 steps will remain after the two-step outage and the larger filtered reheater loss exceeds 0.5554141678056632. Otherwise leave the extra funds available. Thresholds were fixed in earlier simulation work. The combination was chosen before the validation seeds were evaluated. This package evaluates the fixed specification without selecting new cutoffs.

The 720 synthetic validation histories include 671 with an eligible opportunity. The remaining 49 follow the original strategy. Mean cycle cost falls from 71.56905 to 67.50590. The paired mean saving is 4.06314 with a 95% percentile interval of [2.95925, 5.30124] and a median of zero. Mean downtime falls from 315.8 to 287.7 hours. The condition-only rule costs 66.66607 on this sample. The table includes all comparisons, including those favoring the alternative. Intervals are descriptive, using 20,000 paired draws within each block and scenario. The 240-seed reference panel is a separate experiment.

The trajectory files encode joint work as G, turbine cleaning alone as D and the same single job with 4.20 units withheld from later decisions as L. In the replay output these paths are J, A and W. Without an opportunity, G holds the sole unmodified trajectory. The decomposition is A − J = (W − J) − (W − A). These branch codes are local to the opportunity experiments. The panel uses its own policy labels in `run.py`.

## Reproduction boundary

Cycle comparisons are recalculated from archived simulated records. The five illustrative replays regenerate the episode, update the state filter, solve rolling mixed-integer programs and verify the decisions, physical flags, ledgers and all 720 period rows. The numerical adapter supplies thermal and observation-model responses for the stored states only. A new query outside that set fails explicitly. The examples are selected for illustration, including a change of the cost ranking, and provide no extra statistical sample. Full generation of arbitrary new state trajectories requires a separate physical model. Differences in solver versions can produce unmatched state queries.
