# Budget-aware grouping of turbine and reheater maintenance under variable load

[中文说明](README.zh-CN.md) · [Cite the manuscript](#citation) · [BibTeX](CITATION.bib) · [Synthetic data](simulation/README.md) · [Algorithms](research/README.md)

**Companion repository for an anonymous, unpublished manuscript.** A turbine outage may be long enough to clean the reheater as well. Paying for that extra job today can prevent a second turbine cleaning later in the same budget cycle. This study measures both effects at the same maintenance opportunity.

![Synthetic validation of three maintenance policies on 720 histories](figures/synthetic-results.png)

In the synthetic validation set, the combined rule reduced mean cycle cost from **71.57 to 67.51** and downtime from **315.8 to 287.7 hours**. The median saving was zero. Reheater loss alone gave a mean cost of 66.67. These results support conditioning the decision on reheater condition. They leave the additional benefit of the time threshold uncertain across load profiles.

## Reproduce the results

The quickest check uses Python 3.13, NumPy, pandas and SciPy. Run from the repository root.

```sh
python -m pip install -r requirements.txt
python -B verify.py --quick
```

Run `python -B verify.py` for the period-by-period checks, three-branch replays, thermal response tests and five-period optimization benchmark. Run `python -B verify.py --workers 4` to repeat all 9,565 stochastic searches as well. The checks use local synthetic inputs and require no access to plant records.

| Research question | Evidence | Start here |
| --- | --- | --- |
| Which policies can share an outage under a fixed budget? | 14,240 simulated cycles on a 240-history comparison panel | [Policy comparisons](simulation/run.py) |
| What is the cost of tying up funds? | Five examples with 15 complete continuations | [Replay](simulation/replay/paired.py) |
| Does the proposed rule generalize to new simulated histories? | 720 validation histories, 20,000 paired resamples | [Validation data](simulation/data/validation) |
| How do operating limits respond to component recovery? | 108 synthetic states, 648 margins and 2,592 partial derivatives | [Thermal checks](research/thermal_check) |
| Can the short-horizon planner recover an exact solution? | 160 problems, 6,400 schedules and independent MILP checks | [Solver benchmark](research/solver/README.md) |

## How the comparison works

At the first eligible low-pressure turbine cleaning, three continuations start from the same state. All later actions follow the rolling policy.

| Branch | Work at this outage | Funds available after restart |
| --- | --- | --- |
| J | Clean the turbine and reheater together | Pay for both |
| W | Clean the turbine only | Withhold the reheater charge |
| A | Clean the turbine only | Retain the unspent funds |

Comparing W with J measures the benefit of immediate cleaning at equal subsequent spending power. Comparing W with A measures the value of retaining the funds. The net saving from joint work is `A − J = (W − J) − (W − A)`.

For example, in simulated history `37173603`, the three costs are 73.41 (J), 97.62 (W) and 55.70 (A). Spending the retained funds changes the preferred action. Reproduce this example with `python -B simulation/run.py --replay-only`.

[View the decision framework](figures/framework.png) · [Training code and prerequisites](upstream/README.md) · [Regenerate the results figure](figures/summary.py)

## Data availability

The manuscript combines simulations under synthetic and field-derived load profiles. **Only the synthetic profile is distributed here.** The figure and commands above use that subset. The pooled estimate in the manuscript requires the restricted profiles. Plant identities, operating records, derived load sequences and individual outage windows are confidential. The study reports simulated costs over one budget cycle.

Archived responses reproduce the supplied examples. New thermal trajectories and full training require separate simulation software, thermodynamic properties and model assets. See the [reproduction guide](research/README.md) for the distinction between executable checks and source supplied for inspection.

## Licenses

| Material | License |
| --- | --- |
| Source code and accompanying software documentation | [MIT](LICENSE) |
| Synthetic simulation data, including archived inputs, trajectories and evaluation results | [CC BY 4.0](LICENSE-DATA.txt) |

The data license covers all files under `simulation/data/` and the synthetic datasets in `research/` (CSV files, compressed records, archived test cases, example arrays and simulation results in JSON). The code license covers the implementation, its configuration and the fitted parameters supplied with it. Third-party software, commercial property databases and confidential plant records are outside this release.

**Data attribution.** Budget-Aware-Group-Maintenance contributors (2026). *Synthetic data for Budget-aware grouping of turbine and reheater maintenance under variable load*. [Source](https://github.com/aiuccCN/Budget-Aware-Group-Maintenance) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Please indicate any changes to the data.

## Citation

If you use this method, implementation or synthetic dataset, please cite the manuscript.

> Anonymous (2026). *Budget-aware grouping of turbine and reheater maintenance under variable load*. Unpublished manuscript.

```bibtex
@unpublished{anonymous2026budgetaware,
  author = {{Anonymous}},
  title  = {Budget-aware grouping of turbine and reheater maintenance under variable load},
  year   = {2026},
  note   = {Unpublished manuscript. Author names withheld for anonymous review}
}
```

[Download BibTeX](CITATION.bib) · [Citation File Format](CITATION.cff)
