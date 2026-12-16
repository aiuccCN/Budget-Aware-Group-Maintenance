# Local measurement processing

These modules operate on caller-provided arrays. The repository includes only the algorithms and a small, arbitrary unit test. Private input files, column mappings, operating limits, event registers, time origins, derived commands and computed site summaries must stay outside the repository. Keep all results in an authorized environment. Do not check in even reduced ranks, fingerprints or test logs that refer to private sources.

## Run the synthetic test

From the repository root with Python 3.10 or later and NumPy installed, run

    python -B research/field/test_synthetic.py -v

The test uses dimensionless toy readings generated in memory. It exercises missing samples, ties, contradictory raw readings, grid continuity and overlapping blocks, gaps with and without operation, disjoint profile segments and the summary checks.

## Call the modules locally

Use the in-memory calls in the test as a working example. Keep the calling program and its configuration outside the checkout.

1. Assemble a dense minute grid with the column order you choose. The optional readers in `extend_profile.py` select columns from a local numeric archive and CSV continuations. Pass a clock converter returning integral offsets from a common origin. `relative_minutes` handles local timestamps after time zone normalization. `source` checks increasing consecutive offsets, consistent overlaps and the total length. Supply the same numeric precision for the cache and its continuations. A local digest helper is available for integrity checks.
2. Instantiate `Plan` with the reference boundary, window length, eligibility minimum, successive segment sizes, online and offline limits, pressure column indices and simulation scale. Offsets and durations are in minutes. Segment sizes count qualified windows. Every rule uses the logical intersection of its tests. The first pressure channel drives the load command. `get_profile` provides the grid-only path.
3. Supply raw observations as an iterable of blocks. Each block maps every pressure and offline-test column number to a pair of equal-length arrays containing minute offsets and sample values. Repetitions within a minute are allowed. Keep all samples for a minute in the same block. `read_inline_workbook` optionally handles local two-column inline-text spreadsheets with a header. Callers with other formats can supply the arrays directly.
4. Call `derive` with the grid, raw blocks, plan, endpoint of event coverage, a list of disjoint half-open event intervals and positive transition gaps to test. For profile-only processing use a zero coverage endpoint and an empty event list. The optional prior profile is checked against the reconstructed prefix. All processing is local.
5. Call `summarize` on the returned structure. Supply the coverage channel as a zero-based position in the pressure list, minimum sample count, prefix length for the final segment, task durations in minutes, a load factor and two simulated tariff thresholds. The returned dictionaries contain local results, never publication-ready records.

## Calculation details

Each complete window is evaluated on its own side of the reference boundary. Each raw channel contributes its within-minute median. Any contradictory sample vetoes that minute for the veto sensitivity check. The implementation forms separate empirical reference distributions for processed active, directly observed active and directly observed all-minute values, counting ties at the right endpoint. It maps the primary processed percentile linearly to the simulated load interval. Rank correlations use mean ranks for ties. Sign comparisons and absolute load changes use adjacent periods only.

The outage screen compares the first and longest offline runs. A bridge may cross a short transition with no online minute. Bridged minutes are excluded from credited duration. Direct support requires all offline-test channels to have observations with no contradictory sample. Summary calculations retain coverage and segment checks even when a series is constant or a sensitivity subset is empty. Undefined correlations are returned as `None`.
