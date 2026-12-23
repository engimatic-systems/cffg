# Downstream cognition trials

[Protocol](noumenal-protocol.md) · [Sensor derivation](../../docs/derivations/D22-recognition-sites.md) · [Reduction proof](../../docs/derivations/D23-mode-banks.md) · [Search](../../docs/derivations/D24-mixed-search.md)

## Reproduce

Use Python 3.12 and a clean checkout of hybrid-aif at
`1ec05fb890b0b1f2cba1d930908d88d4cc9e22e7`. The export script executes
the upstream examples in their own uv environment. Review the referenced
code before running. The remaining processes use CFFG's frozen environment.
No external Python project needs an editable installation.

```sh
sh experiments/noumenal/reproduce.sh /tmp/harbor /path/to/hybrid-aif
uv run --frozen python -m experiments.noumenal.report /tmp/harbor ~/agent-share/noumenal-trials
```

The renderer can also run on the unzipped measurements. Its JSON records
include SHA-256 checksums of the input files. The draft in
`experiments/noumenal/promotion.txt` is a proposal for consideration.

## Results on Apple M2 Max CPU

| Comparison | Result | Limit |
|---|---|---|
| Prior swap | Corrected 0.239 vs naive 0.489 nats. Continuous RMSE 0.557 vs 0.662. | Stable class-conditional sensor. 16 audited graphs per head. |
| Forced reversals | K=2, 4 and 8 position discrepancies 1.94e-5, 7.98e-9 and 1.82e-15. Warm median 0.19, 1.00 and 7.16 ms per batch of 16. | Full JAX sweep to 16, model reference only. |
| Original settings | Boat max score discrepancy 4.3e-14. All 12 Rover first options agree, max discrepancy 2.34e-5. Robot conditional integration within 1e-8 of direct reference. | The robot rolling approximation differs by up to 0.0164 drive units from the integral. |
| Buoy diversion | Fine / coarse / disabled mean miss 1.987 / 1.985 / 3.057. | 32 eight-step paired trials. Fine thrust used less squared effort than coarse. |
| Rover approach | Fine / coarse / separate arrived in 89.06% / 38.28% / 87.24%. | Pre-aligned to the chosen point. Battery model frozen. |
| Robot gear | Fine / coarse / fixed mean miss 0.890 / 0.890 / 1.069. | 48 targets × 96 predictive worlds. The model supplies the test physics. |

## Joint decision and its failure mode

In each of 2,000 trials (seed 501) a target passes the east gate 10% of
the time and west otherwise. At a gate $g=\pm3$ m, $X\sim N(g,0.35^2)$.
The same trained classifier as D22 sends log odds rounded to half units
and clipped to [−6,8]. Each possible observed code gets a CFFG update.
This quantization can degrade calibration. Cross the two possible gates
with two equally likely current directions. D23 reduces the four histories
to two or keeps all four. Then observe $Y\sim N(X,2.1^2)$ and add an
unobserved drift of ±0.5 m. No true state enters planning.

The launch picks a gate and trim within ±0.9 m. For each action $a$ use
the D24 curve for standard normal evidence on the standardized residual,
restoring the log scale, then sum out the worlds. This scores
$-\log \sum_j w_j N(a;m_j,v_j+0.45^2)$. A catch requires absolute
distance at most 0.45 m. Reusing a training prior, merging before the
fix and disallowing trim are distinct ablations.

| Controller | Catch | Mean miss | Correct gate |
|---|---:|---:|---:|
| Four histories | 41.65% | 0.694 m | 96.95% |
| Two histories | 39.90% | 0.814 m | 96.00% |
| Posterior as likelihood | 40.00% | 0.859 m | 93.90% |
| Four histories, no trim | 42.45% | 0.696 m | 96.95% |

Keep four histories and mean miss falls by 12.1 cm (95% interval 8.7–15.5).
The capture difference is +1.75 points (−0.70 to +4.20). Paired
stratified bootstrap uses 2,000 replicates preserving gate counts.
The simulator and network are fixed. No claim of field validity follows.

**Post hoc follow-up.** The no-trim result motivated a separate seed 503
sample of 2,000 trials. Maximize the mixture probability inside the catch
interval by differencing Gaussian CDFs at its boundaries. The same search
budget yields 44.05% versus 41.25% with the smooth score (+0.30 to +5.25
points for the paired difference). Mean miss rises from 0.658 to 0.685 m.
The CDF rule is a downstream utility calculation. Only the smooth score
uses a conditional CFFG energy curve. There is no engine change.
