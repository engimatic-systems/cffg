# In-graph Gaussian interval qualification

These CPU runs on an Apple M2 Max use the P4 reactor in
`tools/cstr_runtime_fixture.py`. All bounds are unit-height indicators on
coordinate 3, with normalized support $[-1,1]$. The actuator conversion is
$298.5+3.5 u$ kelvin. The numbers describe simulator inputs only.

## Independent controls

The centered equicorrelated 15-D box passed in both site orders before the
reactor runs. EP gave first mean −0.1967518405 and cost 5.1624455570.
Common-component quadrature gave −0.1967491060 and 5.1624353968. Tolerances
were 1e−8 against the EP fixed point and 2e−5 against the integral.

For archived seed 1 decision 0, each frozen transition uses its own filtered
Taylor chart. The unbounded evidence cost is 37.59375587. All 15 interval
sites are present in the serialized model. Adaptive execution relinearizes the
transitions as interval information enters their input cavities.

| H15 float64 mixed schedule | Status | Iterations | Outer residual | First command | Energy, nats |
|---|---|---:|---:|---:|---:|
| Frozen, cold budget 100 | Diverged, inner failure | 88 | nonfinite | withheld | withheld |
| Frozen, cold budget 256 | Converged | 137 | 1.05e−7 | −0.67371817 | 51.94986692 |
| Frozen, continuation budget 100 | Converged | 57 | 1.12e−7 | −0.67371813 | 51.94986655 |
| Adaptive, cold budget 100 | Converged | 91 | 2.26e−7 | −0.64201600 | 49.52253309 |

The staged run uses the same connected graph at half-widths 4, 2, 1.5, 1.25,
1.125 and 1, consuming 2, 5, 9, 10, 14 and 17 iterations respectively.
Only the last stage can supply the command. Every stage must converge.
Adaptive commands range from −0.642017 to 0.937464. Their largest shift from
the frozen solution was 0.08310. The two objectives use different charts.

## Frozen uncertainty and entropy

The original `tools/cstr_box_oracle.py` forward estimate gave first command
−0.67367421 and log mass −14.36375230. The independent moment calculation used
12 independent Sobol scrambles of $2^{18}$ points per order, seed 189, with
narrowest marginal standardized interval first and a reversed-order check.
It accumulated offsets around each replicate mean and included between-replicate
covariance. For original action covariance $C$, whitened draw $z$ and box
mass $p_B$, truncated entropy is

$$H_B=\tfrac12(15\log(2\pi)+\log|C|+E_B[z^Tz])+\log p_B.$$

The score adds $-\log p_B$ exactly once. D15.2 lifts the moments with the
original state-to-command regression. EP covariance is reconstructed by adding
the fitted site precisions to the full Gaussian precision. Its command variances
match the graph within 2.3e−9. EP entropy uses prior cross-entropy minus the
EP energy increment, retaining the site corrections.

| Quantity | Reference or max SE | Ordering drift | EP absolute error |
|---|---:|---:|---:|
| First command | −0.67370384 | ≤9.01e−5 | 1.43e−5 |
| Energy | 51.95746091 | 1.08e−4 | 0.0075944 |
| Truncated entropy | −11.16393282 | 0.002112 | 0.008993 |
| All lifted means, maximum SE | 1.41e−4 | 9.01e−5 | 1.44e−4 |
| All lifted covariances, maximum SE | 7.77e−5 | 7.19e−5 | 2.16e−4 |

The empirical gate compares each order's SE and pooled versus individual
ratio shift, plus ordering drift, against 0.003 nat in log mass and energy,
0.01 nat in entropy and 0.002 in each mean and covariance entry. Both
$2^{16}$ and $2^{18}$ passed. The fine primary energy and entropy SEs are
0.000188 and 0.001230 nat. These diagnostics provide no deterministic enclosure.
The D15a fixture comparison thresholds of 0.01 in normalized means, covariances
and correlation and 0.01 nat per site were met on these estimates. Maximum
command Pearson error was 0.00897. This single-window check does not qualify a
general frozen controller or change the two-coordinate D15 cap.

## Seed 1 tick 20

Use the archived first seven readings for the H2 refusal in the earlier study.
This is separate from decision 0's H15 comparison. Every row converged using
the mixed schedule with requested tolerance 1e−6 and native precision guards.

| Precision and model | Iterations | Outer residual | Energy | Raw or applied $u$ | Clipped baseline |
|---|---:|---:|---:|---:|---:|
| float32 unbounded | 19 | 1.75e−6 | −18.82006836 | −0.59578198 | −0.59578198 |
| float32 two sites | 29 | 4.06e−6 | −18.70046997 | −0.53542870 | — |
| float64 unbounded | 1 | 8.98e−12 | −18.82012848 | −0.59578017 | −0.59578017 |
| float64 two sites | 25 | 8.54e−7 | −18.70060686 | −0.53542777 | — |

Both bounded commands come from `Engine.interval_command`. The unbounded
means were already feasible, so clipping leaves them unchanged.

## Connected scale and reproduction

Float64 AR(1) chains with correlation 0.6 and support $[0,1]$ used the mixed
schedule with tolerance 1e−7. Elapsed seconds include construction, compilation
and execution. Persistent bytes include model parameters. Local costs are mean
synchronized wall times for 500 calls to a warmed jitted `interval_moments`
on unit Gaussian vectors of the indicated length. Timing runs shared the host.

| Sites | Iterations | Seconds | Bytes | Max mean error | Max variance error | Total cost error | Local batch µs |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 10 | 16.99 | 8,728 | 3.08e−6 | 6.16e−7 | 7.98e−5 | 50.71 |
| 500 | 10 | 17.48 | 87,928 | 3.08e−6 | 6.16e−7 | 8.07e−4 | 227.86 |

Reference moments use order-32 Markov quadrature. Reproduce the archive
comparisons at [revision bc4868af](https://github.com/engimatic-systems/cffg/blob/bc4868af9bf35e0521b7f39972894a383214920b/tools/qualify_interval_ep.py) using the paired study inputs, which remain outside Git.

```sh
D=~/agent-share/cffg-reactor-paired/run/seed-01/directed
uv run pytest -m slow -s tests/test_coupled_intervals.py -k 'equicorrelated_control or long_connected'
uv run python tools/qualify_interval_ep.py "$D/decision-00.json" --mode frozen --continuation --output /tmp/frozen.json
uv run python tools/qualify_interval_ep.py "$D/decision-00.json" --mode frozen --budget 256 --output /tmp/cold.json
uv run python tools/qualify_interval_ep.py "$D/decision-00.json" --output /tmp/adaptive.json
uv run python tools/cstr_box_moments.py "$D/decision-00.json" --exponent 18 --frozen /tmp/frozen.json --output /tmp/moments.json
for dtype in float32 float64
do
  for mode in adaptive raw
  do
    uv run python tools/qualify_interval_ep.py "$D/decision-20.json" --horizon 2 --mode "$mode" --dtype "$dtype" --output "/tmp/tick20-$mode-$dtype.json"
  done
done
```
