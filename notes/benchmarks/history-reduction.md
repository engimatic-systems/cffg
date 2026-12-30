# History reduction replay v1

[D23](../../docs/derivations/D23-mode-banks.md) gives the derivation, local
KL direction and late decisions. This is a public model calculation.
No study files, training, environment access or task scorer enter the replay.

## Reproduce

From the CFFG checkout with the committed lockfile, run

```sh
(cd tests && shasum -a 256 -c fixtures/history-v1.sha256)
uv run --frozen pytest -q tests/test_history_reduction.py tests/test_history_replay.py
uv run --frozen pytest -q -s -m slow tests/test_history_replay.py
```

The [manifest](../../tests/fixtures/history-v1.sha256) pins the numerical
prototype, adapter, independent oracle and two JSON files. Retain this
version as a unit. New model inputs or tolerances require a new version.

| File | Contract |
|---|---|
| [Inputs](../../tests/fixtures/history-v1-inputs.json) | All observations, matrices, variances, mode probabilities, decisions, losses and budgets. A null vector means missing. |
| [Expected](../../tests/fixtures/history-v1-expected.json) | Exact outputs indexed by tape then tick. Columns are mode-1 probability, position mean, variance and incremental log evidence. Late and vector records declare their own columns. |
| [Adapter](../../tests/history_cases.py) | With `tests` on the import path, `reversal(k, dtype)` gives the inputs to `sweep(*args, k)`. `correlated(width, dtype)` gives the inputs to `replay(*args, capacity)`. |
| [Prototype](../../tests/oracles/history_reduction.py) | Inspect every status before using weights, moments, merge pairs, local bounds and log evidence. `None` retains one history per live mode. Slots never transfer weight across modes. |

The [exhaustive oracle](../../tests/history_reference.py) recomputes all 192
scalar prefixes and independently conditions each correlated vector path.
The vector counts at the four prefixes are 2, 3, 6 and 12. The final
mode-1 mass is .7304064175 and cumulative log evidence is −10.00645434.
The [replay tests](../../tests/test_history_replay.py) also compare four
independent one-Gaussian `Colony` members with the corresponding posteriors
and absolute observation costs. They do not reweight members externally.

### Precision

For each $K=2,\ldots,16$ the expected file records the maximum absolute
discrepancies by column and mean absolute position discrepancy. Zeros in
these error targets mean below reporting precision. The underlying exact
values are still checked. Use the file's relative rounding allowance
$10^{-4}$ plus 48 f32 or 256 f64 machine epsilons for the four maxima and
8 epsilons for the position mean. Direct and vector checks use 128 epsilons.
The tiny tail probability is checked relatively. Compare log masses before
conversion to probabilities when testing exact absence.

## Forced reversals

The [inputs](../../tests/fixtures/history-v1-inputs.json) preserve the fixes
from Noumenal `5c381da3`, `experiments/noumenal/reversal.py`. For provenance,
split each JAX PRNG key 20–35 into process and sensor keys for 12 standard
normal f64 draws each. The generating path starts at zero and forces modes
1, 0, 1 for four readings each. The first reading precedes motion, so only
11 actions and process draws contribute. Inference instead uses the declared
persistent transition law, initial variance .25 and equal mode probabilities.
Errors below compare to that law's exact conditional distribution.

On 2026-12-27, Apple M2 Max CPU, JAX 0.10.2, NumPy 2.5.1, SciPy 1.18.0,
double precision. One warmup followed by seven synchronized batches of 16
tapes. Inputs already resident. The bounded timings include readout at all
12 steps. Each executable uses its actual capacity with no padding to 16.
Lowering and compilation are separate. The short tests also sweep every
capacity with a shared padded shape, in both precisions.

**Enumeration** took a median 2.351 ms per batch in NumPy, reaching 4,096
paths per tape on the final reading. **One Gaussian per live mode** took
0.251 ms in JAX after a 0.562 s build and matched the two-slot row.
Both modes stay live on this input. A separate sparse test distinguishes
these policies after a mode disappears.

| Slots | Build s | Warm median ms | Mean absolute position error | Maximum mode mass error | Maximum log evidence error (nats) |
|---:|---:|---:|---:|---:|---:|
| 2 | .451 | .238 | 1.9381e-5 | 4.63e-4 | 5.46e-3 |
| 3 | .552 | .439 | 1.4403e-6 | 9.13e-5 | 1.16e-4 |
| 4 | .521 | .919 | 7.9807e-9 | 1.15e-8 | 2.93e-6 |
| 5 | .587 | 1.475 | 2.1154e-12 | 2.45e-10 | 2.45e-10 |
| 6 | .608 | 2.350 | 2.6694e-13 | 1.50e-11 | 6.58e-11 |
| 7 | .615 | 3.391 | 2.9599e-14 | 1.49e-11 | 1.50e-11 |
| 8 | .655 | 4.768 | 1.7835e-15 | 4.60e-14 | 6.34e-13 |
| 9 | .593 | 6.348 | 1.7660e-16 | 1.33e-15 | 2.13e-14 |
| 10 | .587 | 8.268 | 1.8138e-16 | 1.11e-15 | 2.13e-14 |
| 11 | .651 | 11.051 | 1.9424e-16 | 1.11e-15 | 1.78e-15 |
| 12 | .638 | 14.251 | 2.1206e-16 | 8.88e-16 | 2.66e-15 |
| 13 | .667 | 17.373 | 1.9717e-16 | 8.88e-16 | 2.66e-15 |
| 14 | .647 | 20.779 | 2.1437e-16 | 9.99e-16 | 1.78e-15 |
| 15 | .608 | 25.345 | 2.2767e-16 | 1.11e-15 | 2.66e-15 |
| 16 | .643 | 30.291 | 2.3447e-16 | 9.99e-16 | 2.00e-15 |

For two modes, scoring all pairs again after each merge costs up to
$O(K^3d^3)$ work and $O(K^2d^2)$ temporary storage per transition.
The retained state uses $O(Kd^2)$ storage. For this scalar f64 model it is
28 bytes per slot (one int32 ID and three f64 values), excluding the saved
trace, temporary arrays, heap overhead and compilation caches.
Enumeration doubles the number of histories each transition. These timings
compare two implementations on a short fixed horizon. They cannot determine
which budget, if any, is appropriate for a downstream task.
