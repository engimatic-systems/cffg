# Joint categorical prediction

[D05.1a](../../docs/derivations/D05-hybrid-gfe-epistemics.md#joint-categorical-inputs)
uses the normalized sensor channel for prediction. The local solve preserves
joint parent dependence on its chosen support face.

## Workspace

Run `uv run pytest -s -m slow tests/test_predictive_channels.py`. The CPU
backend reports XLA temporary bytes for a complete local solve with 64 outcomes,
binary parents, one fixed preference and independent random weights (seed 14).
The dense column counts one array of physical likelihoods. The kernel also
computes marginals, messages, diagnostics and energy. XLA allocations vary by
compiler and platform. Compiling an entire Engine includes additional storage.

| Parents | dtype | Noisy-MAX | Additive logits | Dense likelihood |
|---:|---|---:|---:|---:|
| 2 | float32 | 6,584 | 4,136 | 1,024 |
| 8 | float32 | 463,352 | 264,872 | 65,536 |
| 16 | float32 | 1,642,488 | 1,118,056 | 16,777,216 |
| 2 | float64 | 11,384 | 6,696 | 2,048 |
| 8 | float64 | 925,368 | 528,872 | 131,072 |
| 16 | float64 | 3,283,768 | 2,235,304 | 33,554,432 |

Small dense models can be cheaper. At 16 parents the largest reported temporary
allocation total is under one tenth of the corresponding dense likelihood.
Blocking limits memory. The exact contraction still visits each combination.

## Conditional response and policy

Run `uv run pytest tests/test_multiparent_gfe.py tests/test_logit_bound.py`.
Two causes produce an observed effect. The second cause and the action jointly
determine a future outcome facing a live preference. A separate oracle eliminates
the observation by enumeration and optimizes the predictive joint and preference
simplexes directly. Values below give the probability of action 1 in float64.

| Channel | First cause | Engine | Oracle |
|---|---|---:|---:|
| Noisy-MAX | Unknown | .43066 | .43066 |
| Noisy-MAX | Confirmed | .56291 | .56291 |
| Noisy-MAX | Ruled out | .36186 | .36186 |
| Additive logits | Unknown | .41303 | .45852 |
| Additive logits | Confirmed | .52728 | .52728 |
| Additive logits | Ruled out | .40813 | .40813 |

Before the reveal, the additive observation's product conditional raises the
total score from 2.16200 to 2.41361 nats. Given the fitted observation cavity,
the predictive messages, joint entropy, parent covariance and signed GFE
components match independent optimization. The separate [D19 count
control](../../docs/derivations/D19-multiparent-categorical.md)
isolates that approximation at 16 inputs.
