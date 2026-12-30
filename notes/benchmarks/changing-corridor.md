# Changing-Corridor Readiness & Reset-History Replay

[← Benchmarks Index](README.md)

## Question
How closely does the single-Beta reset-hazard approximation ([D1a](../../docs/derivations/D01-dynamics-curiosity.md)) track an exact full-history learner during warmup before an environment shift?

## Warmup Readiness Results (2-Position, 2-Mode Corridor)
Readiness required $\ge 16$ probe visits and forecast parameter novelty $\le 0.08\text{ nat}$ across each of the final 8 warmup ticks (hazard $h = 0.005$):

| Warmup Protocol | Seed | Probe Visits | Stationary Max (nat) | Changing Max (nat) | Cells Passed |
|---|---:|---:|---:|---:|---:|
| Alternating left/right | 19501 | 33 | 0.01476 | 0.08897 | 2 / 6 |
| Observed-position/mode | 19511 | 45 | 0.01114 | 0.14709 | 2 / 6 |
| Observed-position/mode | 19512 | 53 | 0.00948 | 0.05189 | 6 / 6 |

## Exact Replay Diagnosis (Seed 19511)
On tick 126 of seed 19511, the probe stayed at the left endpoint (an $8\%$ event under the unchanged dynamics), causing a novelty spike on tick 127:

| Learner | Pre-Event Stay Probability | Post-Event Novelty Peak (nat) |
|---|---:|---:|
| **CFFG single-Beta projection (`D1a`)** | 2.51% | 0.14709 |
| **Exact full-reset-history learner** | 9.50% | 0.08228 |
| **Stationary Dirichlet control** | — | 0.01114 |

**Takeaway:** Compressing all possible reset times into one Beta mixture sharpens rare-event novelty spikes ($0.147$ vs. $0.082\text{ nat}$), though even the exact reset-history learner crossed the $0.08\text{ nat}$ ceiling on that outlier draw.

## Reproducers
- Exact replay script: [changing_corridor_exact_replay.py](https://github.com/engimatic-systems/cffg/blob/bc4868af9bf35e0521b7f39972894a383214920b/tools/changing_corridor_exact_replay.py)
- Stored 128-step forecast tape: [exact-replay-19511.json](../changing-corridor-readiness/v2/exact-replay-19511.json)
