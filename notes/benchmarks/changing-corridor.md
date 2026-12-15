# Changing-Corridor Preregistered Readiness Study

Historical readiness receipts extracted from `LIMITATIONS.md` (`H7`, ticket `ctcp-qodi`).

The two-position, two-mode changing-corridor study stopped at its
pre-change readiness check in both preregistered development protocols.
At least 16 real probe visits and forecast parameter novelty at or below
0.08 nat on each of the last eight warmup ticks were required. The table
shows the maximum over those eight ticks. The two worlds share the same
physical trajectory before the scheduled change.

| Warmup protocol | Development seed | Probe visits | Stationary maximum (nat) | Changing maximum (nat) | Development cells passed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Alternating left/right | 19501 | 33 | 0.01476 | 0.08897 | 2/6 |
| Observed-position/mode acquisition | 19511 | 45 | 0.01114 | 0.14709 | 2/6 |
| Observed-position/mode acquisition | 19512 | 53 | 0.00948 | 0.05189 | 6/6 |

The changing learner with ordinary planning transitions had the same
warmup novelty as the changing learner with transition P-substitution.
The shared actions and observations determine both posteriors. On tick 126
of seed 19511 the probe stayed at the left endpoint, an outcome with
probability 0.08 under the unchanged environment. Its forecast novelty rose
from 0.0609 to 0.1471 nat at the next tick. All six formal seeds remained
sealed. Post-change prediction, information seeking, task success and
comparative compute therefore remain unmeasured. Cooper retained the
sustained-settling requirement and stopped this comparison. The frozen
development tapes and receipts are in `notes/changing-corridor-readiness`.
Ticket ctcp-qodi records the source versions and replay commands.

An offline replay of seed 19511 compared the stored forecasts with an exact
learner that keeps every possible time of the last reset. Both used the same
0.005 reset probability on every tick and saw the same 45 probe outcomes.
Immediately before the probe stayed put, the library gave that outcome a
2.51% chance. The exact learner gave it a 9.50% chance. At the next decision,
forecast novelty reached 0.14709 nat in the library and 0.08228 nat in the
exact learner. Both crossed the 0.08 ceiling on that tick alone in the final
eight. With a fixed movement rule, the exact learner peaked at 0.01114 nat
in that window. Compressing the reset histories into a single Beta distribution
amplified the spike. Retaining the full history still leaves this seed short
of readiness. The frequency of such spikes across trajectories remains unknown.
The [replay tool](../../tools/changing_corridor_exact_replay.py) reproduces the
[128 pre-action forecasts](../changing-corridor-readiness/v2/exact-replay-19511.json).
