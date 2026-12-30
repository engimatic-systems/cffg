---
id: cap-hn8q
status: closed
deps: []
links: [cdr-d5zu, chgr-jy7r, cwp-b6s3]
created: 2026-12-23T20:09:47Z
type: task
priority: 1
assignee: coopwilliams
parent: cap-wy3h
tags: [hybrid, wave15, research]
---
# Release exact history-reduction fixtures and a reproducible prototype

## Why / Capability

Two paths can end in the same regime yet imply opposite actions after a
late fix. Reproduce that mechanism without access to a study or its scorer.

## Acceptance Criteria

- Start from D12 and Noumenal 5c381da3. Reproduce the D23 reversals at
  every K=2…16 and the late-fix decision. If the old branch is unavailable,
  rederive the reference from archived results. Include an independent
  exhaustive switching tree with correlated vector state.
- Within a regime merge .9999 N(0,1) + .0001 N(10,1). With Y|X ~ N(X,1)
  and Y=10, check the change in P(X>8) from .997661 to .00001356.
  Verify the reversal between paying 1 and risking loss 1000 on X>8
  despite a local forward KL upper bound of only .004975 nats.
- Declare stakes in preferences. Prove the local KL direction and both
  signs of later evidence error. Check posterior mass, mode identity and
  counts, exact log zeros, missing fixes, vacuity, improper covariance,
  roundoff asymmetry and failure reporting at f32/f64 and 10–100× scale.
- Publish immutable public model inputs, expected values, tolerances and
  a pinned prototype outside the wheel for one-per-mode and bounded
  histories. Include the reduction choices, capacity and independent
  members where expressible. No external weight manager. Verify replay
  and report approximation and enumeration costs separately.

## Design & Guardrails

- Close on reproducible mathematical evidence alone. No private cases,
  validation selection, task grading or promotion here. FGBench `FGB-r3ai`
  consumes these artifacts and separately supplies evidence to `cap-wy3h`.
- Architecture row Derived component coordinate. Check host/JIT and
  single/vmap prototype parity. Flooding/scheduled and archive changes
  N/A for this reference. No mandatory application or branch dependency.

## Notes

**2026-12-23T20:52:34Z**

Can a cheap merge change an action? Yes. The scalar check gives matched mean .001, variance 1.009999 and local bound .5 log(1.009999). High confidence in this example. Runnalls (https://www.cs.kent.ac.uk/pubs/2007/2797/) bounds local reduction. The deployment effect is open. Why every start? On 800 completed pairs, 740 vs 600 wins gives +17.5 points. If only the bank times out on 200 other pairs and baseline wins 150 there, the all-start gain is −1 point. Exact arithmetic on a synthetic example. See also Noumenal 5c381da3 and Poupart & Boutilier (https://arxiv.org/abs/1301.3887).

**2026-12-27T11:41:17Z**

Pre-code design check — Derived component coordinate. No IR, Arena, Engine, agent, schedule, serialization or learning extension. Keep one pure JAX update in tests/oracles and immutable public fixtures in tests/fixtures. Reuse Gaussian propriety and established order of motion, conditioning and destination branching. Internal log weights and fixed capacity include the one-per-mode case. No removal from production, its destination-driven IMM and learner component banks solve different problems. Compare independent members where expressible. Check eager/JIT and single/vmap. Flood/scheduled and new checkpoint migration N/A. Pin replay to source and input hashes.

Reject empty support, improper active covariance, missed capacity, nonfinite score and material asymmetry. Exercise exact log zeros, missing fixes, dtype-scale skew, rare tails and 10–100× scale in both precisions. Compare exact enumeration separately from bounded costs. No live study or adoption decision.

**2026-12-27T11:41:17Z**

Probes — What was reversed? D23 §4 and tests/test_noumenal_bank.py give opposite signs of later evidence for ±3 merged, but the K sweep is in 5c381da3:experiments/noumenal/reversal.py (seeds 20–35) and the independent late decision in tests/test_noumenal_rescue.py. Use both and lift the sign witness to every K. What can be shared? kernels/gauss.py propriety and independent Gaussian solves, not agents/regime_filter.py destination motion. Which way is KL? Forgetting labels contracts D(original || matched), not the reverse. Direct scalar conditioning gives tails .997660994 vs .00001356336, merged minus exact log evidence +.031085 at 5 and −15.662813 at 10. High confidence from source inspection and independent algebra.

**2026-12-27T11:58:36Z**

Released D23-v1, pinned public data and reference code in tests, with derivation and separate costs in notes/benchmarks/history-reduction.md. Reproduced the historical 16 tapes for K=2–16, the late target reversal and the rare-tail loss. The exact block Gaussian oracle checks every positive correlated path. A new stress test caught equal extreme surprise erasing 80/20 odds and losing conditional proportions inside a rare mode. Centering the shared log terms preserves both.

uv run --frozen pytest -q tests/test_history_replay.py tests/test_history_reduction.py passed 25. The unpadded slow timing replay passed separately. All five hashes verified. uv run python tools/dashboard.py --run-suite passed 4,174 in 378.80s. No production extension, study, or default change. cap-wy3h still requires separate evidence and a decision.
