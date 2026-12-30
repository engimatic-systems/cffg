---
id: cdr-091t
status: open
deps: []
links: [cdr-9z9j]
created: 2026-12-17T19:57:30Z
type: feature
priority: 3
assignee: coopwilliams
tags: [derivation, hybrid, recurrence, bounds, parked]
---
# Certify multi-slope destination-softmax mode decisions with the Gaussian Propeller bound

## User Story

As an autonomy engineer diagnosing which hidden dynamics regime explains a 6-way (or general $K$-way) multi-directional transition under noisy continuous state beliefs, I want a linear-growth upper bound on the multi-slope Gaussian log-sum-exp normalizer, so CFFG can provably certify when a multi-directional driven regime beats a flat null mode instead of misclassifying it at 11% under quadratic Jensen penalties.

## Why / Capability

When a switching source has $\ge 3$ genuinely distinct destination slope directions, two-slope reduction (`cdr-9z9j`) does not apply and `D18`'s shifted-Jensen penalty grows quadratically in drive strength. Splitting whitened logits $a + H G = (a + B G) + (H - B)G$ and bounding $\mathbb{E}\max_j (P(H - B)G)_j$ via the independently verified Gaussian Propeller theorem $\sum_j \|m_j\|^2 \le \frac{9}{8\pi}$ (OpenAI Family 096, `lean/docs/096.md`; Heilman `arXiv:2610.32158`) gives the jointly convex upper bound $\mathbb{E}\,\mathrm{LSE}(a + H G) \le \mathrm{LSE}_j(a_j + \|B_j\|^2 / 2) + \frac{3}{\sqrt{8\pi}}\|P(H - B)\|_F$, cutting growth to linear in $\|H\|$ and raising the 6-slope $H = 4 I_6$ lower source-probability bound at log-odds `+4.6` from `11.23%` to `57.97% > 50%` (numerical reference `74.02%`).

## Acceptance Criteria

1. Derive the Propeller + Jensen split bound, its exact replication invariance after merging identical slope rows in the denominator, and its joint convexity in $(a, H, B)$ in `docs/derivations/D18-destination-softmax-recurrence.md` (explicitly documenting why Gaussian partition geometry does not transfer to discrete parents in `D19`).
2. Implement a `jax.vmap`-clean multi-slope normalizer upper-bound and source-decision certificate solver minimizing over $B$ with globalized convex updates and an explicit optimizer stationarity residual, retaining $\min(\text{Propeller+Jensen}, \text{Shifted-Jensen})$ so it never loosens `D18.3` ($B = H - \mathbf{1}u^\top$ recovers shifted Jensen; $B = 0$ gives the linear bound) and reporting `CERTIFIED_WIN`, `CERTIFIED_LOSS`, or `INCONCLUSIVE` against source log-odds thresholds.
3. Reproduce the 6-destination $H = 4 I_6$, incoming log-odds `+4.6` benchmark (`penalty <= 4.2781` nats, driven probability `>= 57.97%` vs. shifted-Jensen `<= 6.6667` / `>= 11.23%` and Laplace/Sobol reference `3.5530` / `74.02%`), and sweep label counts ($K \in [3, 64]$), offsets, equal-row replications, and nearly parallel slopes to characterize Frobenius-norm looseness.
4. Hostile inputs & follow-on gate: test zero-variance / rank-deficient drives, exact `NEG` destination beliefs, `float32`/`float64` guards near the nonsmooth $\|P(H - B)\|_F = 0$ locus, and $d = 64, K = 64$ scale; evaluate subgradient/smoothing residuals required for stationary Gaussian drive messages and record a go/no-go boundary before registering an iterative VMP message rule.

## Design & Guardrails

- Change-path row: **Runtime numerical or status invariant** (`docs/derivations/D18-destination-softmax-recurrence.md`, destination-softmax certificate helpers and tests, `docs/LIMITATIONS.md`).
- Duplicated execution surfaces: verify `host/JIT` and `single-instance/vmap` batching; `flooding/scheduled` and `current/legacy checkpoint` are `N/A` for the score certificate stage.

## Notes

**2026-12-26T08:00:00Z**

Parked (P3 / Deferred Cordon) during roadmap hygiene pruning (zero active dependents). Reopen only when a >=3-slope destination-softmax model stalls under shifted Jensen bounds.
