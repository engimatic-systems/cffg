---
id: cff-toie
status: closed
deps: [cff-czln, cff-94mg, ct1r-ul0i]
links: [cdr-d5zu]
created: 2026-12-14T21:52:30Z
type: feature
priority: 2
assignee: coopwilliams
tags: [reduce-limitations, gfe, goals, hybrid]
---
# Generalize P_SUBSTITUTION to interior edges and support learned-sensor goal lowering

## Why / Capability

Audit 3.6, 3.4 and 1.7 stem from treating preferences as special terminal leaf
priors glued onto fixed factors: `discovery.py` forces `P_SUBSTITUTION` on
`matrix_cat` and `gaussian_mixture*` to swallow one leaf goal factor (`3.6`),
`goals.lower` rejects sensors owned by `Learnables` (`3.4`), and `RollingAgent`
blocks simultaneous sensor and preference learning (`1.7`). Generalizing
`P_SUBSTITUTION` onto interior edges lets flexible, projected, hierarchical and
inferable goals be ordinary variables wired via existing factor families—with
zero new goal types.

## Acceptance Criteria

1. Derive the interior-edge `P_SUBSTITUTION` objective for `matrix_cat`,
   `gaussian_mixture` and `gaussian_mixture_linear` in
   `docs/derivations/D05-hybrid-gfe-epistemics.md` before changing admission,
   excluding downstream coupling from the node score (as in `D1`) so live
   downstream factors and interior $+H[q(y)]$ never double-count pragmatic risk.
   Prove exact same-approximation agreement between absorbed and explicit
   terminal goals (including equiprobable $\mathcal{N}(\pm 2, 1)$ probe vs.
   $\mathcal{N}(0, 1)$ idle under goal $\mathcal{N}(0, 2/0.66)$, preserving
   invariance under both `D05`'s general-$K$/unequal-covariance collapsed-Gaussian
   MI `0.80471896` with `[0.52157080, 0.69314718]` diagnostic bounds and
   `cdr-d5zu`'s certified two-regime shared-covariance 11-term Gaussian-softplus
   MI `0.63272019` so the two tickets compose in either landing order). Then
   vary a live latent goal parent connected via `gaussian_linear`, checking
   input feedback, selector odds, edge corrections, goal posterior and total FE
   against independent elimination.
2. Implement pure `jax.vmap`-clean interior-edge `P_SUBSTITUTION` kernels
   (`jnp.where` / `jax.lax.while_loop`, zero host `float()` branches), solving
   stationarity against incoming cavity $\mu_{\text{down}}$ and emitting
   $\tilde{q}(y)/\mu_{\text{down}}(y)$. Exercise exact-zero support, vacuous
   inputs, signed or rank-deficient $\mu_{\text{down}}$ with proper combined
   precision, float32/64 and $10\times$ state/regime scale.
3. `3.4 & 1.7b`: Admit `goals.lower` on Dirichlet-learned `matrix_cat` sensors
   for both BFE and GFE, and support joint sensor-`A` + preference-`C` learning:
   `A` accumulates strictly on realized filter `observe()` evidence while `C`
   preserves Fig. 5 idempotent stage-on-plan, `reset_episode` commit and pending
   checkpoints across save/restore (comparing `A`-only, `C`-only and joint runs).

## Design & Guardrails

- Change-path rows: **New factor or rule family** (`specialized/discovery.py`,
  `hybrid_gfe.py`, `rules.py`, `ledger_terms.py`) and **Learnable or checkpoint
  feature** (`goals/lowering.py`, `agent.py`). Zero new goal IR types.
- Duplicated execution surfaces: verify `host/JIT`, `flooding/scheduled`,
  `single-instance/vmap` (3-member permuted `Colony` test) and `current/legacy
  checkpoint` compatibility for joint `A` + `C` rolling agents.

## Notes

**2026-12-23T07:00:02Z**

How does a live parent affect the ledger? D01 Prop. 4, Part II (11)–(22), D05 Prop. 4 give the output quotient and node-only entropy terms. Gaussian elimination leaves one risk. With unit parent and noise the probe gives signed precision -0.3 and parent variance 1.75. High confidence for held state coordinates. A fully optimized conditional would require a different D05 input approximation.

**2026-12-23T07:07:07Z**

Derived the ledger before compiler admission. Live edges retain their own factors and entropy, and goal_mode explicit exercises terminal equivalence. D05 keeps its held continuous input approximation. Categorical feedback, selector odds, signed Gaussian messages, parent posteriors and total FE match elimination. Learned sensor and preference cadence survived pending restore. Focused selections passed (74 learning and lifecycle, 105 execution and inference, 38 final interior and lowering). The full dashboard follows at stack head.
