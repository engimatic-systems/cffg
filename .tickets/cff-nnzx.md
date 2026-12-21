---
id: cff-nnzx
status: closed
deps: [cff-mlah, chgr-6xdy]
links: []
created: 2026-12-17T04:31:24Z
type: feature
priority: 2
assignee: coopwilliams
parent: chgr-tnds
tags: [hybrid, planning, dispatch, rolling]
---
# Add automatic hybrid-chain planning dispatch and unified Engine.plan facade

## Why / Capability

`Engine.run` and `Engine.plan_hybrid` expose separate APIs, result shapes, and
objective contracts, forcing one-shot callers to branch manually, while
`GaussianRollingAgent` (`planner=None`) triggers `plan_hybrid` whenever
`self._hybrid and not has_interval_sites`—failing on valid non-chain hybrid
windows (branching dual-sensor or nonlinear hybrids) that `Engine.run` solves
natively. A unified planning facade should trigger `plan_hybrid` automatically
only on eligible hybrid chains, route other valid graphs cleanly to
`Engine.run`, and carry explicit solver and `evidence_bound` provenance while
leaving `Engine.run` a pure message-passing VM.

## Acceptance Criteria

1. **Unified `Engine.plan(state, action_edges=..., ...)`:** Dispatches eligible
   switching-affine Gaussian chains to `plan_hybrid(mode="auto")` (`exact`
   $\le 64$ paths or switching $(A_s, Q_s) \le 4{,}096$; `paired` on longer
   shared-$(A, Q)$ chains) and routes non-chain graphs (pure Gaussian,
   discrete, interval EP, nonlinear, branching/dual-sensor hybrids) to
   `Engine.run`—never hijacking `Engine.run` itself.
2. **Provenance & Decision-3 post-learning guard:** Return `PlanResult` with
   named action marginals, objective value, `SolverDispatch`, and
   `evidence_bound` (`"exact"`, `"upper"`, or `None` via
   `ObjectiveLedger.contract`). Separate topology ineligibility (normal
   `Engine.run` routing) from post-learning budget loss (`H=13` diverged
   $(A_s, Q_s)$ exceeding `max_paths=4096`), failing closed by default and
   allowing fallback to `Engine.run` only via explicit opt-in that records
   `SolverDispatch` without dropping hard bounds or `DATA` masks.
3. **Align `GaussianRollingAgent` (`planner=None` / `"auto"`):** Share the
   topology classifier and provenance contract so branching/nonlinear hybrid
   windows route to `Engine.run` (`evidence_bound=None`), eligible chains route
   to `plan_hybrid` (`evidence_bound="exact"|"upper"`), and checkpoints preserve
   provenance with legacy v2–v4 compatibility.
4. **Hostile inputs & scale:** Cover exact-zero (`NEG`) action support, missing
   `DATA` goals, incompatible backward subspaces (`RunStatus.UNSUPPORTED` never
   bypassed), improper priors/noise, `float32`/`float64`, and a $10\times$
   shared-dynamics paired chain alongside a branching hybrid graph.
5. **Docs:** Update `README.md`, `docs/guides/03-continuous-and-hybrid.md`,
   `docs/architecture/runtime-and-agents.md`, and `docs/LIMITATIONS.md`.

## Design & Guardrails

- Change-path rows: `docs/architecture/README.md` **Runtime numerical or status
  invariant** (`engine.py`, `hybrid_goal_chain.py`, `solver_dispatch.py`,
  `runtime_types.py`) and **Learnable or checkpoint feature**
  (`gaussian_agent.py`, `_gaussian_agent_checkpoint.py`).
- Duplicated surfaces: verify `host/JIT` and `flooding/scheduled` on
  `Engine.run` and `current/legacy checkpoint` round-trips for
  `GaussianRollingAgent`; `single-instance/vmap` is `N/A` for host-dispatched
  `plan_hybrid` while `Engine.run` remains `Colony`-`vmap`-clean.
- North Star guardrail (`docs/NORTH_STAR.md`): never silently dispatch inside
  `Engine.run` or equate unbounded collapsed BFE with a `plan_hybrid` bound.



## Notes

**2026-12-20T04:37:01Z**

Only typed topology rejection routes auto mode to run. Live path overflow is explicit opt-in, and failed ordinary inference retains status. v7 pending decisions persist dispatch and old modes still load. Focused automatic planning, budget, learning, checkpoint and public API cases passed after using dtype tolerance for one-ulp normalization.

**2026-12-20T20:37:23Z**

Docs review #337 moved planning to the switching overview and hybrid architecture, documented v7 and older checkpoint restore beside rolling decisions, and condensed the rank remedy. Verified the 44 exports directly against cffg.__all__. Documentation, six hygiene and README tests, dependency and diff checks passed.
