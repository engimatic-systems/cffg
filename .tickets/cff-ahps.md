---
id: cff-ahps
status: closed
deps: [cff-1o72, cff-3hgi, cff-44we, cff-5edo, cff-6s31, cff-9xmq, cff-bxk4, cff-d56d, cff-dfpi, cff-l6i5, cff-lquu, cff-o7hs, cff-ri8m, cff-wbhu, cff-izjd, cff-cfqg]
links: [cff-cz6v]
created: 2026-07-08T16:48:44Z
type: epic
priority: 1
assignee: coopwilliams
---
# Roadmap: universal factor library — continuous, hybrid, constraints, neural

## Background in Plain English — WHY

CFFG began with discrete Categorical and Dirichlet factors. Completed tickets have added Gaussian and hybrid models, conjugate exponential-family messages, hard constraints, executable factor registration, and discrete-regime epistemic scoring. The reviewed PR stack adds the bounded nonlinear and neural factor paths. The remaining prerequisites cover scalable plates, long-rollout stability, runtime throughput and continuous-domain diagrams. The result is one serialized modeling system whose compiler, inference runtime, objective ledger, and public tools agree about every factor family they expose.

On the PR #185 branch, cff-cfqg (extension architecture), cff-o7hs
(nonlinear Gaussian rules) and cff-1o72 (neural means) are closed.
Five direct prerequisites remain open: cff-wbhu, cff-5edo, cff-9xmq,
cff-6s31 and cff-bxk4. The two-pass reactor reference in cfp-rh8k uses
the existing nonlinear rule; cfp-okq2 owns its automatic schedule.

## Outcomes / Acceptance Criteria — WHAT

1. Every ticket listed in this epic's `deps` metadata is closed because its own acceptance criteria are satisfied, not because its remaining work was moved into this epic.
2. The supported public modeling workflow satisfies the documented combinations of discrete, Gaussian, hybrid, hard-constraint, and neural factors.
   2.1. The public API accepts a serialized template that combines those factor families.
   2.2. The compiler reconstructs the required arenas from that template and its referenced data.
   2.3. The runtime executes each combination permitted by the documented semiring and constraint rules.
3. The objective reported for each permitted execution has reviewable mathematical meaning.
   3.1. In sum-product mode, factors with analytic node-energy and entropy terms contribute the true Bethe or Generalised free-energy terms, including edge-entropy overcounting corrections and P-substitution where applicable. Automated checks compare analytic reference values within a stated tolerance justified by the reference calculation's conditioning and the active dtype.
   3.2. Every factor that uses an approximation names the mathematical method, the regime where it applies, the ledger quantity it reports, and the validation tolerance or diagnostic bound. `docs/LIMITATIONS.md` records the resulting capability boundary.
   3.3. In max-product mode, the runtime reports the decoded objective value and does not label that value as free energy.
4. Each message-rule family introduced by a prerequisite supplies automated evidence for the numerical robustness contract.
   4.1. Literal zero probability remains excluded from support. An empty feasible-support intersection returns an infeasible result instead of adding probability mass through a numeric floor.
   4.2. A vacuous incoming message follows the family's stated neutral-message rule. An improper belief either follows a proved family-specific rule or produces an explicit infeasible or diverged status and a non-finite ledger value; it never produces a finite converged result by accident.
   4.3. Float32 execution uses guards derived from the active dtype and meets a stated tolerance against an independent analytic or numerical reference.
   4.4. A case with a domain, plate, rollout, batch, or factor count 10–100 times the family's basic fixture completes within its documented resource envelope or returns a machine-readable non-converged status.
5. Integration evidence covers compiler dispatch, synchronous and scheduled inference, objective evaluation, public readouts, serialization, and resource estimation for every affected family. The evidence includes host/JIT and single-instance/`vmap` agreement wherever both execution paths apply.
6. `README.md`, `docs/ARCHITECTURE.md`, `docs/DERIVATIONS.md`, and `docs/LIMITATIONS.md` agree with the delivered public API, mathematical contracts, named approximations, and remaining limits.
7. No completed work remains described only in a ticket or a `docs/todo-notes/` file.

## Methodological Suggestions — HOW

These are suggested ways to reach the outcomes. An implementer may choose a different method if it satisfies the numbered outcomes and supplies equivalent artifact and test coverage.

- Use the **New factor or rule family** row in `docs/ARCHITECTURE.md` as the primary change path for nonlinear and neural factors. Walk the `FactorKernel`, `FactorType`, rule module, compiler grouping, slot addressing, parameter packing, arenas, learning membership, synchronous step, scheduled stages, objective ledger, schedule classification, readouts, serialization manifest, estimator, and public exports. Mark an item N/A only with a concrete reason.
- Also use the **Runtime numerical or status invariant** row for convergence, divergence, infeasibility, long rollouts, and throughput changes. Use the **New IR field** and **Learnable or checkpoint feature** rows when a prerequisite changes serialized structure or persistent neural parameters.
- Check the deliberate execution pairs: host/JIT, flooding/scheduled, single-instance/`vmap`, and latest-schema/legacy checkpoint decoding. Record which pairs each prerequisite changes and which are N/A.
- Keep messages in log space unless a family derivation requires another representation and documents that exception. Normalize messages aggressively, derive numeric guards from `jnp.finfo(dtype)`, and give stochastic rules explicit JAX PRNG keys.
- Put message and objective derivations in rule docstrings and `docs/DERIVATIONS.md`. Per Cooper's 2026-07-08 delegation decision, keep free-energy ledger semantics, constraint semantics, bead semantics, and the true-BFE invariant under top-level review. Well-specified arena plumbing, builders, focused test scaffolding, reference-number generation, and bounded literature questions may be delegated and then reviewed at top level.
- Run the contributing ticket's focused rule, compiler, schedule, ledger, serialization, hostile-input, and public-workflow tests during implementation. After the final code change, run the repository's dashboard-backed short suite once as required by `AGENTS.md`; run marked slow tests only when the changed behavior needs them.
- Recheck the roadmap with `tk dep tree --full cff-ahps`, `tk ready`, `tk blocked`, and `tk dep cycle`. The dependency records remain authoritative. The open paths on the PR #185 branch are:

  ```text
  Legend: prerequisite --> dependent
  cff-wbhu (ready) --> cff-5edo --> cff-ahps
                   +-> cff-9xmq --> cff-ahps
                   +--------------> cff-ahps
  cff-9bex (ready) --> cff-bxk4 --> cff-ahps
  cff-j7mm (ready) --> cff-6s31 --> cff-ahps
  ```

## Future work

- cff-wbhu owns the JIT-compiled sweep loop and its single-engine and batched-runtime throughput and status contracts.
- cff-5edo follows cff-wbhu and owns depth-aware long-rollout convergence and warm-started replanning without changing action choices.
- cff-9xmq follows cff-wbhu and owns balanced broadcast expansion, logarithmic message-passing diameter, and marginal agreement with chain expansion at `1e-10`.
- cff-6s31 follows cff-j7mm and owns plate index-table grounding, namespace separation and tied/per-copy blob resolution at nesting depth two or greater, arena and free-energy agreement with materialized expansion, and analytic resource estimates.
- cff-bxk4 follows cff-9bex and owns Gaussian-domain diagram rendering, golden SVG artifacts, and layout-stability tests.
- Arbitrary Gaussian-only or nonlinear GFE epistemics remain outside this epic. cff-dfpi and cff-izjd deliberately selected and delivered the bounded discrete-regime epistemic route. Expanding that scope requires a separate ticket and a new derivation.

## Notes

**2026-11-28T16:55:10Z**

AC1 remains unmet. Cooper chose “Record the limit and stop here” for the long-rollout prerequisite. [PR #249](https://github.com/engimatic-systems/cffg/pull/249) records the administrative closure of cff-5edo as stopped at a145771. One matched horizon-20 pair took 30.1191 seconds cold and 20.5272 seconds with a shifted start, a 1.467× speedup against the 3× target. The second cold solve reached the 115-second cap. The planned 100-pair H20/H25 behavior checks, 100-pair steady-state timing study and 10,000-decision continuation were unrun. The depth-aware budget and production shifted-cache lifecycle were undelivered. AC1 requires each prerequisite to have satisfied its own acceptance criteria, so cff-ahps stays open.

Three open reviews supply evidence for other parts of the epic:

- [PR #266](https://github.com/engimatic-systems/cffg/pull/266) documents and qualifies compact and nested plate compilation for cff-6s31. The checks cover compact-versus-expanded marginals and Bethe energy, nested parameter scoping, and storage accounting. The 64×64 grid build avoided copied source records and retained per-copy arena storage.
- [PR #260](https://github.com/engimatic-systems/cffg/pull/260) covers cff-bxk4’s Gaussian wire dimensions and DATA/OPEN terminal rings in native SVG and Studio. The categorical goldens match the immediate caption base (#243), which had already changed those captions from the routing-only base (#214).
- [PR #263](https://github.com/engimatic-systems/cffg/pull/263) supplies AC2’s connected five-family bundle example. Reload reconstructs the categorical, hard-table, Gaussian, hybrid and neural groups. Automatic and flooding sum-product inference agree with the scalar posterior and frozen Taylor objective for this fixture. Max-product rejects its Gaussian/hybrid groups.

**2026-12-12T04:25:39Z**

Closeout: all 16 factor-library deliverables (discrete, multi-parent discrete, Gaussian, multi-parent Gaussian, hybrid, scalar EF, hard constraints, nonlinear, neural, compact nested plates, continuous SVG rendering, and connected five-family bundles) are shipped on main, and the deferred Hallway warm-start gate (cmw2-jc7i) was retired as not-doing.
