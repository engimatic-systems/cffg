---
id: cff-cynx
status: closed
deps: [cff-izjd, cff-du6m, cssr-bdzr]
links: [cff-xa6z, car-zieb]
created: 2026-07-13T03:51:42Z
type: epic
priority: 2
assignee: coopwilliams
---
# Epic: structure learning module (the outer loop)

## Background in Plain English

The engine can infer hidden variables and update supported parameters, but it does not change a model's graph, state count, or factorization. `docs/LIMITATIONS.md` H3 and S6 place that responsibility in an outer model-comparison loop. This epic owns that outer loop: it proposes candidate structures, fits them on one data partition, compares them on a separate partition, and records accepted fragments for later proposals.

The engine continues to own inference, free-energy accounting, and run status. The outer loop must not add a structure-changing gradient or alter an engine ledger value. A repeated poor evaluation score is a configurable reason to request proposals, not a proof that the current model class is wrong; this distinction preserves the warning in `docs/LIMITATIONS.md` H7.

The repository already supplies the graph-building and execution foundations: `Template`, serialized edit actions, typed-port composition, structural hashes, conjugate parameter updates, and `Colony` groups. Closed ticket cff-izjd also supplies the D5 hybrid regime-epistemics composite. That composite may choose data-gathering actions, while this epic's outer loop compares structures using held-out model evidence.

Latent labels can be permuted without changing a model, as `docs/LIMITATIONS.md` H9 explains. Candidate comparison must therefore align labels or use quantities that do not depend on label names. `docs/READING.md` sections 2 and 3 provide the curated rationale for add, split, prune, merge, typed fragments, and later proposal sources.

## Outcomes / Acceptance Criteria

1. The documented structure-search module runs outside the engine objective.
2. A structure-search run leaves each engine-produced free-energy ledger value unchanged.
3. A candidate hypothesis consists of a source `Template` plus serialized edit actions and typed-port composition operations that produce its candidate `Template`.
4. Each candidate record identifies its source template hash, edit payload, resulting template hash, proposal source, and parent candidate.
5. The module fits candidate parameters without accessing observations assigned to the evaluation partition.
6. The module evaluates each candidate on one identical set of held-out rollout artifacts for a comparison round.
7. Structure ranking uses Bethe free energy from an engine evaluation without P-substitution.
8. Generalized free energy is excluded from the model-evidence score.
9. A comparison round ranks a lower finite held-out Bethe free energy ahead of a higher one.
10. A candidate whose engine run reports budget exhaustion receives no finite rank.
11. A candidate whose engine run reports divergence receives no finite rank.
12. A candidate whose engine run reports infeasibility receives no finite rank.
13. A comparison result records each candidate's score, engine run status, fit-partition identifier, evaluation-partition identifier, and evaluation-template hash.
14. The result warns that Bethe free energy uses the named Bethe approximation when an evaluated candidate contains loops, as required by `docs/LIMITATIONS.md` H1.
15. A caller can configure a positive held-out Bethe-free-energy threshold and a consecutive-evaluation count for the proposal tripwire.
16. The tripwire requests proposals when the active candidate's held-out Bethe free energy exceeds the configured threshold for the configured number of consecutive evaluations.
17. The built-in structural operators succeed on permitted inputs and reject invalid inputs:
17.1. The add-regime operator produces a valid candidate with one additional mixture regime for a fixture permitted by the accepted cff-du6m equation.
17.2. The add-regime operator uses the parameter convention accepted by cff-du6m.
17.3. The add-regime operator returns a machine-readable rejection for an invalid input.
17.4. The split-state operator produces a valid candidate that replaces one discrete latent state with two states.
17.5. The split-state operator returns a machine-readable rejection for an invalid input.
17.6. The prune operator removes one Dirichlet state for a fixture permitted by the accepted cff-du6m equation.
17.7. The prune operator removes one Gaussian edge for a fixture permitted by the accepted cff-du6m equation.
17.8. The prune operator removes one Gaussian regime for a fixture permitted by the accepted cff-du6m equation.
17.9. Each prune operation uses the parameter convention accepted by cff-du6m.
17.10. The prune operator returns a machine-readable rejection for an invalid input.
17.11. The merge operator combines two Dirichlet states for a fixture permitted by the accepted cff-du6m equation.
17.12. The merge operator uses the parameter convention accepted by cff-du6m.
17.13. The merge operator returns a machine-readable rejection for an invalid input.
18. Permuting latent-state labels without changing a candidate's probability model does not change its rank.
19. The module races candidates through `Colony` groups while retaining a separate engine run status for each candidate.
20. The module retains a separate score for each candidate raced through `Colony` groups.
21. A serialized fragment-library entry contains a `Template` fragment, its typed ports, provenance, and an identifier that is unchanged by a serialize-deserialize round trip.
22. The shipped library contains one validated object-persistence fragment.
23. The shipped library contains one validated contact-causality fragment.
24. The shipped library contains one validated agency fragment.
25. The proposal interface accepts built-in operators and caller-provided proposal sources through one candidate-record contract.
26. The shipped built-in operators complete a proposal-and-score round without an external proposal source.
27. An integration fixture lets the cff-izjd D5 regime-epistemics composite choose observations for candidate switching models and then gives those observations to the outer evaluator.
28. An impossible observed event retains the engine's infeasible status in the comparison result.
29. A candidate with an impossible observed event receives no finite rank.
30. Vacuous observations retain the engine's reported status in the comparison result.
31. The outer loop does not add an evidence term for vacuous observations.
32. Improper incoming messages retain the engine's divergent or infeasible status in the comparison result.
33. A candidate with improper incoming messages receives no finite rank.
34. A float32 comparison fixture produces finite scores for valid candidates.
35. A float32 comparison fixture selects the unique winner selected by its float64 reference.
36. A scale fixture evaluates at least ten times as many candidates as the smallest proposal-and-score fixture at the proposed epic implementation commit without retaining pairwise candidate state.
37. A scale fixture evaluates a discrete cardinality at least ten times the smallest operator fixture's cardinality at the proposed epic implementation commit.
38. The cardinality scale fixture retains the engine's run status for each candidate.
39. `README.md` documents the module's construction and use.
40. `docs/ARCHITECTURE.md` documents the module's component boundary.
41. `docs/LIMITATIONS.md` documents the module's accepted approximations.

## Methodological Suggestions

The implementer may choose another sound method if it satisfies the outcomes. Prefer the contracts in `cffg.core.edits`, `cffg.core.compose`, and `cffg.core.serialize` for hypothesis construction and provenance. Prefer `Learnables` in `src/cffg/learn.py` for candidate fitting and `Colony` for grouping identical structures.

Use a non-P-substituted evaluation copy when an acting model contains a D5 generalized-free-energy composite. Keep fit and evaluation partition identifiers in the comparison artifact. Use label alignment only when a downstream report needs aligned semantics; otherwise prefer a label-invariant score.

Before implementation, split this epic into review-sized tickets after cff-du6m reports its formulas. Each implementation handoff names the applicable `docs/ARCHITECTURE.md` change-path row. The likely rows are **New IR field** for a fragment or proposal schema added to `Template`, **Learnable or checkpoint feature** for candidate fitting or stored parameters, and **Runtime numerical or status invariant** if orchestration changes how engine statuses are transported. For each row, inspect host/JIT, flooding/scheduled, single-instance/`vmap`, and current/legacy checkpoint pairs; mark a pair N/A when that pair is structurally irrelevant to the planned change.

Use operator-specific tests for edit validity and hand-checkable score oracles. Also test the numerical-robustness cases in criteria 28-38. Derive any numerical guard from the active dtype and state the invariant it protects.

## Future work

Ticket cff-du6m owns the literature pass that extracts the AXIOM growth and merge criteria, the supervised-structure-selection prior, and Bayesian model reduction formulas for the repository's Dirichlet, normal-inverse-Wishart, and matrix-normal-inverse-Wishart parameterizations. Its accepted equations unblock criteria 17.1-17.2, 17.6-17.9, and 17.11-17.12 of this epic.

As of 2026-08-07, no ticket owns a large-language-model proposer, library compression in the style of DreamCoder, or a broader grammar of structural forms. Those proposal sources remain outside this epic's acceptance criteria; criterion 25 keeps the interface open to a future ticket.

This epic does not block another open roadmap item. Closed ticket cff-izjd is a prerequisite because it owns the D5 experiment-selection capability used by criterion 27.

## Notes

**2026-08-07 — downstream-first intelligibility review**

Source review: the historical ambiguity slice for cff-cynx; direct prerequisites cff-du6m and closed cff-izjd; `docs/LIMITATIONS.md` H1, H3, H7, H9, and S6; `docs/READING.md` sections 2 and 3; the change-path index and Colony boundary in `docs/ARCHITECTURE.md`; and the graph-edit, composition, serialization, Colony, and engine-ledger source paths cited above. No conclusion from the unfinished cff-du6m research was treated as settled.

Legend: prerequisite --> dependent

```text
[x] cff-izjd (D5 capability delivered) --------+
                                                  +--> [ ] cff-cynx
[ ] cff-du6m (ready; immediate blocker) --------+

cff-cynx is blocked and has no downstream roadmap dependent.
```

**2026-11-28T05:28:14Z**

Review plan after publication of the evidence review and navigation pilot. Arrow direction is prerequisite --> dependent.

[closed] cff-du6m --> cssr-h31p (replayable graph proposals)
                          +--> cssr-igfp (actual graph edits) --+
                          +--> cssr-5izj (typed fragments) --------+--> cssr-bdzr --> cff-cynx
[ready] cssr-aw99 (held-out ordinary Bethe scores) -----------------+
[closed] cff-izjd (D5 experiment selection) ----------------------+

The replay record and scoring fixtures can proceed in parallel. Joining proposals to fitted scores waits for the three contracts. The separate navigation follow-up ccrp-x8yx can use the existing fixture independently. Study scores on the hand-built loops establish neither general structure recovery nor a need to infer position when displacement is exact. Existing AXIOM growth and reduction are implementation inputs to the operator ticket; the generic operator still has to produce a replayable graph with the original observable vocabulary.

**2026-11-28T07:35:29Z**

Acceptance audit on the integrated source 0e0ec3d. Criteria 1–16 and 18–20: structure_proposals identifies each input and result; structure_scoring fits on the training partition, runs ordinary engine scores on the shared held-out events and ranks completed candidates. test_structure_scoring.py independently checks the tree likelihood, latent relabeling, grouped versus individual loopy runs and the handling of divergent, exhausted, infeasible and missing evidence. test_structure_search.py checks the threshold, consecutive evaluations and change of incumbent. Criteria 17.1–17.13: test_structure_operators.py checks valid and invalid growth, split, prune, merge, and affine-input deletion against the concentration convention and independent observation laws. Criteria 21–27: test_structure_fragments.py loads the three typed fragment archives in a fresh interpreter. test_structure_search.py compares built-in and caller-supplied proposals using the same lineage and replays the D5-selected measurement in two ordinary candidate models. Criteria 28–38: the scorer cases cover native failures, vacuity, real f32/f64, 40 candidates and 20 labels; the end-to-end test replays 20 distinct prunes on 20 labels and preserves each native status. Criteria 39–41: README shows how to run the comparison, ARCHITECTURE identifies the outer-loop boundary, and LIMITATIONS records dependence on the candidate family, fixed data partition and Bethe approximation. Publication awaits the prerequisite receipts and the final integrated short suite.

**2026-11-28T15:50:42Z**

Closeout: all eight child tickets are closed. The criterion-to-source map in 889de7c covers AC1–41, including all thirteen operator subcriteria. Integrated runtime 010a03b passed 37 focused tests and 2,822 short tests on PR #257. On four synthetic sensor readings, adding a third regime lowered held-out Bethe free energy from 22.08 to 4.43 nats. The separate movement-history study on PR #259 (6b504a1) found slightly worse predictions on the two unseen layouts: 1.85744 nats per three-command endpoint with history and 1.84176 with appearance (difference +0.01568, 764 windows). Each learned planner reached 2 of 12 goals; the observed-map planner reached 8. The independent navigation audit replayed 7,020 arm scores and 54 actual routes. The exact closed navigation ticket is synchronized here; its implementation and evidence remain on #259. This closure changes only the two tickets and reuses both qualified runs.
