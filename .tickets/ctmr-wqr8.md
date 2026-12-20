---
id: ctmr-wqr8
status: closed
deps: [ctmr-rrvx]
links: []
created: 2026-12-13T05:01:32Z
type: epic
priority: 1
assignee: coopwilliams
tags: [map, inference, reduce-limitations]
---
# Return and certify a joint MAP assignment on discrete factor trees

## Why / Capability

Audit 5.1. A planner needs one optimal joint decision on a discrete tree.
Two binary variables with equal priors prefer opposite labels. Both local
max-marginals tie, so choosing the first label twice combines incompatible
solutions. Today Engine can certify an inferior assignment or one with zero
probability. On a feasible all-different tree it can instead report divergence.

Restore the tree MAP/Viterbi promise in `cff-e8zk`. The modeler
should be able to run, check the result, decode once and trust the score.

## Acceptance Criteria

1. With uniform priors and a symmetric conditional with diagonal 0.1, return
   (0,1) or (1,0) at energy 1.491655. Reject (0,0) at 3.688879 as suboptimal.
   At diagonal zero, still return an optimum. Score (0,0) as impossible.
2. Return valid optima on uniform three-variable alldifferent and exactly_k
   trees. Pass the unique float32 near-tie in ctmr-yxun. A refusal, random
   tie break or a different model cannot satisfy any of these cases.
3. Compare joint scores with independent enumeration on small branching
   forests and Viterbi on long chains. Cover live observations, structural
   zeros, disconnected components and equivalent models after bundle reload.
4. Distinguish stationarity, feasibility and global optimality. Require one
   consistent assignment and score across the public result, decode and
   objective. Keep loopy heuristics explicit and sum-product BFE unchanged.
5. Document the proof, numerical limits and tests in `docs/derivations/` and
   public docstrings.

## Design & Guardrails

- ctmr-tlet and ctmr-yxun can start independently. ctmr-rrvx integrates them
  and checks the contingent policy consumer. No exponential joint expansion
  or repeated whole-model solve per decision.
- Follow `docs/architecture/README.md` **Runtime numerical or status invariant** and
  **New factor or rule family** for factor reductions. Compare host/JIT,
  scheduled/flooding, single/batched and restored execution in both dtypes.
  Derive traceback data from the current graph and inputs. No new model state.

## Notes

**2026-12-20T04:43:34Z**

Both children landed. Joint traceback and independent rescoring distinguish feasibility, optimality and message stationarity. Viterbi, ties, injected runner-up, impossible support, stale damping and contingent policy checks passed. Loops and DELTA remain uncertified.
