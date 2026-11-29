---
id: cpgh-81gw
status: closed
deps: [cpgh-tday]
links: [cehg-juww]
created: 2026-11-28T05:19:01Z
type: feature
priority: 2
assignee: coopwilliams
parent: cff-xa6z
tags: [needs-cooper, partial-goals]
---
# Decide whether to implement a bounded partial-goal planning method after the retained-fixture comparison

Cooper authorized a comparison only. A new planning algorithm or factor binding changes the approximation, supported input geometry and interpretation of its energy. The retained comparison and proposed measure must be reviewed before implementation.

## Design

Read cpgh-tday, including the exact path reference, projected prediction and concrete failure cases. If Cooper chooses a candidate, specify its input and fallback semantics, messages and a consistently derived energy, source precision, schedules, statuses and serialized admission. Keep the current rule available. If no candidate is chosen, retain the documented scope and record that disposition.

## Acceptance Criteria

Record an explicit decision after comparison. Production work needs a sound joint ledger and exact-reference cases, including sparse control support, rank changes and genuine f32. A negative comparison or decision to retain existing behavior closes the proposal without a runtime change.


## Notes

**2026-11-28T05:20:06Z**

Dependency direction: cpgh-tday exact/approximate comparison --> cpgh-81gw separate review of any runtime proposal. Waiting for an explicit post-comparison choice from Cooper. The authorization for cpgh-tday is not authorization to ship even an opt-in runtime.

**2026-11-28T18:05:48Z**

Cooper approved the two-step correction and asked for broadly useful backward destination machinery. Use the same serialized CFFG, live point parameters and bound goal DATA through Engine.plan_hybrid. Keep the existing iterative assumed-density inference API available. For a short chain with independent controls and proper Gaussian noise, retain a separate backward likelihood for every supported action sequence, its normalizing constant and its flat directions. Sum the weighted likelihoods at the initial belief. Publish every action marginal and the exact goal evidence with its conditional energy and discrete entropy terms. The user can control the supported path budget. Exceeding it or encountering unsupported geometry must fail explicitly.

Acceptance includes both final destinations against all nine paths, normalized absolute scores, exact zero action support, a true float32 caller, rebinding and restored bundles, dimensions or goals that span some, all or none of state space, and a state-dependent comparison with no shared fixture naming assumptions. Host double accumulation acts on the represented inputs. The method is an explicit host calculation on a single compiled State. Flooding and scheduled Engine construction use the same readout. It requires no seeded approximate messages, JIT/vmap kernels, new stored State or schema. The nearest change paths are public inference/readout and runtime numerical or status invariant. The existing mixture BP ledger and its engine/BFE tests remain its owners. The oracle for the distinct exact path ledger is the full joint Gaussian observation density for each action sequence.

**2026-11-28T18:25:42Z**

Implemented at 0c4f627, based on the retained comparison in #218. Engine.plan_hybrid reads the current State and compiled switching affine Gaussian chain. It treats each future goal as a likelihood on the earlier state, retains every positive-prior action path within the caller's budget, and returns named action probabilities, log probabilities and absolute goal evidence. Exact conditional Gaussian free energies and the joint path entropy explain the reported score. The implementation carries the goal scale and its flat directions through rectangular and singular maps. Model constraints outside this joint law, unsupported factors, unresolved numerical inputs and excessive path counts fail explicitly. The README includes the public call. D3.4 derives the pullback and the energy.

Both destinations passed the independent nine-path calculation. With the first goal fixed at 0, the exact public first action goes from 0 (0.98874044) to 2 (0.97020396) as the final goal changes from 0 to 2. The corresponding log evidences are −241.829271398 and −422.724959632 nats. The same model can be saved/reloaded and rebound without rebuilding. The planner also passed a scoped 1→2→1 state chain with 2 and 3 actions, root and terminal goals, missing readings and both auto/flood Engine construction. Seventeen independent algebra cases covered absolute normalizers, partial rank, exact rotated nulls, source-ULP perturbations, 32 dimensions, highly translated precise observations and numerical refusals. Fourteen public API cases covered marginals, energy, structure, persistence and admission.

Sixteen cross-checks at horizons 1, 2, 3 and 5, two targets and both source precisions, compared the backward calculation with the existing forward path enumerator. Maximum first-action probability errors were 9.81e−9 (f32) and 5.53e−14 (f64). Absolute log evidence error stayed below 4.64e−6 and 4.55e−13 nats respectively. All energy decompositions agreed with minus log evidence within 1.14e−13 nat. Local receipt ~/agent-share/cffg-exact-hybrid-goals/retained.json SHA-256 835da92c96800192a3170409f640d8df65f5a1b4ad2bfe9fa642780fcc910307.

Final gate: uv run python tools/dashboard.py --run-suite, 2,869 passed, zero failures, four workers, 419.004 seconds, code 0c4f627. The diagnostic log is ~/agent-share/cffg-exact-hybrid-goals/gate-0c4f627.log. tk dep cycle and git diff --check passed. This completes the approved short-horizon milestone. Three live actions at fifteen steps require 14,348,907 paths, above the default 4,096 path budget. Scaling the exact answer to long horizons needs separate work. The retained aggregate control comparison in #262 predates this new method.
