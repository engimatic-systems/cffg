---
id: cehg-juww
status: closed
deps: [cpgh-tday]
links: [cpgh-81gw]
created: 2026-11-28T21:32:42Z
type: feature
priority: 1
assignee: coopwilliams
parent: cff-ahps
tags: [hybrid, planning, approximate-inference]
---
# Carry partial goals backward with a compact approximate message

## Background in Plain English

Cooper wants approximate inference to be the primary planning workflow. In the retained position-and-velocity example, the ordinary solver can lose the influence of a later position goal. The short-horizon exact planner in #272 tells us how much information that approximation lost. The next capability is to guide earlier actions with a message whose size stays bounded as the horizon grows.

## Outcomes / Acceptance Criteria

1. On the existing two-step fixture, changing only the final destination changes the preferred first action in the correct direction through an approximate planning workflow. Report the action probabilities and their discrepancies against the nine-path reference using accuracy criteria appropriate to the intended use.
2. Derive the message and its free-energy contribution for the declared approximation. Check the reported energy against that derivation and measure its gap from exact goal evidence separately.
3. For fixed state size and action count, bound message size independently of the horizon. Check linear work per sweep on a horizon series and report the actual iteration counts, time to convergence and failure statuses separately.
4. Establish the supported goal and transition geometries. Test missing goals, unconstrained directions, multiple informative directions, excluded actions and real float32/float64 inputs. Exercise the mechanism at a horizon beyond practical exact enumeration.

## Methodological Suggestions

Start from D3.3 and the comparison in #218. Its compact candidate recovered the two-step action switch and overstated the 15-step log evidence by 67.785 nats on one target. Use those as separate behavior and scoring checks. An exact planner is available as a small-case reference. Keep path enumeration out of the approximate execution path. Before adopting a rule, specify measurable action-quality and cost criteria for its intended use.

The relevant architecture change paths are factor semantics and runtime numerical or status invariants. Review the mixture updates, ledger and readouts together, including scheduled/flooding and single/batched execution, JIT and host validation, and admission for serialized models. Unsupported inputs need explicit behavior.

Arrows point from prerequisite to dependent. The exact planner is a linked reference.

```text
[done] cpgh-tday  Compare partial-goal methods
    +--> [ready] cehg-juww  Compact approximate planning

Parent roadmap: cff-ahps  Universal factor library
```

## Future work

The supported geometry and observed errors will determine which broader hybrid models can use the rule. The full-tilt work in cff-ulbz has its own prior disposition.

## Definitions

- A **partial goal** specifies some aspects of a future state, such as position with arrival velocity free.
- A **sweep** updates the messages across the planning horizon once.
- **Exact goal evidence** is the total probability density of the observed goals under the specified model.

## Notes

**2026-11-28T21:43:21Z**

First research check, before scoring. Use the retained model with shared dynamics matrices/noise across actions and different pushes. Keep the continuous conditional given actions and goals exact, approximate the action distribution by one categorical marginal per step, and compute the variational free energy for that distribution. Primary screen: both two-step destinations produce the correct first choice and maximum absolute first-action probability discrepancy under 0.05. This is an engineering screening choice. Independently check absolute free energy by summing over the nine paths, monotonic coordinate sweeps, exact zero support and singleton behavior. Compare the 15-step energy gap and action probabilities to the frozen reference and report convergence at 150 steps without enumerating paths. A passing screen qualifies a candidate for later integration. This phase only adds an isolated research calculation, with no engine, test selection or dependency changes.

**2026-11-28T21:46:27Z**

The first compact research candidate passed the two-step screen. It retains the exact continuous-state distribution conditional on each action sequence and the goals, and keeps one approximate categorical marginal per action time. The variational energy follows from the quadratic Gaussian innovation score. The backwards pass carries a fixed-size matrix and vector per slice. The forwards pass updates each action marginal. D3.5 records the derivation. This particular calculation requires action-independent A and Q and fixed observed Gaussian goals. It runs outside the public engine.

On horizon 2 both destinations chose the correct first action in three sweeps. The largest error in either first-action probability vector was 7.75e-7, below the prespecified 0.05 threshold. The free-energy gaps from the exact negative log evidence were 6.91e-7 and 8.23e-7 nats for final goals 0 and 2. At horizon 15 the gaps were 0.25283 and 0.02079 nats (14 and 8 sweeps); largest action probability error 1.91e-7. At horizon 150 the solver met its numerical stopping rule in 29 and 38 sweeps. The 150-step check has no exact behavioral or evidence reference. On this host, the median warm sweep including energy evaluation was 0.36 ms at 15 steps and 3.53–3.58 ms at 150 steps. Setup plus full solves took 0.11 and 0.14 s at 150 steps. Timings and curves: ~/agent-share/cffg-compact-goal-score/{timings.json,screen.json}. These are single-host research timings with warmed numerical libraries.

Bad news for coordinated action sequences: in the independent symmetric example, the two opposite-push paths jointly have exact probability 0.999999632. Starting from the prior the calculation reaches its stopping rule in one sweep with a 50/50 split on each push. Its independent marginals imply 0.5 probability for opposite pushes, and its energy gap is 6.71426 nats. A deterministic opposite-push distribution in the same variational family attains lower energy than this fixed point. Action marginals alone cannot expose this failure.

Validation: uv run python tools/compact_goal_score.py; uv run pytest -q tools/compact_goal_score_check.py (12 passed). A separate dense nine-path calculation checked the objective for arbitrary marginals, coordinate stationarity, both input precisions, absolute normalizers and cross-time observation covariance. Input type and path-support checks, a zero-sweep budget, git diff --check and tk dep cycle passed. This is isolated research tooling, with no changes to the inference package, test selection or dependency declarations. Next engineering step is a scoped approximate planning method with explicit model admission, correctly identified objective and stopping status, plus a paired-action diagnostic for the known coordination failure. cehg-juww remains in progress.

**2026-11-28T22:09:19Z**

The paired-action research child cpag-je1u passed both two-step checks on 7fd5dcb. Each sweep scales linearly with horizon at fixed dimensions and cost about twice the independent-action sweep. The 15-step energy improved for both goals, and a three-step endpoint example proves a limitation even at the best Markov solution. D3.6, the child ticket and its reproducible benchmark describe the boundary. Public integration remains open.

**2026-11-29T01:47:50Z**

Cooper approved promoting the first-order Markov action approximation to Engine.plan_hybrid and stopping further research. Implement paired mode for shared A and Q on the supported labels at each time. Use paired by default for eligible chains, retain exact mode and existing explicit path-budget calls. Return approximate free energy, adjacent pairs and convergence or budget status. Architecture paths: factor semantics and runtime numerical/status invariant. Host Engine is the entry point; declared source, live parameters, data masks, serialized reloads, sparse support, float32/64 and >4096 steps need coverage. Both schedules feed the same host planner. Colony, RollingAgent, JIT, training and Engine.run ledger are outside this API change. Qualify before closing.

**2026-11-29T01:50:48Z**

Cooper clarified the default. Count action steps: H > 15 selects paired, even for a single live path. Through H = 15, preserve bounded exact inference when the path count fits; otherwise use paired on eligible chains. A path budget by itself retains the previous explicit exact request, and a sweep budget requests paired. Refuse unsupported paired geometry without launching enumeration. Exercise H15/H16 as well as dense support on the short side.

**2026-11-29T02:06:11Z**

Completed the production promotion at 6327bd3. Engine.plan_hybrid(state) now chooses paired variational inference whenever the chain has more than 15 action steps. Up to 15 steps the default is exact if at most 4096 live paths fit, otherwise paired. Explicit mode="paired" uses the same implementation at any horizon. A supplied path budget requests exact enumeration. At a paired step the matrix and covariance must agree across live actions. They can vary by step along with state dimension, action cardinality and goal geometry. Unsupported paired geometry raises at admission. The research harness now delegates to src/cffg.

The public result exposes named marginals, all adjacent pairs, the absolute variational score, expected goal and action costs, joint path entropy and convergence or exhaustion. The score follows D3.6. The host implementation can refuse unresolved probabilities and Gaussian projections. Tests exercise translated observations, conflicting duplicate readings, rotated flat directions, real float32/64 source, scoped selectors, changing dimensions, DATA rebinding, multiple/root/missing goals, serialized reload and both Engine schedules. The destination switch at H2 and the separated endpoint limitation from the research ticket were reproduced through the public API.

H15 and H16 with precisely four supported paths choose exact and paired respectively. H13 with 8192 paths chooses paired. Long horizon with action-dependent A/Q refused in auto and returned the correct analytic marginals with explicit exact inference. The opt-in 4097-step binary chain returned all 4096 adjacent pairs and a terminal-goal-dependent first action in two sweeps, matching an analytic reference. This fixture qualifies propagation and scaling; the delayed dependence limitation remains. Independent validation of the opposing-row numerical case now rejects unresolved odds. Normal translated controls preserved both action probabilities and the objective components.

Validation at 6327bd3: canonical dashboard short suite 2888 passed, zero failures, four workers, 426.833 s. Separate opt-in H4097 passed. Focused API/legacy research checks passed. The checked-in runtime entry identifies the tested commit. No follow-on research requested.

**2026-11-29T02:10:04Z**

Cooper replaced the H=15 cutoff before merge. Use the proposed 64 supported paths as the automatic exact-first threshold. For larger models, shared live A and Q permit paired inference; switching A or Q require exact enumeration up to max_paths (default 4096), then explicit refusal. Explicit exact stays available with a suitable path budget. In auto a supplied path budget caps enumeration and a sweep budget limits the paired solver if selected. They can be supplied together. Validate the capability on the live model, sparse priors, long singleton slices, inclusive boundaries and both explicit modes. Same runtime/status and host planning change path as the original ticket. Both Engine schedules share this dispatcher; solver objectives, JIT, Colony and serialization require no changes.

**2026-11-29T02:22:44Z**

The revised dispatcher shipped on review head 473ab3e. With default budgets, a shared chain with 64 live paths uses exact and one with 65 uses paired. With three choices per step, 27 paths use exact and 81 use paired. A sparse sixteen-step chain with only four live paths now uses exact. Changing a selector's live prior through set_params activates an action-specific covariance and changes the route from paired (128 paths) to exact (192). Budget arguments in auto cap the selected method. Select mode="exact" to force the reference calculation and mode="paired" to request the variational result directly.

Both action-specific matrices and action-specific covariances selected exact on real 128-path problems. A separate real 4096-path switching-covariance run matched the analytic first-action marginal to 7.8e-16. Excess-budget switching models raise before Gaussian path enumeration; raising max_paths admits the larger switching model. Sixty-four is a dispatch choice, not a latency guarantee. The solver arithmetic and documented delayed-dependence limitation remain those of D3.6.

Final gate on 473ab3e passed all 2894 default tests with four workers in 411.318 seconds. Focused planning, likelihood, horizon and README selection: 61 passed; separate opt-in 4097-step analytic check passed. Ticket closed under the revised criteria.
