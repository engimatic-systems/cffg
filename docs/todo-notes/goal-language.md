# Goal language · proposed syntax

**Review ticket:** [cglr-jsl0](../../.tickets/cglr-jsl0.md). The proposed namespace below is `from cffg import goals as g`. These are design examples. The existing [categorical GoalSpec API](../../README.md#categorical-goals-in-nats) in PR #278 remains the way to build a fixed categorical prior.

```python
temp = g.obs("temperature")
comfort = g.prefer(g.between(temp, 18, 22), sd=2)
room_goal = g.each_step(comfort).over(g.episode())
```

Every temperature from 18 through 22 is equally good. A reading of 24 costs 0.5 nat relative to a reading inside the band. Each observation in this episode contributes once.

## Reading the notation

An **expression** reads a named observation or computes a value. A **region** tests membership. A **goal** assigns log weight to the result. A **window** identifies the observations that belong to one instance of a temporal goal. A **metric** measures progress within it. Methods build immutable declarations; factor graphs and rolling agents consume them.

Sample goals can target a single slice. A rolling declaration specifies a window **and** how to score it: `each_step`, `at_step`, or a goal on a trajectory summary. Tables below use independent examples. Common names are `x = g.obs("x")`, `band = g.between(x, 18, 22)`, and `dock = g.one_of(g.obs("docked"), [1])`. A **family** note identifies a dependence on the variable domain or factor algebra. The family table below gives the current implementation boundary.

### 1. Name values and regions

| Method or operator | Example | Meaning |
|---|---|---|
| `obs(name, *, labels=None)` | `mode = g.obs("mode", labels={"idle": 0, "docked": 1, "moving": 2})` | Bind the exact scoped variable name. An optional categorical label map covers the domain bijectively and preserves the stored indices. **Family: categorical labels only.** |
| Tuple, indexing, affine arithmetic | `g.near((g.obs("x"), g.obs("y")), (2, 5))` · `g.near(2 * g.obs("flow")[0] + g.obs("inlet") - g.obs("outlet"), 0)` | A vector assembled from scalar observations has the written coordinate order. Indexing, addition, subtraction and multiplication by a finite scalar can express an affine projection of numeric observations; its units must agree with the target. |
| `near(value, target)` | `g.prefer(g.near(x, 20), sd=2)` | The ideal set is the point 20; the wrapper supplies the falloff. **Family: a Gaussian point preference and an exact continuous equality use different factors.** |
| `between(value, lo, hi, *, closed="both")` | `g.allow(g.between(x, 18, 22))` | Both bounds are included here. Choose `"left"`, `"right"`, or `"neither"` for other endpoint conventions; ordered bounds may be infinite for a one-sided region. **Family: native interval cells are half-open.** |
| `at_least(value, bound)` | `g.prefer(g.at_least(g.obs("charge"), 30), loss="linear", nats_per_unit=0.1)` | A charge of 25 costs 0.5 nat; a charge of 35 costs zero. |
| `at_most(value, bound)` | `g.allow(g.at_most(g.obs("defect_count"), 2))` | Counts 0, 1 and 2 satisfy the ceiling. The bound applies to a declared count or a computed count, in its own units. |
| `one_of(value, members)` | `g.allow(g.one_of(mode, ["idle", "docked"]))` | All listed labels are admissible. **Family: finite discrete domain; membership uses exact label identity.** |
| `any_of(*regions)` | `g.allow(g.any_of(g.one_of(g.obs("a"), [1]), g.one_of(g.obs("b"), [1])))` | The joint condition holds when either Boolean is true. Its forecast needs their joint law; separate marginals generally do not determine it. |
| `all_of(*regions)` | `g.prefer(g.all_of(dock, g.at_least(g.obs("charge"), 80)), miss_cost=3)` | Docking and sufficient charge must coincide. Missing one or both conditions incurs the same three-nat penalty. |
| `delta(value)` | `g.allow(g.between(g.delta(x), -2, 2))` | Limit the change between consecutive samples. The first change needs an explicit previous observation or saved boundary; otherwise it is unknown. |

Empty regions, incompatible units, out-of-domain labels and conflicting bindings are authoring errors. A single-slice name resolves against the template. For a rolling window, the builder must map each logical observation name to the corresponding planning slices and executed feedback field. A measured feature already exposed by the model can be named directly. For a moving setpoint, use `g.near(x - g.obs("reference"), 0)` and bind the reference for each planned slice. A derived Boolean may compile into a joint factor or a reusable Boolean edge. Units and label order belong to the binding; matching cardinalities alone do not establish equivalence.

### 2. Specify support, preferences and penalties

All finite scores below are relative log weights in **nats**. Adding a penalty of two nats multiplies relative weight by `exp(-2)`. A finite utility of zero gives unit relative weight. A hard exclusion gives zero weight.

| Method | Example | Meaning |
|---|---|---|
| `allow(region)` | `g.allow(g.between(x, 5, 35))` | Log weight is zero inside and minus infinity outside. This constrains the modeled goal; a physical system can still produce an excluded observation. |
| `prefer(region, …)` | `g.prefer(g.between(x, 18, 22), sd=(1, 4))` | Every in-band value has zero penalty. Being 1 unit below or 4 above costs 0.5 nat; the two scales are ordered below, above. |
| `penalize(region, *, nats)` | `g.penalize(g.one_of(mode, ["idle"]), nats=2)` | Charge two nats when the condition is true. Use this for an undesirable event; `prefer(..., miss_cost=2)` charges when its condition is false. |
| `prefer_values(value, utilities, *, otherwise)` | `g.prefer_values(mode, {"docked": 2}, otherwise=0)` | Docking has `exp(2)` times the preference weight of idling. Set `otherwise=-math.inf` to exclude unlisted outcomes. **Family: categorical.** |
| `minimize(value, *, nats_per_unit)` | `g.minimize(g.obs("energy_used"), nats_per_unit=0.2)` | Using five additional units costs one nat everywhere on the domain. A signed quantity can keep improving past zero. |
| `maximize(value, *, nats_per_unit)` | `g.maximize(g.obs("yield"), nats_per_unit=0.5)` | Two additional units earn one nat of relative preference. **Family: an unbounded linear tilt needs a compatible model and finite integral.** |

**Choose one penalty form for `prefer`.** Here `d` is distance outside the ideal region; inside, `d = 0`.

| Form | Example | Penalty |
|---|---|---|
| Symmetric quadratic | `g.prefer(g.near(x, 20), sd=2)` | The penalty is `0.5 * (d/2)**2`. The falloff scale is in observation units; it equals the distribution’s standard deviation for an untruncated symmetric Gaussian point target. |
| Asymmetric quadratic | `g.prefer(g.near(x, 20), sd=(1, 4))` | Below the target use 1; above it use 4. This shape is generally non-Gaussian. |
| Vector quadratic | `g.prefer(g.near(g.obs("position"), [2, 5]), cov=[[4, 1], [1, 2]])` | Use half the squared Mahalanobis distance with this symmetric positive-definite covariance. **Family: Gaussian for an affine value and point target.** |
| Linear distance | `g.prefer(g.at_most(x, 22), loss="linear", nats_per_unit=2)` | The penalty is `2*d`; at 25 it is six nats. |
| Fixed miss | `g.prefer(dock, miss_cost=3)` | Missing costs three nats regardless of distance. This form also works on Boolean trajectory predicates. |

In `prefer`, exactly one of `sd`, `cov`, `miss_cost`, or the pair `loss="linear", nats_per_unit=…` is required. Scales must be finite and positive; fixed costs must be finite and nonnegative. The first release vocabulary defines distance for a numeric point, a scalar band or bound, and a union of these regions on the same scalar in the same units (minimum distance). At an excluded open endpoint, membership is false and distance to the region is zero. A hard or fixed-miss goal sees the exclusion; a continuous distance penalty is zero there. Other Boolean combinations accept a fixed miss cost. Covariance applies to vector point targets. A numeric trajectory summary can itself be placed in a scalar band or compared with a bound.

**Composition and free energy.** Named goals on the same scope add their log weights, so hard supports intersect. Two named penalties charge twice when both fire. An empty intersection is infeasible. A normalized prior requires a finite, strictly positive integral against its declared base measure. Two closed real bands sharing just one endpoint have zero Lebesgue mass even though they intersect. An affine Gaussian observation likelihood normalizes in observation space and may be flat along some state directions. An implementation must retain the normalizers required by the chosen graph objective and state which terms enter its free-energy ledger. A flat half-line or a linear tilt on the whole real line cannot by itself be a normalized continuous prior. Admit it only with a valid factorization and integrability contract. A monitoring cost can still be evaluated on a measured value.

A realized penalty is a property of an outcome. To use it in planning, identify the owning factor and objective: the expected penalty for a 50% chance of a three-nat miss is 1.5 nats; the negative log of the mean weight is about 0.645 nats. These quantities can rank actions differently. Preserve the model’s declared inference semantics (e.g. the expected log preference term of discrete GFE). A binding without a qualified lowering for that objective must report the missing capability.

### 3. Say when a goal applies

A step is one committed successor tick, including a tick explicitly carrying missing or partial DATA. Step 1 is the first such tick after activation. Silence between host events adds no ticks. A boundary reading at activation may seed a previous predicate; it adds zero steps. A planning sweep, a retry of the same event, and a simulated future tick each contribute zero committed events. These examples give a **temporal expression**; use `.over(window)` on the resulting goal.

| Method | Example | Meaning |
|---|---|---|
| `at_step(k, goal)` | `g.at_step(3, g.prefer(dock, miss_cost=2))` | Score the third committed tick after activation. A missing value on that tick leaves the score unknown. |
| `each_step(goal)` | `g.each_step(g.penalize(dock, nats=1))` | Charge one nat per docked sample, including consecutive samples. A terminal-only score incurs its penalty once. |
| `eventually(region)` | `g.allow(g.eventually(dock))` | One confirmed docking observation fulfills the goal. Leaving the dock later preserves fulfillment. |
| `always(region)` | `g.allow(g.always(band))` | Every sample must be in band; one observed excursion violates the goal. Continuous coverage between samples requires a declared time-coverage model. |
| `enter_and_hold(region, *, by_step)` | `g.allow(g.enter_and_hold(dock, by_step=5))` | Require a first in-region sample by step five and continued membership from that sample through window close. Step five is inclusive. An in-band first sample qualifies; leaving and returning violates this version. |
| `count(region, *, by="sample")` | `g.allow(g.at_least(g.count(dock, by="entry"), 2))` | Count false-to-true transitions on the sampled path and require two. With `by="sample"`, three consecutive true readings count three times; starting inside without a known preceding false gives no confirmed entry. |
| `duration(region)` | `g.prefer(g.at_least(g.duration(band), 600), miss_cost=2)` | Charge two nats at close if covered in-band time falls short of 600 seconds. |
| `fraction(region, *, metric)` | `g.allow(g.at_least(g.fraction(band, metric="elapsed"), 0.90))` | Require 90% of the window's elapsed time in band. With `metric="steps"` the denominator is the number of sample opportunities. |

For a numeric metric such as distance traveled, `g.fraction(band, metric=g.obs("odometer"))` weights intervals by nonnegative increments of that cumulative reading. Elapsed time and odometer distance require declared interval coverage (e.g. a piecewise-constant signal held until its next change). A bare point reading supplies no evidence about an unsampled interval. Denominators include unknown portions; a zero denominator is unknown. Do not silently drop gaps or treat unknowns as failures.

### 4. Choose a window and its identity

| Method | Example | Meaning |
|---|---|---|
| `.over(window)` | `g.allow(g.eventually(dock)).over(g.session())` | Scope the whole temporal goal to one instance of the selected window. Replanning preserves its original anchor. |
| `episode()` | `g.at_step(1, g.allow(band)).over(g.episode())` | Check the first successor in each episode. An explicit episode reset closes this instance and opens the next one. |
| `session()` | `g.allow(g.eventually(dock)).over(g.session())` | The application supplies the session ID and its open/close events. Restoring a session resumes its progress. |
| `lifetime()` | `g.allow(g.at_most(g.count(dock), 10)).over(g.lifetime())` | Count across episodes in one agent lineage. A fresh instance starts at zero; a restored lineage retains its count. |
| `next_steps(n)` | `g.allow(g.eventually(dock)).over(g.next_steps(8))` | This one-shot window closes after eight steps from activation. Replanning at step seven leaves one step. |
| `trailing_steps(n)` | `g.allow(g.at_most(g.count(dock), 2)).over(g.trailing_steps(8))` | Evaluate a distinct window ending at each committed step after eight committed ticks. Expired samples leave the count; a prior window's verdict stays attributed to that window. |
| `calendar(start, end)` | `g.allow(g.eventually(dock)).over(g.calendar("2026-12-01T08:00:00Z", "2026-12-01T17:00:00Z"))` | The absolute window includes its start and excludes its end. Restarting at noon preserves the 17:00 deadline. |
| `calendar_day(zone)` | `g.allow(g.eventually(dock)).over(g.calendar_day("America/Los_Angeles"))` | Open one instance per local civil day. Duration uses actual elapsed seconds between local midnights, including daylight-saving transitions. |

Step indices and lengths are positive integers. Reject a statically impossible offset such as step nine in a fixed eight-step window. The host declares activation and close for each instance. A goal at step eight in an episode that ends at step five closes unknown because its sample never existed. An episode reset leaves calendar windows active. Across an environment reset, preserve their totals but break physical adjacency for entries and deltas; a supplied reset reading can seed the new baseline. Checkpoint restore preserves adjacency. Absolute timestamps require offsets and ordered endpoints. On-time evidence comes from the host's event-time stream, including explicit close/coverage signals when no readings arrive. A metric measures the window; it does not define the identity of the session or shipment being monitored.

Trailing windows are named by their closing tick. Step 1 of a full trailing window is its oldest sample. A planned trailing goal charges each completed window once, so overlapping windows can count a shared sample more than once. For example, three-step window totals of 3 and 3 over four unit penalties contribute 6. Use a single `each_step` episode goal to charge only 4. Checkpoint enough history to expire the correct sample.

## Composed examples

### A hard envelope, a comfort band and an energy penalty

```python
trip = g.session()
temp = g.obs("temperature")
goals = {
    "operating_range": g.each_step(g.allow(g.between(temp, 5, 35))).over(trip),
    "comfort": g.each_step(g.prefer(g.between(temp, 18, 22), sd=2)).over(trip),
    "energy": g.each_step(g.minimize(g.obs("energy_this_step"), nats_per_unit=0.2)).over(trip),
}
```

At 24 degrees and five units of energy, the step is admissible and incurs 1.5 nats of relative penalty. At 36 degrees its goal weight is zero regardless of energy use. **Family:** a continuous hard band and quadratic shoulders together are non-Gaussian; using a single Gaussian centered at 20 changes the goal.

### Two acceptable targets and a penalty for a simultaneous event

```python
stop = g.obs("position")
targets = g.any_of(g.near(stop, 0), g.near(stop, 20))
alarm = g.one_of(g.obs("alarm"), [1])
goals = {
    "destination": g.at_step(8, g.prefer(targets, sd=2)).over(g.next_steps(8)),
    "docked_during_alarm": g.penalize(g.eventually(g.all_of(dock, alarm)), nats=3).over(g.episode()),
}
```

Either destination is ideal; the terminal position 10 has a 12.5-nat penalty. An episode containing one or more simultaneous dock-and-alarm events incurs exactly three additional nats. **Family:** minimum distance to two targets is a multimodal potential; replacing it with a Gaussian at their average or a normalized Gaussian mixture changes the scores.

### Dock twice by Friday and preserve fulfillment after restart

```python
week = g.calendar("2026-11-30T00:00:00-08:00", "2026-12-04T17:00:00-08:00")
arrivals = g.count(dock, by="entry")
delivery = g.allow(g.at_least(arrivals, 2)).over(week)
```

Given a preceding undocked reading, the sequence `docked, docked, undocked, docked` fulfills the promise on the fourth reading. A plan that forecasts this sequence can guide action; only committed readings can fulfill the recorded promise. **Family:** a bounded discrete graph can carry a previous-docked bit and a count saturated at two; the rolling-agent adapter would checkpoint their observed counterparts.

### A threshold on exposure versus a penalty on each excursion

```python
daily = g.calendar_day("America/Los_Angeles")
coverage = g.fraction(band, metric="elapsed")
time_in_band = g.prefer(g.at_least(coverage, 0.9), miss_cost=3).over(daily)
goals = {
    "time_in_band": time_in_band,
    "overshoot": g.each_step(g.prefer(g.at_most(x, 22), loss="linear", nats_per_unit=0.1)).over(daily),
}
```

An 89% day and a 50% day each incur the same three-nat daily miss. Overshoot magnitude and sample frequency affect the separate per-step cost. Mark `time_in_band` as monitor-only if the planner cannot represent the joint duration law.

## Binding, persistence and review boundary

The proposed rolling boundary has two named maps. The goal ID is stable across restarts. This is the intended use of existing agent operations with proposed binding arguments:

```python
agent = RollingAgent(builder, horizon=8, goals={"delivery": delivery},
                     monitors={"daily_coverage": time_in_band})
```

Here `builder` supplies compatible planning and filtering observations for the delivery goal and the executed readings for the daily coverage monitor. A binding in the constructor's `goals` map must contribute to planning and track real evidence. A binding in `monitors` checks real evidence only. Duplicate IDs across maps are invalid. Admission names the goal, family and missing capability when it cannot honor the requested role.

The host supplies an ordered stream of committed observations, event identities, window boundaries and coverage metadata. The template defines variable identities and domain signatures. The adapter owns one progress record per (goal ID, subject/session/episode as applicable, window instance). A plan starts from committed progress and propagates hypothetical progress using the same transition semantics. With uncertain observations, planning needs the joint law of the progress state and the relevant model state. Replanning, reading a status and running an extra inference sweep contribute zero observed ticks.

Checkpoint progress, binding identity, prior predicate where needed, terminal status, committed score and the last event ID and payload digest atomically with agent feedback. Window open/close signals also have IDs so a retried close cannot charge a second terminal penalty. A replay of the last identical event has no effect; conflicting replays or out-of-order events are rejected by this initial contract. Categorical feedback currently advances on every successful call, so implementing a durable adapter requires an explicit commit identity. [Discrete feedback](../../src/cffg/agent.py) · [Gaussian/hybrid pending decisions](../../src/cffg/gaussian_agent.py) · [Episode-scale goal staging](../../src/cffg/hierarchy.py)

A Boolean monitor is **pending**, **fulfilled**, **violated**, or **unknown at close**. A confirmed witness can settle an eventual goal early; complete window coverage can settle its absence. Missing data leaves all outcomes consistent with that gap possible. A verdict is decisive only if all such completions agree. Graded goals report an accrued penalty and a final score when identifiable. A forecast ending before a deadline cannot close an undecided obligation. A confirmed real witness can settle it early. The adapter must disclose any terminal-value approximation used to guide a short plan. A fulfillment record identifies the decisive evidence and its window. For example, false, missing, true proves one sampled entry somewhere in that span under either value of the missing bit; its precise tick remains unknown.

## Which factor families matter?

This table describes ingredients on the PR base. The proposed temporal language and agent adapter still require implementation.

| Observation / goal | Available building blocks | Planning boundary for this proposal |
|---|---|---|
| Finite categorical utilities and masks | [GoalSpec](../../src/cffg/core/goals.py) emits normalized categorical `c`; a fixed discrete P-substitution uses a `matrix_cat` observation facing a categorical goal. | Compile utility weights on the finite domain, preserve literal zero support, and report unrepresentable finite probabilities. A learned goal uses positive Dirichlet counts and expected log preferences; a fixed mask cannot be installed as zero counts. [Composite admission](../../src/cffg/specialized/discovery.py) |
| Joint Boolean conditions and counts | Discrete `table` relates named variables, and `exactly_k` / `at_most_k` constrain a fixed set of binary edges. [Constraint families](../../src/cffg/csp.py) | A count readout needs a count variable. A temporal forecast needs the joint path law or a progress-state construction preserving the requested inference semantics. Support for hard constraints alone does not qualify every composite for planning. |
| Gaussian affine values and targets | Proper Gaussian/affine goals accept positive-definite observation covariance; an affine projection can be rectangular and leave coordinates unconstrained. [Continuous control](../../examples/continuous_control.py) | A vector quadratic point preference has a normalized Gaussian realization with its normalizer retained. A hard real point requires supported exact conditioning or a deterministic relation. A zero covariance is invalid. |
| Switching affine / hybrid | [Hybrid goal planning](../../src/cffg/hybrid_goal_planning.py) uses affine Gaussian goal emissions. Paired VI requires shared transition matrices and noise across live actions at each step. Exact enumeration has a path budget. | Declare the compatible solver and approximation. Bounds, multimodal targets, temporal summaries and arbitrary mixed discrete/continuous predicates require their own supported lowering. Hybrid P-substitution separately admits a supported mixture prior or mixture-linear output facing a fixed Gaussian goal; plain Gaussian factors have no general P-substitution rule. |
| Nonlinear or neural Gaussian observations | A registered [nonlinear mean](../../src/cffg/nonlinear.py) can expose a named Gaussian output for an existing model. | Scoring the modeled output inherits the registered approximation. Naming a feature or composing a scalar distance does not register a new backward message rule. |
| Interval-valued variables | The [interval forest](../../src/cffg/interval_plan.py) represents separable piecewise-constant potentials on positive-width half-open cells. | Hard bands and constant-height bands can fit this family with matching endpoints and capacity. Positive mass at an endpoint makes a closed/half-open mismatch significant. An interval likelihood does not automatically attach to a Gaussian graph. |
| Probabilities, rates and counts in scalar exponential families | [Beta–Bernoulli](../../tests/test_ef_engine.py) and [Gamma–Poisson](../../examples/exponential_family.py) support conditioned discrete observation leaves. | Distinguish a realized count from its latent rate and a Boolean outcome from its probability. An unobserved predictive count/Boolean goal cannot assume a conjugate observation leaf accepts it. |

## Deferred requests: one classification per request

Split a compound request into independently useful behaviors. For each behavior outside the reference above, use the **first matching row**. This gives a mutually exclusive classification even when a feature would eventually need changes in several layers. The final row covers requests outside goal authoring and inference.

| First missing capability | Deferred use cases |
|---|---|
| 1. Subject or information source | Goals on entropy, beliefs, model structure, learned reward functions, or semantic features without a declared observation. A chance constraint such as “probability of overheating below 1%” belongs here because it targets a forecast distribution. |
| 2. Predicate, score or composition on known inputs | Arbitrary callbacks, nonlinear feature algebra, general mixtures, lexicographic priorities, adaptive weights and objectives coupling distinct agents. |
| 3. Temporal or evidence semantics | Nested/overlapping event-triggered obligations, complex event order, retroactive corrections, uncertain event timestamps, interpolation of undocumented gaps and user-defined reset policies. |
| 4. Inference realization for a fully expressible goal | Gaussian/interval bridges, predictive count factors, integrable linear tilts awaiting an appropriate backend, hybrid temporal-state solvers, and certificates for long-range continuous or joint constraints. |
| 5. Host delivery or tooling for an otherwise defined goal | Cross-process scheduling, changing calendars, external attestations, distributed persistence, interactive authoring and historical migration. The spec defines record meaning; service guarantees and storage formats are open. |
| 6. Outside the feature | Physical enforcement, executing actuators, certifying safety of a real system, and other requests that neither declare, evaluate, plan toward nor record a goal. |
