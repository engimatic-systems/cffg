# Goal language · proposed syntax

**Review ticket:** [cglr-jsl0](../../.tickets/cglr-jsl0.md). Examples use the proposed namespace `from cffg import goals as g`. The existing [categorical GoalSpec API](../../README.md#categorical-goals-in-nats) in PR #278 builds a fixed categorical prior.

```python
comfort = g.var("temperature").between(18, 22).prefer(sd=2).each_step(over=g.episode())
```

Read left to right: select temperature, mark the comfort band, choose the cost of leaving it, then apply that cost at each step of the episode. A reading of 24 costs 0.5 nat. Readings of 18 and 22 both cost zero.

## Reading the notation

**Value → region → scoring rule → timing.** Each link returns an immutable declaration. The receiver determines which methods are available next:

| Receiver | Choose a method | Result |
|---|---|---|
| Value (sample or window) | `between`, `near`, `at_least`, `at_most`, `one_of` as its domain permits | Region with the same scope |
| Region | `allow`, `prefer`, `penalize` | Rule retaining membership and how to score it |
| Value with a direct utility | `prefer_values`, `minimize`, `maximize` | Rule on the value |
| Sample rule | `each_step`, `at_step` | Finished rolling goal |
| Sample rule with two truth scores (allow, fixed miss or fixed event penalty) | `always`, `eventually`, `enter_and_hold` | Finished rolling goal with one score for the window |
| Sample region | `count`, `duration`, `fraction` | Numeric **window value**; compare or score it just like any other numeric value |
| Rule on a window value | `per_window` | Finished rolling goal with one score for the summary |

A sample rule can also bind directly to a single graph slice. For a rolling declaration, **pass the window exactly once**, as the required `over=` keyword on the final method. A finished goal has no further builder methods. Use `g` to name variables, combine inputs, or construct windows. Call scoring and timing methods directly on the preceding expression.

The reference tables use `x = g.var("x")`, `band = x.between(18, 22)`, `dock = g.var("docked").one_of([1])`, and `w = g.episode()`. **Family** notes flag dependencies on the observation domain or inference algebra.

### 1. Name values and regions

| Method or operator | Example | Meaning |
|---|---|---|
| `g.var(name, *, labels=None)` | `mode = g.var("mode", labels={"idle": 0, "docked": 1, "moving": 2})` | Bind a named observation. An optional label map covers the domain bijectively and preserves its stored indices. **Family: categorical labels only.** |
| `g.vector(*values)` | `g.vector(g.var("x"), g.var("y")).near((2, 5))` | Stack numeric scalars in the written coordinate order and target that point. |
| Indexing and affine arithmetic | `(2 * g.var("flow")[0] + g.var("inlet") - g.var("outlet")).near(0)` | Project numeric observations before testing the result. Addition, subtraction and multiplication by a finite scalar must respect units. |
| `.near(target)` | `x.near(20).prefer(sd=2)` | The ideal set is the point 20; the next method supplies the falloff. **Family: a Gaussian point preference and an exact continuous equality use different factors.** |
| `.between(lo, hi, *, closed="both")` | `x.between(18, 22).allow()` | Include both bounds by default. Choose `"left"`, `"right"` or `"neither"` for other endpoints; ordered bounds may be infinite. **Family: native interval cells are half-open.** |
| `.at_least(bound)` | `g.var("charge").at_least(30).prefer(loss="linear", nats_per_unit=0.1)` | A charge of 25 costs 0.5 nat; a charge of 35 costs zero. |
| `.at_most(bound)` | `g.var("defect_count").at_most(2).allow()` | Counts 0, 1 and 2 satisfy this ceiling. The value may also be a computed count. |
| `.one_of(members)` | `mode.one_of(["idle", "docked"]).allow()` | Admit either listed label. **Family: exact membership in a finite discrete domain.** |
| `g.any_of(*regions)` | `g.any_of(g.var("a").one_of([1]), g.var("b").one_of([1])).allow()` | Either Boolean may be true. Forecasting the joint condition generally requires more than the individual marginals. |
| `g.all_of(*regions)` | `g.all_of(dock, g.var("charge").at_least(80)).prefer(miss_cost=3)` | Docking and sufficient charge must coincide. Missing one or both conditions incurs a single three-nat penalty. |
| `.delta()` | `x.delta().between(-2, 2).allow()` | Limit change between consecutive samples. The first change is unknown unless a previous observation or saved boundary is available. |

Empty regions, incompatible units, out-of-domain labels and conflicting bindings are authoring errors. A single-slice name resolves against the template. A rolling builder maps each logical observation name to its planning slices and executed feedback field. For a moving setpoint use `(x - g.var("reference")).near(0)` and bind each planned reference. A derived Boolean may compile into a joint factor or a reusable Boolean edge. Units and label order belong to the binding. For composition, combine values or regions of the same scope (sample or window) before choosing a scoring rule.

### 2. Specify support, preferences and penalties

All finite scores below are relative log weights in **nats**. Adding a two-nat penalty multiplies relative weight by `exp(-2)`. A finite utility of zero gives unit relative weight. A hard exclusion gives zero weight.

| Method | Example | Meaning |
|---|---|---|
| `.allow()` | `x.between(5, 35).allow()` | Log weight is zero inside and minus infinity outside. A physical system can still produce an excluded observation. |
| `.prefer(…)` | `band.prefer(sd=(1, 4))` | All in-band values have zero penalty. One unit below or four above costs 0.5 nat; the scales are ordered below, above. |
| `.penalize(*, nats)` | `mode.one_of(["idle"]).penalize(nats=2)` | Charge when the region is true. A fixed-miss preference charges when it is false. |
| `.prefer_values(utilities, *, otherwise)` | `mode.prefer_values({"docked": 2}, otherwise=0)` | Docking has `exp(2)` times the preference weight of idling. Set `otherwise=-math.inf` to exclude unlisted outcomes. **Family: categorical.** |
| `.minimize(*, nats_per_unit)` | `g.var("energy_used").minimize(nats_per_unit=0.2)` | Five additional units cost one nat throughout the domain. A signed quantity can keep improving past zero. |
| `.maximize(*, nats_per_unit)` | `g.var("yield").maximize(nats_per_unit=0.5)` | Two additional units earn one nat of relative preference. **Family: an unbounded linear tilt needs a compatible model and a finite integral.** |

**Choose one penalty form for `.prefer()`.** Here `d` is distance outside the ideal region; inside, `d = 0`.

| Form | Example | Penalty |
|---|---|---|
| Symmetric quadratic | `x.near(20).prefer(sd=2)` | The penalty is `0.5 * (d/2)**2`. The scale is in observation units and equals the standard deviation for an untruncated symmetric Gaussian point target. |
| Asymmetric quadratic | `x.near(20).prefer(sd=(1, 4))` | Below the target use 1; above it use 4. This shape is generally non-Gaussian. |
| Vector quadratic | `g.var("position").near([2, 5]).prefer(cov=[[4, 1], [1, 2]])` | Use half the squared Mahalanobis distance with this symmetric positive-definite covariance. **Family: Gaussian for an affine value and point target.** |
| Linear distance | `x.at_most(22).prefer(loss="linear", nats_per_unit=2)` | The penalty is `2*d`; at 25 it is six nats. |
| Fixed miss | `dock.prefer(miss_cost=3)` | A miss costs three nats. The timing method determines how often membership is assessed. |

For `.prefer()`, exactly one of `sd`, `cov`, `miss_cost`, or the pair `loss="linear", nats_per_unit=…` is required. Scales must be finite and positive; fixed costs must be finite and nonnegative. The first release vocabulary defines distance for a numeric point, a scalar band or bound, and a union of these regions on the same scalar in the same units (minimum distance). At an excluded open endpoint, membership is false and distance to the region is zero. A hard or fixed-miss goal sees the exclusion; a continuous distance penalty is zero there. Other Boolean combinations accept a fixed miss cost. Covariance applies to vector point targets. A numeric trajectory summary can itself be placed in a scalar band or compared with a bound.

**Composition and free energy.** Named goals on the same scope add their log weights, so hard supports intersect. Two named penalties charge twice when both fire. An empty intersection is infeasible. A normalized prior requires a finite, strictly positive integral against its declared base measure. Two closed real bands sharing just one endpoint have zero Lebesgue mass even though they intersect. An affine Gaussian observation likelihood normalizes in observation space and may be flat along some state directions. An implementation must retain the normalizers required by the chosen graph objective and state which terms enter its free-energy ledger. A flat half-line or a linear tilt on the whole real line cannot by itself be a normalized continuous prior. Admit it only with a valid factorization and integrability contract. A monitoring cost can still be evaluated on a measured value.

A realized penalty is a property of an outcome. To use it in planning, identify the owning factor and objective: the expected penalty for a 50% chance of a three-nat miss is 1.5 nats; the negative log of the mean weight is about 0.645 nats. These quantities can rank actions differently. Preserve the model’s declared inference semantics (e.g. the expected log preference term of discrete GFE). A binding without a qualified lowering for that objective must report the missing capability.

### 3. Choose timing once

Step 1 is the first committed successor tick after activation. An explicit missing or partial reading advances the tick. Silence between events, an inference sweep and a retry of the same event each add zero ticks. A boundary reading at activation may seed a previous predicate.

| Final method on a rule | Example | Meaning |
|---|---|---|
| `.at_step(k, *, over)` | `dock.prefer(miss_cost=2).at_step(3, over=w)` | Score the third tick in the window. A missing value on that tick leaves the score unknown. |
| `.each_step(*, over)` | `dock.penalize(nats=1).each_step(over=w)` | Charge one nat per docked sample, including consecutive samples. |
| `.eventually(*, over)` | `dock.allow().eventually(over=w)` | Apply the hard rule to “docked at least once.” A confirmed docking fulfills the goal even if the agent later leaves. |
| `.always(*, over)` | `band.prefer(miss_cost=2).always(over=w)` | Apply the fixed miss to “in band on every tick.” One or more confirmed excursions cost two nats for the whole window. |
| `.enter_and_hold(*, by_step, over)` | `dock.allow().enter_and_hold(by_step=5, over=w)` | Require a first in-region sample by step five inclusive and continued membership through window close. An in-band first sample qualifies; leaving and returning violates this version. |
| `.per_window(*, over)` | `dock.count(by="entry").at_least(2).allow().per_window(over=w)` | Score the threshold on the window’s entry count once. |

**Per tick versus once.** For readings 20, 24, 25, 19 and a band of 18–22:

```python
rule = band.prefer(miss_cost=2)
per_reading = rule.each_step(over=w)     # 0 + 2 + 2 + 0 = 4 nats
whole_episode = rule.always(over=w)      # one false window predicate = 2 nats
```

The Boolean timing methods (`.always()`, `.eventually()`, `.enter_and_hold()`) evaluate membership along the path first, then apply the rule **once** to the resulting truth value. The retained rule can be `.allow()`, `.prefer(miss_cost=…)`, or `.penalize(nats=…)`. A Boolean verdict has no distance in degrees, so a distance-based rule used with these methods is an authoring error. Choose `.each_step()` for repeated distance costs. Continuous coverage between samples requires a time-coverage model.

**Numeric summaries define the quantity being scored.** Start from sample membership, derive one value for the window, then choose its region and tolerance. For instance, a shortfall in a time fraction is measured in fractions of the window. Its penalty scale has those units. The window appears only on the terminal `.per_window(over=…)`.

| Window-value method on a sample region | Example | Meaning |
|---|---|---|
| `.count(*, by="sample")` | `dock.count(by="entry").at_least(2).allow().per_window(over=w)` | Count false-to-true transitions and require two. With `by="sample"` three docked readings count three times; a docked first reading without a known preceding false gives no confirmed entry. |
| `.duration()` | `band.duration().at_least(600).prefer(miss_cost=2).per_window(over=w)` | Pay two nats at close if in-band time falls short of 600 seconds. |
| `.fraction(*, metric)` | `band.fraction(metric="elapsed").at_least(0.9).allow().per_window(over=w)` | Require 90% of the window's elapsed time in band. With `metric="steps"`, the denominator is the number of sample opportunities. |

For distance traveled, `band.fraction(metric=g.var("odometer"))` weights intervals by nonnegative increments of the cumulative reading. Elapsed time and distance require declared interval coverage (e.g. a piecewise-constant signal held until its next change). A bare point reading supplies no evidence about an unsampled interval. Denominators include unknown portions; a zero denominator is unknown.

### 4. Window constructors for the `over=` argument

| Window | Example | Meaning |
|---|---|---|
| `g.episode()` | `band.allow().at_step(1, over=g.episode())` | Check the first successor in each episode. An explicit reset closes one instance and opens the next. |
| `g.session()` | `dock.allow().eventually(over=g.session())` | The host supplies the session ID and open/close events. Restoring a session resumes its progress. |
| `g.lifetime()` | `dock.count().at_most(10).allow().per_window(over=g.lifetime())` | Count across episodes of one agent lineage. A fresh lineage starts at zero; a restored lineage retains its count. |
| `g.next_steps(n)` | `dock.allow().eventually(over=g.next_steps(8))` | Close eight steps after activation. Replanning at step seven leaves one step. |
| `g.trailing_steps(n)` | `dock.count().at_most(2).allow().per_window(over=g.trailing_steps(8))` | Evaluate a distinct eight-step window at each tick once eight have elapsed. Each verdict belongs to its own closing tick. |
| `g.calendar(start, end)` | `day = g.calendar("2026-12-01T08:00:00Z", "2026-12-01T17:00:00Z")` | Include the start and exclude the end. Restarting at noon preserves the 17:00 deadline. |
| `g.calendar_day(zone)` | `dock.allow().eventually(over=g.calendar_day("America/Los_Angeles"))` | Open one window per local civil day. Duration uses actual elapsed time between local midnights, including daylight-saving transitions. |

Step indices and lengths are positive integers. Reject a statically impossible offset such as step nine in a fixed eight-step window. The host declares activation and close for each instance. A goal at step eight in an episode that ends at step five closes unknown because its sample never existed. An episode reset leaves calendar windows active. Across an environment reset, preserve their totals but break physical adjacency for entries and deltas; a supplied reset reading can seed the new baseline. Checkpoint restore preserves adjacency. Absolute timestamps require offsets and ordered endpoints. On-time evidence comes from the host's event-time stream, including explicit close/coverage signals when no readings arrive. A metric measures the window; it does not define the identity of the session or shipment being monitored.

Trailing windows are named by their closing tick. Step 1 of a full trailing window is its oldest sample. A planned trailing goal charges each completed window once, so overlapping windows can count a shared sample more than once. For example, three-step window totals of 3 and 3 over four unit penalties contribute 6. For the same four hits, `band.penalize(nats=1).each_step(over=g.episode())` charges 4. Checkpoint enough history to expire the correct sample.

## Composed examples

### A hard envelope, a comfort band and an energy penalty

```python
trip = g.session()
temp = g.var("temperature")
goals = {
    "operating_range": temp.between(5, 35).allow().each_step(over=trip),
    "comfort": temp.between(18, 22).prefer(sd=2).each_step(over=trip),
    "energy": g.var("energy_this_step").minimize(nats_per_unit=0.2).each_step(over=trip),
}
```

At 24 degrees and five units of energy, the step is admissible and incurs 1.5 nats of relative penalty. At 36 degrees its goal weight is zero regardless of energy use. **Family:** a continuous hard band and quadratic shoulders together are non-Gaussian; using a single Gaussian centered at 20 changes the goal.

### Two acceptable targets and a penalty for a simultaneous event

```python
stop = g.var("position")
targets = g.any_of(stop.near(0), stop.near(20))
alarm = g.var("alarm").one_of([1])
goals = {
    "destination": targets.prefer(sd=2).at_step(8, over=g.next_steps(8)),
    "docked_during_alarm": g.all_of(dock, alarm).penalize(nats=3).eventually(over=g.episode()),
}
```

Either destination is ideal; the terminal position 10 has a 12.5-nat penalty. The dock-and-alarm region is formed first, and a confirmed occurrence triggers the three-nat charge once per episode. **Family:** minimum distance to two targets is a multimodal potential; a Gaussian at their average or a normalized Gaussian mixture changes the scores.

### Dock twice by Friday and preserve fulfillment after restart

```python
week = g.calendar("2026-11-30T00:00:00-08:00", "2026-12-04T17:00:00-08:00")
delivery = dock.count(by="entry").at_least(2).allow().per_window(over=week)
```

Given a preceding undocked reading, the sequence `docked, docked, undocked, docked` fulfills the promise on the fourth reading. Forecasting that sequence can guide a plan; only committed evidence can fulfill the recorded promise. **Family:** a bounded discrete graph can carry a previous-docked bit and a count saturated at two; the rolling-agent adapter would checkpoint their observed counterparts.

### A threshold on exposure versus a penalty on each excursion

```python
daily = g.calendar_day("America/Los_Angeles")
coverage = band.fraction(metric="elapsed")
time_in_band = coverage.at_least(0.9).prefer(miss_cost=3).per_window(over=daily)
goals = {
    "time_in_band": time_in_band,
    "overshoot": x.at_most(22).prefer(loss="linear", nats_per_unit=0.1).each_step(over=daily),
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
