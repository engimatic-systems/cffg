# Goal language · proposed syntax

**Review ticket:** [cglr-jsl0](../../.tickets/cglr-jsl0.md). Examples use the proposed namespace `from cffg import goals as g`. This is a design for review. For v1, `cffg.goals` is the single public goal-authoring API. The [fixed categorical prototype in #278](../../src/cffg/core/goals.py) supplies its numerical backend and the existing [lint audit](../../src/cffg/core/model_lint.py) remains available.

The [categorical sample API](../../README.md#categorical-goals-in-nats) implements the first slice. The remaining [rolling interface](../../.tickets/cgfs-oqid.md) and [numeric goal families](../../.tickets/cgfs-ot9h.md) are future work. Examples of those features describe their intended behavior.

```python
comfort = g.var("temperature").between(18, 22).prefer(sd=2).each_step(over=g.episode())
```

Read left to right: select temperature, mark the comfort band, choose the cost of leaving it, then apply that cost at each step of the episode. A reading of 24 costs 0.5 nat. The default band is [18, 22). At 22 the distance penalty is zero even though membership is false.

## Reading the notation

**Value → region → scoring rule → timing.** Each link returns an immutable declaration. The receiver determines which methods are available next:

| Receiver | Choose a method | Result |
|---|---|---|
| Value (sample or window) | `between`, `near`, `at_least`, `at_most`, `one_of` as its domain permits | Region with the same scope |
| Sample value | `allow` | Rule admitting the whole declared domain with zero relative penalty |
| Region | `allow`, `prefer`, `penalize` | Rule retaining membership and how to score it |
| Value with a direct utility | `prefer_values`, `prefer_bands`, `minimize`, `maximize` | Rule on the value |
| Fixed categorical rule on one sample variable with a known label domain | `probabilities` | Preference vector in stored label order |
| Sample rule | `each_step`, `at_step` | Finished rolling goal |
| Sample rule with two truth scores (allow, fixed miss or fixed event penalty) | `always`, `eventually`, `enter_and_hold` | Finished rolling goal with one score for the window |
| Sample region | `count` | Numeric **window value**; compare or score it just like any other numeric value |
| Rule on a window value | `per_window` | Finished rolling goal with one score for the summary |

A sample rule can also bind directly to a single graph slice. For a rolling declaration, **pass the window exactly once**, as the required `over=` keyword on the final method. A finished goal has no further builder methods. Use `g` to name variables, combine inputs, or construct windows. Call scoring and timing methods directly on the preceding expression.

The reference tables use `x = g.var("x")`, `band = x.between(18, 22)`, `dock = g.var("docked").one_of([1])`, and `w = g.episode()`. **Family** notes flag dependencies on the variable domain or inference algebra.

### 1. Name values and regions

| Method or operator | Example | Meaning |
|---|---|---|
| `g.var(name, *, labels=None)` | `mode = g.var("mode", labels={"idle": 0, "docked": 1, "moving": 2})` | Select any declared model variable by its exact scoped name or rolling binding, including an action or latent state. An optional label map covers the domain bijectively and preserves its stored indices. **Family: categorical labels only.** |
| `g.vector(*values)` | `g.vector(g.var("x"), g.var("y")).near((2, 5))` | Stack numeric scalars in the written coordinate order and target that point. |
| Indexing and affine arithmetic | `(2 * g.var("flow")[0] + g.var("inlet") - g.var("outlet")).near(0)` | Project numeric variables before testing the result. Addition, subtraction and multiplication by a finite scalar must respect units. |
| `.near(target)` | `x.near(20).prefer(sd=2)` | The ideal set is the point 20; the next method supplies the falloff. **Family: a Gaussian point preference and an exact continuous equality use different factors.** |
| `.between(lo, hi, *, closed="left")` | `x.between(18, 22).allow()` | Admit 18 ≤ x < 22 by default, so adjoining bands assign a cut to the upper band. Other endpoint choices are `"both"`, `"right"` and `"neither"`. Bounds may be infinite. **Family: native interval cells are half-open.** |
| `.at_least(bound)` | `g.var("charge").at_least(30).prefer(loss="linear", nats_per_unit=0.1)` | A charge of 25 costs 0.5 nat; a charge of 35 costs zero. |
| `.at_most(bound)` | `g.var("defect_count").at_most(2).allow()` | Counts 0, 1 and 2 satisfy this ceiling. The value may also be a computed count. |
| `.one_of(members)` | `mode.one_of(["idle", "docked"]).allow()` | Admit either listed label. **Family: exact membership in a finite discrete domain.** |
| `g.any_of(*regions)` | `g.any_of(g.var("a").one_of([1]), g.var("b").one_of([1])).allow()` | Either Boolean may be true. Forecasting the joint condition generally requires more than the individual marginals. |
| `g.all_of(*regions)` | `g.all_of(dock, g.var("charge").at_least(80)).prefer(miss_cost=3)` | Docking and sufficient charge must coincide. Missing one or both conditions incurs a single three-nat penalty. |
| `.delta()` | `x.delta().between(-2, 2).allow()` | Limit change between consecutive samples. The first change is unknown unless a previous observation or saved boundary is available. |

Empty regions, incompatible units, out-of-domain labels and conflicting bindings are authoring errors. A single-slice name resolves against the template. A rolling binding maps each logical name to per-slice variables and, when available, real feedback. An action or hidden state can carry a goal even without a sensor for it. For a moving setpoint use `(x - g.var("reference")).near(0)` and bind each planned reference. A derived Boolean may compile into a joint factor or a reusable Boolean edge. Units and label order belong to the binding. For composition, combine values or regions of the same scope (sample or window) before choosing a scoring rule.

### 2. Specify support, preferences and penalties

All finite scores below are relative log weights in **nats**. Adding a two-nat penalty multiplies relative weight by `exp(-2)`. A finite utility of zero gives unit relative weight. A hard exclusion gives zero weight.

| Method | Example | Meaning |
|---|---|---|
| `.allow(*, objective=None)` on a value | `g.var("cough").allow()` | Assign zero relative log weight to every value. **Categorical:** a predicted sensor gets a uniform goal and retains its registered information term. **Continuous:** a flat weight on an unbounded domain requires a valid likelihood or potential construction wherever a normalized prior would be improper. |
| `.allow(*, objective=None)` on a region | `x.between(5, 35).allow()` | Log weight is zero inside and minus infinity outside. A physical system can still produce an excluded observation. |
| `.prefer(…)` | `band.prefer(sd=(1, 4))` | All in-band values have zero penalty. One unit below or four above costs 0.5 nat; the scales are ordered below, above. |
| `.penalize(*, nats, objective=None)` | `mode.one_of(["idle"]).penalize(nats=2)` | Charge when the region is true. A fixed-miss preference charges when it is false. |
| `.prefer_values(utilities, *, otherwise, objective=None)` | `mode.prefer_values({"docked": 2}, otherwise=0)` | Docking has `exp(2)` times the preference weight of idling. Set `otherwise=-math.inf` to exclude unlisted outcomes. **Family: categorical.** |
| `.prefer_bands(values, *, cuts, utilities, objective=None)` | `g.var("level").prefer_bands([0, 5, 10], cuts=[5, 10], utilities=[-2, 0, 1])` | The three label indices have coordinates 0, 5 and 10. A cut belongs to the upper band, giving utilities −2, 0 and 1 in index order. **Family: finite categorical coordinates, which may repeat.** |
| `.probabilities(*, dtype="float32")` | `mode.prefer_values({"moving": -math.inf, "docked": math.log(3)}, otherwise=0).probabilities(dtype="float32")` | Emit the normalized fixed preference [0.25, 0.75, 0] in declared index order. **Family: a single categorical sample variable with a complete finite domain.** |
| `.minimize(*, nats_per_unit, objective=None)` | `g.var("energy_used").minimize(nats_per_unit=0.2)` | Five additional units cost one nat throughout the domain. A signed quantity can keep improving past zero. |
| `.maximize(*, nats_per_unit, objective=None)` | `g.var("yield").maximize(nats_per_unit=0.5)` | Two additional units earn one nat of relative preference. **Family: an unbounded linear tilt needs a compatible model and a finite integral.** |

All scoring methods accept the optional planning keyword `objective`. To materialize probabilities without a graph, give the complete label map or the ordered coordinates in `prefer_bands`. The JAX-free backend uses shifted softmax, preserves exact exclusions, and rejects empty support or a finite supported weight that becomes zero or subnormal at the requested precision. Utilities, partitioned bands and hard avoidance from #278 all have a fluent spelling here. Its public constructor/export and README examples would be consolidated when this design is implemented. Numeric model lint still audits the actual categorical prior and likelihood used by the graph.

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

### How a planning rule selects its objective

| Bound role | Default emitted into the planning graph | Explicit choice |
|---|---|---|
| Predicted observation | Attach the normalized goal and a `ConstraintKind.P_SUBSTITUTION` declaration on its identified generating output. Require a registered composite for that family and goal. Its GFE includes the expected log preference and the owner's epistemic terms. | `g.var("sensor").near(20).prefer(sd=2, objective="bfe")` requests ordinary likelihood conditioning, for example on a supported affine Gaussian chain. A missing GFE owner produces an admission error. |
| Action/control or state | Attach an ordinary BFE prior or potential. On a planning action, multiply the model's habit by its goal weights in log space and preserve the support and normalization terms. The perception graph clamps the **applied** action. | `g.var("action").one_of(["ask"]).penalize(nats=0.1, objective="bfe")` prices the action directly, given the model's action labels. Selecting GFE requires a registered generating-output role. |
| Derived or joint target | Resolve its declared role and factor owner, including the owner of any path predicate. An ambiguous role needs an explicit binding. | Either objective requires a supported realization on the actual joint scope. Changing an existing model constraint requires an explicit compatible construction. |

The objective keyword selects the construction at this binding. An ordinary action prior can coexist with observation GFE elsewhere in the same graph. Combine goals sharing a generating output and slice before attaching the preference. Preserve each named penalty and the normalization constants needed by the ledger, and charge the output's epistemic term once. Distinct sensors retain their registered owners. A solver reports its objective and approximation. A conflicting bead at the requested owner fails admission; other owners keep their constraints.

For a fixed action with a 50% chance of a three-nat miss, the expected penalty term is 1.5 nats. Ordinary exact marginalization of those same relative weights costs `-log((1 + exp(-3)) / 2)`, about 0.645 nats, before any common preference normalizer. For binary good/bad outcome preferences, choose `nats = math.log((1 - p) / p)`. For a finite nonnegative bad-outcome penalty use `0 < p <= 0.5`; use hard exclusion for zero. At `p = 0.01` the penalty is 4.595 nats and the preference odds are 99 to 1. The model's predicted probability of the bad outcome depends on its dynamics and policy.

### 3. Choose timing once

Step 1 is the first committed successor tick after activation. An explicit missing or partial reading advances the tick. Only a successful real feedback call advances time. Planning, silence and a failed validation add zero ticks. The caller submits each physical step once. A boundary reading at activation may seed a previous predicate.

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

**Count samples or entries.** Start with a sample region, form the numeric window value, then score its magnitude or compare it with a bound.

| Window-value method | Example | Meaning |
|---|---|---|
| `.count(*, by="sample")` | `dock.count(by="entry").at_least(2).allow().per_window(over=w)` | Require two false-to-true transitions. Three consecutive docked readings contribute three samples, but at most one entry. A known preceding false can establish an entry on the first sample. |

### 4. Windows for the `over=` argument

| Window | Example | Meaning |
|---|---|---|
| `g.episode()` | `band.allow().at_step(1, over=g.episode())` | Check the first successor in each episode. An explicit reset closes the old instance and starts a new one. |
| `g.next_steps(n)` | `dock.allow().eventually(over=g.next_steps(8))` | Close eight committed successor ticks after activation. Replanning at step seven leaves one step. |

Lengths and offsets are positive integers. Step nine in a fixed eight-step window is an authoring error. Episode reset ends both kinds of active window. An obligation cut short stays unknown unless the available evidence already decides it. A reset reading may seed the next episode's baseline. Restoring a checkpoint resumes the same window and preserves adjacency.

## Composed examples

### A hard envelope, a comfort band and an energy penalty

```python
trip = g.episode()
temp = g.var("temperature")
goals = {
    "operating_range": temp.between(5, 35, closed="both").allow().each_step(over=trip),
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

### Dock twice within eight steps

```python
delivery = dock.count(by="entry").at_least(2).allow().per_window(over=g.next_steps(8))
```

Given a preceding undocked reading, the sequence docked, docked, undocked, docked fulfills the goal on the fourth tick. An imagined docking affects planning only. **Family:** a discrete forecast can carry a previous-docked bit and a count saturated at two.

### Ask another question or give a verdict

Consider an illustrative diagnostic environment with 16 optional binary symptom readings, a hidden condition, one categorical action and a graded verdict. A question can reveal one or several readings. Suppose the first applied question reveals cough and fever together, and the second reveals fatigue. On an ask-only tick the modeled verdict is the neutral label `pending`. Use a planning horizon of at least two steps so a question can precede commitment. The grade depends on the applied choice and hidden condition. The filter receives a grade only when the environment returns one.

```python
symptoms = ("cough", "fever", "fatigue") + tuple(f"symptom_{i}" for i in range(4, 17))
asks = [f"ask_{name}" for name in symptoms]
turn = g.episode()
rules = {
    "question_cost": g.var("action").one_of(asks).penalize(nats=0.1).each_step(over=turn),
    "verdict_value": g.var("verdict").prefer_values(
        {"correct": 2, "partial": 0.5, "wrong": -6}, otherwise=0
    ).each_step(over=turn),
}
for name in symptoms:
    rules[f"sense_{name}"] = g.var(name).allow().each_step(over=turn)
agent = RollingAgent.from_templates(plan=plan, filter=perception, bindings=bindings, goals=rules)
agent.observe(applied_1, {"cough": 1, "fever": 0})
agent.observe(applied_2, {"fatigue": 1})
```

The example binds 18 goals in one plan. On the second tick only fatigue supplies symptom evidence. In the planning graph, give each unqueried binary sensor the same fair forecast `[0.5, 0.5]` as a queried noise-only sensor. A disjoint “unavailable” label reveals which question was asked. With action U and condition D inferred jointly, the sensor information term includes both I(U; X) and I(D; X | U). Matching the two fair forecasts makes the first term zero for a noise-only sensor. The filter still leaves missing ports unclamped. If actual availability carries evidence about the condition, declare it as its own observed variable.

For a fixed action, a channel revealing a fair hidden bit yields `log(2)` nats about that bit. An independent fair reading yields zero. With equal preferences and other terms equal, that local gain exceeds the 0.1-nat question cost. For an even correct/wrong blind guess, the expected verdict utility is −2 nats, compared with zero for pending. With 99% probability of a correct verdict it is +1.92 nats. Action selection also depends on future outcomes and the other factors. Distinct sensor terms in a local GFE ledger need not equal the joint information in correlated answers. **Family:** the default requires a registered categorical observation composite, including for the verdict. Its GFE values informative grader feedback as well as grade utility; select `objective="bfe"` explicitly for ordinary verdict conditioning.

## RollingAgent and custom graphs

**The builder supplies the world model. The agent wires the goals.** The binding contract describes selected interfaces of the supplied CFFG. State factorization, number of sensors and goals, variable names, graph topology and registered native factors belong to the modeler. A custom model can expose just the interfaces it needs. There is no wrapper-imposed port or goal count cap. Inference and memory limits depend on the chosen graph and solver.

| Binding supplied by the model or its adapter | Example on a two-slice plan |
|---|---|
| Logical variable, role, ordered domain/labels or units, and per-slice edge names. Resolve the generating output for each observation used for GFE. | `cough` → `visit/1/cough`, `visit/2/cough`, produced by the corresponding `cough_sensor.out`; `action` → the two question/commit selectors. |
| Executed feedback fields and optional matching perception DATA or action ports. A field used only by a host monitor needs no planning edge. | Feedback key `cough` → `actual/cough`; the applied action → `actual/command`. A hidden condition has a planning edge and no measured field. |
| Decision readout and state carried between perception and planning, with compatible domains on both sides. | A joint discrete belief can carry correlated blocks; a Gaussian boundary can carry a mean and full covariance. An explicit factorized carry declares its approximation. |

For example, a builder can generate the variable entries for all 16 symptom channels with the same small binding record. The strings below are scoped names in its own templates. Read domain shapes and ordered indices from the declarations, and validate any supplied labels or units against them.

```python
sensor_bindings = {
    name: {
        "role": "predicted_observation",
        "edges": [f"visit/{t}/{name}" for t in range(1, 9)],
        "data": f"actual/{name}",
    }
    for name in symptoms
}
```

Here each planning edge is open and has one incident registered generating output, so the adapter infers it on the original template before attaching goals. For an interior or ambiguous edge, supply a per-slice `generators` list of (factor name, output role) pairs. Validate explicit pairs against incidence, role and required composite. An unresolved or incompatible owner fails admission with the field and slice named. Include the action, verdict and other bound variables alongside these sensors. A latent state needs no DATA port, and an action prior needs no observation generator. The adapter owns these bindings and the temporal progress machinery outside `cffg.core`; the output of lowering is an ordinary serializable template and its arrays. Existing custom factors elsewhere in the graph need no goal-specific adapter.

The proposed entry points take the same named `goals` and `monitors` maps (default empty). Templates are supplied with their point arrays. The bindings above can be produced by a builder or supplied alongside authored templates. Bindings that also appear in a serialized agent declaration must agree on decision, DATA and carry interfaces. The following examples show alternative entry points.

```python
agent = RollingAgent(builder, horizon=8, bindings=bindings,
                     goals={"delivery": delivery}, monitors={"alarm_seen": alarm.allow().eventually(over=w)})
agent = RollingAgent.from_templates(plan=plan, filter=perception, bindings=bindings, goals=rules)
continuous = RollingAgent.from_gaussian_bundles(plan_bundle, filter_bundle, bindings=bindings,
                                                 goals=continuous_goals, monitors=continuous_monitors)
goal_template, goal_arrays = g.lower(template, arrays, bindings=slice_bindings,
                                     goals={"comfort": band.prefer(sd=2, objective="bfe")})
```

Use the builder form for generated windows, `from_templates` for custom plan/filter pairs, and `g.lower` for an immutable single-slice template transformation. The agent uses the same lowering rules across a planning window. Bind before compilation, validate the interface against both graphs, then create goal factors, parameter blobs, required beads and bounded progress variables. Reuse existing compatible goal factors and qualified owners; use native equality wiring where required by edge degree. Reject an ambiguous prewired preference instead of multiplying it twice. `build_rollout` remains a supported convenience builder, including its existing prewired calls.

Plan **all** named goals jointly with one planning graph per layout. Filter **all** feedback for a tick with one perception graph. A goal contributes to planning and has a named execution record; a monitor reads committed evidence only. Goal and monitor IDs must be unique across the maps. A failure names the goal, variable, slice and missing binding or factor capability. A model can attach a monitor to a measured quantity whose planning factor has no supported lowering. A latent variable can shape planning; absent decisive real evidence, its execution record stays unknown. An inferred posterior must be labeled as such. For an action goal, the record uses the command actually applied.

### Feedback and checkpoint contract

`observe(applied_action, observations)` accepts a mapping of logical field names to native DATA values or `None`. Validate the whole action and mapping before a single commit. Start from the tick's carried belief and clear all omitted or explicitly missing observation ports for this tick, including values bound on a previous tick. Clamp the supplied fields and executed action together. A measured zero is evidence and differs from a missing field. Observation-dependent learning uses the same per-port masks. Two sensors that share a parameter and supply just one reading contribute one observed emission statistic; latent transition updates follow their own declared learning rule. An empty mapping advances one tick without sensor evidence. An unknown name, conflicting port binding or invalid value leaves beliefs, learning state, clocks and every goal record at their prior values. Legacy scalar feedback is accepted on a single categorical observation port. [Native partial binding](../../src/cffg/lifecycle.py) · [Discrete rolling agent](../../src/cffg/agent.py)

**Family-specific feedback.** `GaussianRollingAgent`, returned by the Gaussian/hybrid factory, keeps its proposal and pending-tick contract, including `observe(applied, observations, tick=tick)` and its existing single-vector form. For an outstanding decision, compare the applied command and canonical named feedback, including masks and monitor fields, when validating a retry. Mapping order and the two spellings of missing are equivalent. This preserves the pending-feedback check without requiring a durable event log. A native Gaussian sensor masks a whole vector. Model separately optional coordinates as separate supported projection ports. Learned or latent quantities keep their model-native uncertainty. No goal preference becomes an observed reading in the perception graph. [Gaussian feedback](../../src/cffg/gaussian_agent.py)

Checkpoint goal and binding identities, activation/episode tick, terminal status, accumulated cost and sufficient joint progress alongside the agent state. For an uncertain entry count, retain the attainable (count, previous truth) pairs or an equivalent statistic. Separate bounds can lose the correlation that decides the next entry. Plan from this committed prefix. Uncertain progress that correlates with model state needs a joint boundary or a declared and qualified approximation. Identical one-time marginals can give different chances of eventually docking.

Boolean records are pending, fulfilled, violated or unknown at close. Use all completions consistent with the evidence. A point or known set can establish a predicate; interpreting a noisy or interval DATA likelihood as a real-world verdict requires an explicit evidence interpretation. False, missing, true proves an entry within the span, although its tick is unknown. Report graded costs when identifiable. A plan that runs out of horizon leaves an undecided obligation pending and discloses any terminal approximation.

**Implementation checks required for this contract**

- On the 16-sensor fixture above, compare planning beliefs and the full objective with a manually wired graph containing the same factors and beads. Two goals on one sensor must retain both utilities and one epistemic term. Reordering either map must preserve the result.
- Filter two observed ports, then one different port, then an empty mapping. Compare each posterior with a fresh manual filter using exactly that tick’s evidence. A malformed final field must leave the complete prior agent state intact.
- Give two emission ports one shared learnable. Observe A alone, B alone with a different value, both, then neither. Compare each update with the prior plus an independent sum over **only the observed ports**. For categorical emissions check every Dirichlet count. For Gaussian regression emissions check every matrix-normal inverse-Wishart (MNIW) sufficient statistic, including effective sample count and cross-products. An omitted or explicitly missing port contributes exactly zero even when its predictive belief has unit mass. Both observed ports contribute once, and the empty tick leaves the shared emission posterior unchanged.
- On the one-step, 16-noise-sensor control, compare the odds of one specified question against the same commit action. A disjoint “unavailable” label inflates those odds relative to the fair-binary forecast. In the separate two-step control with one informative and one noise-only question, the highest-probability first action should be the informative question at a 50:50 condition prior and the likely verdict at 99:1.
- Restore with two live goals at different stages. Check the next applied-action cost, evidence masks and both progress records against uninterrupted execution. Exercise the existing single-port and Gaussian pending-decision call forms as compatibility cases.

## Which factor families matter?

This table describes ingredients on the PR base. The proposed temporal language and agent adapter still require implementation.

| Variable / goal | Available building blocks | Planning boundary for this proposal |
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
| 1. Subject or information source | Goals on entropy, beliefs, model structure, learned reward functions, or semantic features without a declared variable. A hard cap on the policy-conditional probability of overheating before conditioning on preferences requires a forecast distribution. A fixed outcome odds penalty is already expressible. |
| 2. Predicate, score or composition on known inputs | Arbitrary callbacks, nonlinear feature algebra, general mixtures, lexicographic priorities, adaptive weights and objectives coupling distinct agents. |
| 3. Temporal or evidence semantics | Fractions (including step fractions), elapsed duration or distance-weighted coverage, lifetime/session and calendar/DST windows, sliding windows with overlapping charges, nested event obligations and retroactive corrections. |
| 4. Inference realization for a fully expressible goal | Gaussian/interval bridges, predictive count factors, integrable linear tilts awaiting an appropriate backend, hybrid temporal-state solvers, and certificates for long-range continuous or joint constraints. |
| 5. Host delivery or tooling for an otherwise defined goal | Cross-process scheduling, session-ID protocols, event-ID/payload-digest deduplication, external attestations, distributed persistence, interactive authoring and historical migration. The spec defines record meaning; service guarantees and storage formats are open. |
| 6. Outside the feature | Physical enforcement, executing actuators, certifying safety of a real system, and other requests that neither declare, evaluate, plan toward nor record a goal. |
