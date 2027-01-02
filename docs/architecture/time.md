# Time glossary

When a ticket says “step”, ask **what advanced and by how much**.
Look up a call or a ticket in these tables. Sections 1 and 2 describe
current code. Section 3 maps the [roadmap](../ROADMAP.md) to those calls.
A caller can couple clocks at any depth. Equal counts on one run do not establish an identity.

## 1. Calls and counters

### Boundary contract

`Template.clock` serializes a [ClockSpec](../../src/cffg/core/clock.py).
At integer boundary `t` the caller can request an option. For the transition
`[t,t+1)`, `Execution(applied, primitive, requested)` records the option actually
accepted and the physical input actually executed. The primitive binds the
declared action DATA port. Unknown execution fails before inference.

At the right boundary, `EventId(source, episode, sequence)` identifies an
`Event` with lifetime capture and delivery ticks. `after` orders same-phase
validation with lexical tie breaking. Independent writes enter one joint
solve. A cycle or two writers of one port is invalid. A converged solve
publishes state and cursor together, followed by the next decision opportunity.

| Input | Effect |
|---|---|
| No event | Clear the reading for this transition. No new receipt. |
| Explicit `None` | Clear the reading and consume its identity. |
| Exact retry | Return the committed boundary without another solve. |
| Declared `copy_of` | Match the retained origin ID, capture time and value. No second likelihood. |
| Independent observation | Bind another port even when the readings agree. |
| Stop | A port makes it evidence. A portless stop supplies exogenous control only. Empty `targets=()` interrupts globally, named targets interrupt their subtrees. |
| Stale first reading | Reject pending historical replay. Expired IDs, changed duplicates and invalid times also fail before binding. |

Keep one high-water receipt per source. A newer sequence evicts the old one.
`TickCursor.checkpoint(clock)` and `TickCursor.restore(clock, record)` carry
the watermark with the model state. The clock schema participates in
`structure_hash`. Without a declaration the original entry points keep their
call order. `GoalProgress` counts from activation, including missing samples.

### Component phases

[`Rate(period, offset)`](../../src/cffg/core/phases.py) fires when
`tick % period == offset`. `ClockSpec.components` names the work due on the
same integer grid. `after` must form a DAG. Each physical input, parameter
publication and command edge has a single owner.

| Phase | Rule |
|---|---|
| `sense` | Reject off-phase input except an explicit stop or a same-time observation. |
| `infer` | Admit due inputs and emit declared categorical `outputs`. Idle intervals need no solve. Co-firing components use one joint solve and one graph ledger. |
| `renew` | On a due boundary or interrupt, read the lowest-index MAP of the declared categorical `command` edge. The caller supplies actual execution separately. Rolling agents use their own selection strategy. |
| `learn` | Fold each fresh statistic against the window's frozen parameter version. Publish the staged posterior only at its due boundary. |

A `consumed` input has one buffer slot until inference, then clears on the next
due inference. A `held` static input stays bound until a replacement or explicit
missing packet. An `absent` input has no buffer and must coincide with inference.
A pending sample cannot be overwritten. For dynamic filters each measurement
must be used on capture. Reusing the old clamp would create a new likelihood.

`elapsed=0` conditions the same Engine slice. It consumes no transition
statistic or command. A positive interval with control requires the primitive
that actually ran. For multiple transitions, bind each separately. A rolling
agent starts with a decision and can be preempted between renewals. A hold
spends no selection key. The controlled two-rate filter uses `Rate(thickness)` for slow boundaries.
`RollingAgent.forecast()` reads the joint after any rollover and predicts
one primitive. It never advances the clock or earns transition credit.

### Delayed decisions

Use `token = agent.boundary()` before dispatching work, then
`agent.propose(expected=token)`. Take a fresh token after the proposal for
`observe(..., expected=...)`. The lock protects validation and commitment.
A late `restore(path, expected=token)` checks the live destination before
replacement. A caller using `engine.boundary(step)` passes that token to
`run_tick` with the same committed state, cursor and learner.
The caller owns this immutable triple and must supply its latest version.

| Digest field | Interpretation |
|---|---|
| Revision and cutoff | Compare both even at the same tick. Selection, cancellation and progress can change a revision. New observations and locked feedback change the cutoff. Old archives without receipts have unknown prior evidence. |
| Beliefs and execution | Engine exposes declared categorical outputs and commands, falling back to categorical ports. An unavailable marginal is null. Rolling windows expose their carried beliefs, actual option and primitive. Ties list exact maximizers. Version 2 adds keyed options, intervals and preempted components. |
| Evidence | One converged graph or committed filter score with signed owners where available. The mask describes the latest readings. Counts cover the scored window, including its period prefix when known. Compare like masks, counts, objective, scope and bounds. Missing input alone says nothing about surprise. |
| Status | The latest attempt can fail while the previous committed filter evidence remains. Only an explicit witness establishes impossibility. Lost support, exhaustion and divergence carry no new evidence. A planning score stays separate. |

A [boundary digest](../../src/cffg/vm/boundary.py) is detached inspection
data. The native checkpoint retains continuation state. Without `expected`,
the original local calls and their duplicate-delivery rules still apply.

### Holding an applied option

A [termination gate](../derivations/D26-action-intervals.md) replaces a
component's periodic renewal rate. Declare one duration per option in
categorical order. An agent calls `act` or `propose` at a decision boundary.
During a hold the previous choice stays in force without another selection.

```python
from cffg.core import ClockSpec, Component, Execution, TerminationGate, TickCursor

gate = TerminationGate((("brief", 1), ("extended", 3)))
clock = ClockSpec(components=(Component("control", gate=gate),))
action = Execution(applied="extended", primitive=0, requested="brief")
delivery = TickCursor().stage(clock, execution=action)
assert delivery.cursor.remaining == 2
assert list(gate.forecast(["brief"], 3, cursor=delivery.cursor)) == [1, 1, 0]
```

On every physical transition pass the applied option and actual primitive.
With a legacy gate, `phases.ending` reports a closure once. `cursor.phase.interval` preserves
the elapsed interval, disposition and number of checks across restart.
`forecast` expands planned deadlines assuming no early exit and never
commits the proposed actions.

For observed completion name the DATA event in the gate. An independent
stop can also have a DATA port if its occurrence reveals evidence.
The [observed law](../derivations/D26-action-intervals.md#observed-checks)
fixes the priority of simultaneous events.

```python
from cffg.core import EventSource

gate = TerminationGate((("brief", 1), ("extended", 3)), observed="check")
clock = ClockSpec(
    (EventSource("check", "reading"), EventSource("cut", kind="stop")),
    "applied",
    (Component("fast", ("check",)),
     Component("slow", after=("fast",), infer="ending", gate=gate)),
)
```

| Delivery | Meaning |
|---|---|
| `check=1` | Complete once. A simultaneous stop remains visible in `phases.interrupted`. |
| `check=0` | Score survival once. A stop or deadline can still censor the attempt. |
| Omitted or missing check | No hazard sample. A forced stop before the check uses this path. |
| `cut=1` | Interrupt. A portless imposed stop supplies no independent likelihood. |
| `copy_of` with original event ID | Preserve lineage without another likelihood. A delayed echo cannot interrupt a later hold. |

An ending can drive a source-free component. On a scheduled two-rate pair,
setting the slow component's `infer="ending"` advances its parent exactly
once on each closure. Keep `infer=Rate(thickness)` for a parent independent
of option renewal. The actual primitive can differ from the continuing option.

### Nested clocks

`Component.under` declares an acyclic parent forest. `compose.merge` joins scoped clocks with at most one physical `action_port`. Use `GLUE` ports for links between levels and keep clock `DATA` ports external.

```python
from cffg.core import ClockSpec, Component, EndingOf, EventSource, Execution, TerminationGate, TickCursor

outer = Component("outer", gate=TerminationGate((("long", 9),)), infer=EndingOf("inner"))
inner = Component("inner", gate=TerminationGate((("short", 3),)), under="outer")
cut = EventSource("cut", kind="stop", targets=("inner",))
clock = ClockSpec((cut,), "motor", (outer, inner))
action = Execution(primitive=1, options={"outer": "long", "inner": "short"})
step = TickCursor().stage(clock, execution=action)
assert step.cursor.remaining_for("outer") == 8 and step.cursor.remaining_for("inner") == 2
```

| At the boundary | Effect |
|---|---|
| Stage | Validate all applied options and readings once. Each elapsed transition consumes one physical primitive. |
| Preempt | Stops, expiring or completing gates, and scheduled renewals mark descendants before settlement. |
| Settle | Close from leaves to roots. Observed completion beats interruption, which beats expiry. `dict(step.phases.endings)` contains fresh closures only. |
| Listen | A source-free `infer=EndingOf("inner")` wakes when that gate closes. No parent completion follows implicitly. Use a separate periodic sensor component for incoming readings. |
| Renew | Read commands from one frozen solve in parent-first order. Only a successful tick publishes the new state, learning and `dict(step.cursor.phase.intervals)`. |

Nesting, multiple gates, targeted stops and named listeners use clock v4, cursor v3 and boundary v2. Keyed executions also select cursor v3 and boundary v2 on an older declaration. Scalar executions on older declarations preserve clock v1–v3 and cursor v1–v2 bytes.

### Controls and transition credit

Bind `Component.option_port` to a categorical DATA input for the option actually applied, including the closing transition. Bind `start_port` to a binary DATA input for the first transition of each interval. Both are known on the left, before any measurement on the right. A transition mixture can use the start bit to select an identity during holds. The model supplies its own conditional tables.

On a keyed clock, each parameter owner accrues on inference, or on a new application when the owner has a start input. Publication follows `learn` independently. A missing reading, a source-only update and a replay earn no new transition count. A zero-time stop without model inputs can renew commands while preserving the previous transition parameters and carry. Legacy clocks retain the existing applied-control learning rule.

For eligible interior categorical transitions, one extra prediction with fresh readings withheld uses the same frozen parameters and applied controls. Compare each destination distribution conditional on source and control before and after the readings. For BP, mask structural zeros first and normalize the factor and destination message within each column. This cancels the source and selector log weights before a rare source can underflow. Only a changed column contributes its posterior joint mass, using the [existing precision test](../../src/cffg/kernels/changing_learning.py). This is filtered fractional-count credit through the current cutoff. No later reading retroactively revises it. The prediction is never published, and a failed prediction aborts the tick.

### Exact categorical carry

For a joint categorical coordinate use `engine.run_tick(..., carry_budget=limit)` on each advancing call. This explicitly requests [factored conditioning](arenas-and-hybrid.md) on the live parameters and DATA before committing any carry. A single `CarrySpec` may name several blocks encoded together on that coordinate. Distinct coupled marginal bindings require explicit `MEAN_FIELD` declarations and cannot request exact carry.

The same limit as `condition_discrete` bounds the separator. `step.separator` reports the conditional status, cost, ledger and marginals. Its normalized log masses become the next prior. Ordinary graph messages, output marginals, commands and learning keep their own solver and ledger. A refused carry leaves the original triple and receipts untouched, including for a retry with a larger budget.

Three fair bits can have all pairs independent while two jointly determine the third. The [parity test](../../tests/test_recursive_clocks.py) checks this across an identity transition. Grouping into one categorical edge costs the product of the block cardinalities. Prefer separate bindings for independent regions.

### Rolling a composed graph

A composed model can pass live preferences down through `GLUE` ports and send measurement likelihoods up the same links. Each level names a categorical `Component.command` edge. On renewal the decision uses that edge's posterior mode, after one shared solve. The model supplies prospective effects and preferences as ordinary factors.

```python
agent = RollingAgent.from_engine(engine, command="motor", learner=learner, n_iters=32)
proposal = agent.propose()
predicted = agent.forecast(proposal.action)
accepted = agent.observe(proposal.action, events=events)
agent.checkpoint(path)
```

| Call | Contract |
|---|---|
| `from_engine` | Own a single clocked graph. Select the physical command edge when multiple components issue commands. Pass a learner if the clock schedules parameters. |
| `propose` | Name a command per gate. The first proposal reads an initial solve without advancing the clock. Later proposals use the most recent issued commands. Holds use the applied option. |
| `forecast` | Return an uncommitted one-tick result without sensor readings. The caller may discard it. |
| `observe` | Supply the actual execution, including overrides. An unknown execution needs reconciliation before further proposals. |
| `run_tick` | Use explicit graph inputs even without a proposal. The native engine owns evidence, status, carry, learning and rollback. |
| `checkpoint` and `restore` | Save the solver state, cursor, learner, deferred credit, active intervals and outstanding proposal. Validate the configuration and numeric payload before replacement. |

The [executable examples](../../tests/test_recursive_clocks.py) use independent templates at three and four levels. [Timings](../../notes/benchmarks/schedules-and-colony.md#8-nested-controls) hold the local table width fixed. Paired windows retain their own command selection, including continuous plans, and `Hierarchy` remains the two-level D16 reference.

### Gaussian planning options

A `GaussianPlanSpec.options` table binds the active name to a plan DATA row.
At renewal the agent evaluates all names at the same boundary and stores the
chosen command and the evaluated scores. The next interval follows the applied
name. During it, `option_held` fixes the row and a fresh conditional solve
picks a new primitive. `held` still denotes reuse of the entire command.
Version 8 Gaussian checkpoints additionally validate a pending selection and
its scores against that interval. Plans without a table keep their earlier formats.

### Counter reference

| Term | Code today | What to count |
|---|---|---|
| Solver sweep | [`Engine.step(state)`](../../src/cffg/vm/engine.py) | One message update sweep on a bound problem. [`ScheduleProgram.step` and `iter_step`](../../src/cffg/vm/schedule_program.py) also denote sweeps. No elapsed world time. |
| Schedule step | [`ScheduleOverlay.select_step`](../../src/cffg/viz/overlay.py) | Zero-based group of message writes in a schedule. Several can belong to a sweep. |
| Solver phase | [`FailureDiagnostic.phase`](../../src/cffg/vm/runtime_types.py) | Stage of an attempted solve. Initialization and priming use iteration 0. Update attempts start at 1. |
| Solver budget | `Engine.run(n_iters=…, schedule=…)` | Iteration budget for a solve. A schedule here orders numerical work. Inspect termination status before using a result. |
| Decision point | [`RollingAgent.act()`](../../src/cffg/agents/_rolling.py), `Engine.plan` | Caller-defined opportunity to choose. `plan` reads out distributions and `act` selects a request. Replanning need not open a new decision point. |
| Scoring epoch | [`Engine.score_mu3_epochs`](../../src/cffg/vm/engine.py) | One independently refreshed particle solve. `burn_in` selects which scores to retain. |
| Planning epoch | `RollingAgent.planning_epoch` | Starts at 0. Fresh [`prepare_mu3`](../../src/cffg/agents/_agent_mu3.py) advances it before solving. Particle reuse leaves it alone. |
| Particle move | [`StaticParameterParticles(move_steps=…)`](../../src/cffg/kernels/static_parameter_particles.py) | MCMC moves within a particle update. Zero moves need not mean zero new observations. |
| Agent step | `RollingAgent.step(env_step)` | One convenience call runs `propose`, calls the environment once and commits through `observe`. It assumes the requested command ran. |
| Batch solve | [`Colony.run`](../../src/cffg/agents/colony.py) | Batched inference. `Colony` has no agent `step`. Members need not commit a tick when a batch runs. |
| Rolling tick | `RollingAgent.observe(action, observations=…)` → `tick` | One successful feedback commit with the **applied** action. Starts at 0. Even `observations={}` advances the count. A failed solve must not count. |
| Training tick | [`OnlineTrainingState.tick`](../../src/cffg/vm/training.py) | One consumed physical batch in `step_online`. Even a fully masked batch advances this clock. |
| Optimizer step | `OnlineTrainingState.step` | One applied Adam update. A fully masked batch leaves it unchanged. |
| Episode tick | `episode_tick`, `reset_episode()` | Committed ticks since reset. Reset returns this counter to zero while the lifetime `tick` continues. |
| Proposal tick | [`RollingDecision.tick`](../../src/cffg/agents/_rolling.py), [`PlannedAction.tick`](../../tools/axiom/axiom_models/axiom_agent.py) | Zero-based boundary of a proposal. `RollingAgent.observe(applied, …, tick=…)` or `AxiomAgent.observe_applied(plan, …)` commits the actual command. `RollingAgent.abandon()` and `AxiomAgent.abandon(plan)` cancel unexecuted commands without consuming a tick. |
| Forecast preview | `RollingAgent.from_bundles` → `RollingAgent.propose(preview)` | `preview_ports` name supplied forecast data. Plans with no preview ports may omit the argument. Preview data never enter the executed sample. |
| Child tick | `RollingAgent.observe` → `tick`, [`Hierarchy.step`](../../src/cffg/agents/hierarchy.py) → `child_ticks` | One accepted fast update. The D16 observer also offers `preview` without committing. |
| Hierarchy budget | `child_budget`, `parent_budget`, `coupled_budget` | Each gates one update. Zero exhausts the budget. A larger positive value cannot buy additional ticks. |
| Parent period | `spec.thickness`, `period_complete`, `parent_periods` | A fixed block of `thickness` fast ticks or a declared interval through its ending. Only a committed closing tick increments the count. |
| Period rollover | [`hierarchy_kernel.rollover`](../../src/cffg/agents/hierarchy_kernel.py) | On a committed closing tick, `HierarchyResult.joint` describes the just-completed period before rollover. `current_joint` and `period_prior` include the slow prediction for the next period. |
| Parameter rollover | [`Learnables.rollover`](../../src/cffg/vm/learn.py) | Retrieves the parameter for the next inference run. No slow transition occurs. |
| Fit phase | [`RSLDSFitPhase`](../../src/cffg/models/rslds_fit.py) | One hidden-state solve and possible parameter replacement within fitting. |
| Episode boundary | `RollingAgent.reset_episode()`, `Hierarchy.finish_episode()` | Both roll staged goal counts on a two-rate model. Its physical clock and joint continue. `close_episode()` closes goal records without resetting counters. |
| Goal window | [`Window`](../../src/cffg/goals/timing.py), `RollingAgent.from_templates(slow=…, goal_window=…)` | The former bounds goal evaluation over committed ticks. The latter configures a separate learned-goal planning problem. |
| Learning windows | `Learnables.for_windows` | Joins parameter owners across planning and perception. Shared mutable history belongs to perception. |
| Goal step | [`episode()`, `next_steps(n)`, `at_step(k)`](../../src/cffg/goals/timing.py) | One-based committed tick within the active window, including a tick with missing readings. First tick is 1 even when the lifetime count is high. |
| Goal deadline | `enter_and_hold(by_step=…, over=…)` | Enter by that goal step and remain through the window. This imposes no command duration. |

## 2. Forecasts and model indices

| Term | Code today | What to count |
|---|---|---|
| Rollout step | [`build_rollout(steps=…, past=…)`](../../src/cffg/models/rollout.py) | One transition slice indexed from 1. The first `past` slices model executed controls. `steps=4, past=1` leaves three future transitions. |
| Transition index | [`hmm_chain(n_steps=…)`](../../tools/benchmarks/scheduling.py) | This benchmark builds transitions and observations 1 through `n_steps` after the initial state. Four steps mean four transitions. |
| State index | [`lgssm(n_steps=…)`](../../src/cffg/models/kalman.py), [`rslds(n_steps=…)`](../../src/cffg/models/rslds.py) | Counts states starting with index 0. Four states have three intervening transitions. |
| Planning horizon | `RollingAgent` horizon, `forecast_cutoffs` | Future slices available to a plan. An incomplete goal forecast can end before its window closes. In `build_rollout` the port named `"horizon"` refers to the terminal edge. |
| Contingent depth | [`ContingentSearch.depth`](../../src/cffg/agents/contingent_search.py), [`build_contingent_rollout(depth=…)`](../../src/cffg/models/contingent.py) | Future readings before a final action. Depth `d` has `d+1` actions along a path. |

[`build_tmaze`](../../src/cffg/models/tmaze.py) and [`build_gridworld`](../../src/cffg/models/gridworld.py)
require keyword arguments. `steps` counts transitions in the window, including
the `past` observed transitions. `lgssm` requires `n_steps` by keyword and counts states.

Evaluating ten hypothetical paths, each with three future transitions, commits
zero transitions. For comparisons across durations, declare a common **elapsed**
horizon and how the final interval is cut.

## 3. Roadmap clocks

| Term | Ticket | What advances or ends |
|---|---|---|
| Logical tick | `cap-toqt` | Common integer coordinate for ordering model work. Specify phases, ties and the mapping to world time. Sharing this coordinate never forces all components to update. |
| Event order | `cap-toqt` | Sequence and phase distinguish deliveries even at equal world time. Simultaneous inputs may require one joint update. An arbitrary tie break must not create a causal edge. |
| World transition | `cap-ttwq`, `cwp-t43s` | One advance of modeled external dynamics in declared units. An event can span zero, one or many. |
| Capture time | `cap-toqt` | When the observation describes the world. This determines which state the likelihood touches. |
| Delivery time | `cwp-9w2u` | When a packet becomes available. A retry adds no observation. A delayed first delivery can require bounded replay. |
| Clock offset | `cap-ttwq` | Position of a due boundary within a repeating period. |
| Clock phase | `cap-ttwq` | Which work is due at this boundary, such as sensing, inference, renewal or learning. State the component and causal order. |
| Component period | `cap-ttwq`, `cap-a2pw` | Spacing of scheduled work in base ticks. State the offset separately. Solver iterations do not consume this interval. |
| Decision ordinal | `cap-toqt` | Index of an opportunity to choose. Multiple such opportunities may share world time. |
| Command renewal | `cap-ttwq` | Opportunity to replace a command. A held command still permits readings and interrupts. |
| Nested gate | `cff-i60c` | A held action whose ancestors can interrupt its subtree. |
| Subtree stop | `cff-i60c` | Cancel a named component and its descendants without cancelling its siblings or ancestors. |
| Contextual schedule | `cwp-xbdp` | An accepted result changes when a specified component phase is next due. The current solve keeps its schedule. |
| Command duration | [`TerminationGate`](../derivations/D26-action-intervals.md) · `cap-t93p` | Positive number `d` of transitions for an applied hold on `[t,t+d)`. Renewal is due at `t+d` unless interrupted. |
| Observed stop | `TerminationGate.observed`, `EventSource.kind` | A completion check or an interruption. Distinguish a new DATA sample, an intervention and a copied flag. |
| Inferred end | `cwp-7sud` | A posterior over when an option ended, including the possibility it continues. No command is retroactively changed. |
| Segment boundary | `cwp-wgcm` | An inferred start, interruption, return or end within a supplied process. Segments may overlap across processes. |
| Learning commit | `HierarchyResult.credit` · `cap-fffn` | Incorporation of evidence into owned statistics. An earlier prediction, repeated solve or retry contributes no new sample. |
| Restore time | `cwp-1kt5`, `cwp-la1v` | Distinguish the request boundary, the boundary at which state is available and wall time spent loading. A reload alone advances no model clock. |
| Replay window | `cwp-9w2u` | Retained interval within which late evidence can revise inference. The record of applied decisions stays fixed. |

### From ticket to code

| Ticket wording | Start with this code | Difference to preserve |
|---|---|---|
| Logical tick · `cap-toqt` | `TickCursor.tick`, `Engine.run_tick`, `RollingAgent.tick` | Proposal stamps name the left boundary. A committed transition advances the cursor once. |
| Nested clocks · `cff-i60c`, `cff-xwu0` | `Engine.run_tick`, `Component.under`, `Execution.options` | `RollingAgent.from_engine` owns the same transaction. `start_port` marks new applications and `option_port` carries applied choices. |
| Clock phase · `cap-ttwq` | `Rate.due`, `TickResult.phases`, `period_complete` | Sensing, inference, learning and renewal are independent. `ScheduleProgram` orders messages within solves. |
| Held action · `cap-t93p`, `cff-7i74` | `RollingAgent.observe` | A held command can span several feedback commits. A goal's `enter_and_hold` concerns satisfaction. |
| Decision horizon · `cap-t93p` | `build_rollout(steps=…, past=…)`, `ContingentSearch.depth` | Convert path lengths to elapsed units before comparing durations. |
| Delayed credit · `cap-fffn`, `cwp-9w2u` | `Hierarchy.parent_statistics` vs `Hierarchy.credit_totals`, [D16](../derivations/D16-two-timescale-filtering.md#4-bounded-conditional-statistics) | A rollover forecasts a transition. A later cue may revise the joint before a declared cutoff. A learner commits an earned statistic once. |
| Inferred end · `cwp-7sud`, `cwp-wgcm` | Compare `HierarchyResult.period_complete` and `RollingAgent.close_episode()` | Neither is a posterior over a segment boundary. There is no current generic segmentation call. |
| Next due time · `cwp-xbdp`, `cwp-la1v` | `RollingAgent.propose` versus `RollingAgent.observe` | A preview predicts a boundary. Only an accepted update can change future due times. Loading a region in `cwp-1kt5` creates no tick. |

## 4. Reading a trace

The [shared time exit](../../notes/benchmarks/schedules-and-colony.md#6-shared-time-exit)
compares a 24-tick commitment and interrupted commands across both rolling families.

| Event order | World time | What changed |
|---|---|---|
| 1 | 18 | A prompt arrives. The model can update beliefs and request input. |
| 2 | 18 | A selection changes the visible choices. A fresh reading is evidence at the same world time. |
| 3 | 18 | The same packet is delivered again. No second likelihood or learning credit. |
| 4 | 18 → 21 | A command runs through three transitions. There need only be one choice. |

A same-time input is a distinct event. Encoding it as a duration-zero hold
would violate `cap-t93p`. A solver can do more work while the world waits,
subject to any real deadline. In a live environment, record any progress
observed during that work.
