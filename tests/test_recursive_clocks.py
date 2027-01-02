"""Clocked decision trees built from independent binary transition templates."""

from dataclasses import replace
import json
from time import perf_counter

import jax
import numpy as np
import pytest
from scipy.special import digamma

from cffg import Engine, Learnables, RollingAgent, RunStatus
from cffg.core import (
    CarrySpec, ClockSpec, Component, EndingOf, EventSource, Execution, LearnableSpec,
    ModelError, PortRole, PortSpec, Rate, Template, TerminationGate, TickCursor,
    VariableSpec, validate,
)
from cffg.core.compose import bond, merge, scoped
from cffg.core.serialize import from_json, to_json
from cffg.vm.ticks import resume_learning
from test_clock import packet
from test_component_topology import channel
from test_multiparent_gaussian import factor


def _level(period, *, top, bottom, preference, accuracy, learn, publication):
    t, arrays = Template("level"), {}
    for v in ("input", "start", "decision", "application", "output"):
        t.variables[v] = VariableSpec(v, 2)
    if top:
        factor(t, arrays, "prior", "categorical", {"out": "input"}, statistic=preference)
        t.carries["context"] = CarrySpec("context", ("context",), "prior", "decision")
    else:
        t.ports["input"] = PortSpec("input", "input", PortRole.GLUE)
    for name in ("application", "start"):
        t.ports[name] = PortSpec(name, name, PortRole.DATA)

    # A new interval can change the context. A continuing interval keeps it.
    factor(t, arrays, "move", "transition_mixture",
           {"in": "input", "selector": "start", "out": "decision"},
           matrices=np.stack((np.eye(2), channel(2, .97))))
    if learn:
        t.learnables["dynamics"] = LearnableSpec(
            "dynamics", "dirichlet", ("move/matrices",), change_hazard=0.,
        )
    # An override reverses the downward preference while the upward likelihood
    # still goes through the *same* pair of conditionals.
    law = channel(2, accuracy if bottom else .96)
    factor(t, arrays, "emit", "transition_mixture",
           {"in": "decision", "selector": "application", "out": "output"},
           matrices=np.stack((law, law[::-1])))
    t.ports["output"] = PortSpec("output", "output", PortRole.DATA if bottom else PortRole.GLUE)
    components = [Component(
        "control", command="decision", start_port="start",
        option_port=None if bottom else "application",
        gate=TerminationGate((("first", period), ("second", period))),
        learn=Rate(publication) if learn else None, parameters=("dynamics",) if learn else (),
    )]
    sources = [EventSource("cut", kind="stop", targets=("control",))]
    if bottom:
        sources.append(EventSource("cue", "output"))
        components.append(Component("sensor", ("cue",), under="control"))
    t.clock = ClockSpec(sources, "application" if bottom else None, components)
    validate(t)
    return t, arrays


def hierarchy(depth=3, *, preference=(.6, .4), accuracy=.99, learn=True, publication=1):
    parts, arrays = [], {}
    for level in range(depth, 0, -1):
        t, a = _level(3**(level-1), top=level == depth, bottom=level == 1,
                      preference=preference, accuracy=accuracy, learn=learn, publication=publication)
        parts.append(scoped(t, f"L{level}"))
        arrays.update({f"L{level}/{k}": value for k, value in a.items()})

    graph = parts[0]
    for parent, part in zip(range(depth, 1, -1), parts[1:], strict=True):
        graph = merge(graph, part, "stack")
        bond(graph, f"L{parent}/output", f"L{parent-1}/input")
    components = []
    for c in graph.clock.components:
        if c.gate:
            i = int(c.name[1:].split("/")[0])
            c = replace(c, under=None if i == depth else f"L{i+1}/control",
                        infer=EndingOf(f"L{i-1}/control") if i > 1 else Rate())
        components.append(c)
    graph.clock = replace(graph.clock, components=components)
    validate(graph)
    return graph, arrays


def build(depth=3, *, schedule="auto", reserve=False, dtype=np.float64, **options):
    t, arrays = hierarchy(depth, **options)
    arrays = {k: v.astype(dtype) for k, v in arrays.items()}
    engine = Engine.from_template(t, arrays=arrays, schedule=schedule, reserve=reserve)
    priors = {k: arrays[k.split("/")[0]+"/move/matrices"]*100 for k in t.learnables}
    return engine, Learnables(engine, priors) if priors else None


def applied(depth=3, *, primitive=0, **choices):
    options = {f"L{i}/control": choices.get(f"L{i}", 0) for i in range(1, depth+1)}
    return Execution(primitive=primitive, options=options)


def totals(learner, depth=3):
    def delta(key):
        value = learner.params[key]["alpha"] - learner.initial_params[key]["alpha"]
        assert not np.any(value[0])
        return value[1].sum()
    return [delta(f"L{i}/dynamics") for i in range(depth, 0, -1)]


def test_control_bindings_are_scoped_categorical_and_disjoint_from_evidence():
    graph, _ = hierarchy()
    assert from_json(to_json(graph)).clock == graph.clock
    spec = graph.clock
    assert set(spec.ports) == graph.ports.keys()
    ex = applied(L2=1)
    first = TickCursor().stage(spec, execution=ex, events=[packet("L2/cut", 1, 1)])
    assert first.writes["L2/application"] == 1 and first.writes["L3/application"] == 0
    assert first.writes["L2/start"] == first.writes["L3/start"] == first.writes["L1/start"] == 1
    assert not first.phases.observed
    second = first.cursor.stage(spec, execution=applied())
    assert second.writes["L2/start"] == 1 and second.writes["L3/start"] == 0
    with pytest.raises(ValueError, match="gate"):
        Component("ungated", start_port="b")
    with pytest.raises(ValueError, match="writers"):
        replace(spec, action_port="L2/application")
    for key, text in [("L2/start", "binary DATA"), ("L2/application", "one state per action")]:
        invalid = replace(graph, variables={**graph.variables, key: VariableSpec(key, 3)})
        with pytest.raises(ModelError, match=text):
            validate(invalid)


def test_live_preferences_overrides_and_ancestor_preemption():
    for prior, expected in [((.6, .4), 0), ((.4, .6), 1)]:
        engine, _ = build(preference=prior, learn=False)
        start = engine.run_tick(engine.init_state(), TickCursor(), 24, elapsed=0)
        assert start.cursor.tick == 0 and not start.cursor.carries
        assert start.commands["L3/decision"] == expected
        # At initialization no option has been applied. Integrating over
        # two opposite channels makes both descendants genuinely undecided.
        prior = engine.marginals(start.state, edges=["L1/decision", "L2/decision"])
        for row in prior.values():
            np.testing.assert_allclose(row, .5)
        for overrides, expected_leaf in (({}, expected), (dict(L2=1), 1-expected),
                                         (dict(L3=1), 1-expected), (dict(L2=1, L3=1), expected)):
            tick = engine.run_tick(start.state, start.cursor, 24, execution=applied(**overrides))
            assert tick.commands["L1/decision"] == expected_leaf
            assert tick.commands["L2/decision"] == overrides.get("L2", 0)
            assert tick.commands["L3/decision"] == overrides.get("L3", 0)
            assert engine.boundary(tick).evidence.mask == (("L1/output", False),)
            released = engine.run_tick(start.state, start.cursor, 24, execution=applied(**overrides),
                                       events=[packet("L3/cut", 1, 1)])
            assert released.commands == {
                "L3/decision": expected,
                "L2/decision": expected ^ overrides.get("L3", 0),
                "L1/decision": expected_leaf,
            }

    engine, learner = build()
    start = engine.init_state()
    for cut, expected in (("L2", (2, 1)), ("L3", (3, 2, 1))):
        events = [packet("L1/cue", 1, 1), packet(f"{cut}/cut", 1, True)]
        tick = engine.run_tick(start, TickCursor(), 24, execution=applied(), events=events, learner=learner)
        assert tick.result.status == RunStatus.CONVERGED
        assert tick.phases.renew == tuple(f"L{i}/control" for i in expected)
        assert [a.disposition for _, a in tick.phases.endings] == ["interrupted"] * len(expected)
        assert tick.commands["L3/decision"] == (cut == "L3")
        assert tick.cursor.remaining_for("L3/control") == (0 if cut == "L3" else 8)
        assert tick.commands["L2/decision"] == tick.commands["L1/decision"] == 1
        np.testing.assert_allclose(totals(tick.learner), 1., atol=2e-6)
        retry = engine.run_tick(tick.state, tick.cursor, 24, execution=applied(),
                                events=events, learner=tick.learner)
        assert retry.learner is tick.learner and retry.result is None


def test_zero_time_preemption_keeps_the_previous_evidence_and_transition_version():
    engine, learner = build()
    moved = engine.run_tick(engine.init_state(), TickCursor(), 24, execution=applied(),
                            events=[packet("L1/cue", 1, 1)], learner=learner)
    assert moved.cursor.carries and moved.commands["L3/decision"] == 0
    cut = engine.run_tick(moved.state, moved.cursor, 24, elapsed=0, learner=moved.learner,
                          events=[packet("L3/cut", 1, True)])
    assert cut.result.status == RunStatus.CONVERGED
    assert cut.commands["L3/decision"] == 1
    assert cut.cursor.tick == moved.cursor.tick
    assert cut.cursor.carries == moved.cursor.carries
    np.testing.assert_array_equal(totals(cut.learner), totals(moved.learner))
    for a, b in zip(jax.tree.leaves(cut.state.params), jax.tree.leaves(moved.state.params), strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("cue,accuracy", [(None, .99), (1, .5)])
def test_predictions_and_flat_destination_likelihood_earn_no_transition_credit(cue, accuracy):
    engine, initial = build(accuracy=accuracy)
    state, cursor, learner = engine.init_state(), TickCursor(), initial
    for i in range(1, 5):
        events = () if cue is None else [packet("L1/cue", i, cue)]
        tick = engine.run_tick(state, cursor, 24, events=events, execution=applied(), learner=learner)
        assert tick.result.status == RunStatus.CONVERGED
        state, cursor, learner = tick.state, tick.cursor, tick.learner
        np.testing.assert_array_equal(totals(learner), 0.)
    np.testing.assert_array_equal(totals(initial), 0.)


def test_new_source_information_alone_does_not_train_its_destination():
    from cffg.core import observe_interior

    template, arrays = hierarchy()
    template, label = observe_interior(template, "L3/input")
    spec = template.clock
    template.clock = replace(spec, sources=(*spec.sources, EventSource("origin", label)),
                             components=(*spec.components, Component("origin", ("origin",))))
    engine = Engine.from_template(template, arrays=arrays)
    learner = Learnables(engine, {k: arrays[k.split("/")[0]+"/move/matrices"]*100
                                  for k in template.learnables})
    step = engine.run_tick(engine.init_state(), TickCursor(), 32, execution=applied(),
                           events=[packet("origin", 1, 1)], learner=learner)
    assert step.result.status == RunStatus.CONVERGED
    assert engine.marginals(step.state)["L3/decision"][1] > .95
    np.testing.assert_array_equal(totals(step.learner), 0.)


def enumerate_step(prior, alpha, starts, actions, reading):
    """Enumerate every assignment of the unrolled conditional path for one tick."""
    depth = len(alpha)
    bits = np.indices((2,) * (2*depth+1)).reshape(2*depth+1, -1)
    weights = np.asarray(prior)[bits[0]].copy()
    for index, (counts, start, action) in enumerate(zip(alpha, starts, actions, strict=True)):
        source, decision, output = bits[2*index:2*index+3]
        # For a hold, the allowed destination is a singleton.
        law = (np.exp(digamma(counts) - digamma(counts.sum(axis=0))) if start else np.eye(2))
        weights *= law[decision, source]
        accuracy = .99 if index == depth-1 else .96
        weights *= np.where(output == (decision ^ action), accuracy, 1-accuracy)
    if reading is not None:
        weights *= bits[-1] == reading
    evidence = weights.sum()
    weights /= evidence
    joints = [np.bincount(2*bits[i+1]+bits[i], weights, minlength=4).reshape(2, 2)
              for i in range(0, 2*depth, 2)]
    return -np.log(evidence), joints


@pytest.mark.parametrize("x64,schedule", [(True, "auto"), (False, "flood")])
def test_nine_three_one_against_enumerated_joints_and_frozen_transition_versions(x64, schedule):
    with jax.enable_x64(x64):
        dtype = np.float64 if x64 else np.float32
        engine, learner = build(schedule=schedule, dtype=dtype)
        state, cursor = engine.init_state(), TickCursor()
        prior = np.array([.6, .4])
        alpha = [100*channel(2, .97) for _ in range(3)]
        names = ("L3", "L2", "L1")
        atol = 512*np.finfo(dtype).eps
        for i in range(9):
            starts = [i % k == 0 for k in (9, 3, 1)]
            actions = (0, i//3 % 2, i % 2)
            ex = applied(primitive=actions[-1], L1=actions[-1], L2=actions[1])
            value = (i//3 + i + 1) % 2
            energy, joints = enumerate_step(prior, alpha, starts, actions, value)
            tick = engine.run_tick(state, cursor, 40, learner=learner, execution=ex,
                                   events=[packet("L1/cue", i+1, value)], tol=atol/8)
            tick.result.require_converged()
            assert tick.result.free_energies[-1] == pytest.approx(energy, abs=atol)
            assert engine.boundary(tick).evidence.total == pytest.approx(energy, abs=atol)
            marginals = engine.marginals(tick.state)
            for j, (name, joint) in enumerate(zip(names, joints, strict=True)):
                np.testing.assert_allclose(marginals[f"{name}/decision"], joint.sum(axis=1), atol=atol)
                if starts[j]:
                    alpha[j] += joint
                actual = tick.learner.params[f"{name}/dynamics"]["alpha"][1]
                np.testing.assert_allclose(actual, alpha[j], atol=atol)
            state, cursor, learner = tick.state, tick.cursor, tick.learner
            prior = joints[0].sum(axis=1)
            np.testing.assert_allclose(np.exp(cursor.carries[0][-1]), prior, atol=atol)
        np.testing.assert_allclose(totals(learner), [1., 3., 9.], atol=atol)


def test_prequential_predictions_see_controls_before_current_likelihoods():
    from cffg.agents.structure_scoring import Candidate
    from test_prequential import BIT, score

    t, arrays = hierarchy()
    t.clock = replace(t.clock, sources=tuple(s for s in t.clock.sources if s.port))
    priors = {k: arrays[k.split("/")[0]+"/move/matrices"]*100 for k in t.learnables}
    candidate = Candidate("stack", t, arrays, priors, {"L1/output": BIT})
    steps = [dict(events=[packet("L1/cue", i, 1)], execution=applied(L2=1)) for i in (1, 2)]
    run = score(candidate, steps, t.clock, grouped=False, adapt=True)
    assert run.status == "converged", run.error
    one = score(candidate, steps[:1], t.clock, grouped=False, adapt=True)
    assert one.terms[0] == run.terms[0]
    rest = score(candidate, steps[1:], t.clock, grouped=False, adapt=True, resume={"stack": one.checkpoint})
    assert rest.checkpoint == run.checkpoint
    assert rest.terms == run.terms[1:]
    other = score(candidate, [dict(steps[0], execution=applied())], t.clock, grouped=False, adapt=True)
    assert one.terms[0].nll < other.terms[0].nll


def parity_graph():
    from cffg.core.equality_tree import plan_equality_tree

    graph, arrays = Template("three bits"), {}
    for name in ("old", "next", "copyA", "copyM", "copyB"):
        graph.variables[name] = VariableSpec(name, 8)
    graph.variables["op"] = VariableSpec("op", 2)
    graph.ports["op"] = PortSpec("op", "op", PortRole.DATA)
    initial, change = np.zeros(8), np.zeros((8, 8))
    for a, middle, low in np.ndindex(2, 2, 2):
        index = 4*a + 2*middle + low
        if middle == low:
            initial[index] = .25
        change[4*a + 2*(a ^ middle) + low, index] = 1.
    factor(graph, arrays, "initial", "categorical", {"out": "old"}, statistic=initial)
    factor(graph, arrays, "update", "transition_mixture",
           {"in": "old", "selector": "op", "out": "next"}, matrices=np.stack((change, np.eye(8))))
    graph.carries["bits"] = CarrySpec("bits", ("A", "M", "B"), "initial", "next")
    plan_equality_tree("next", ["copyA", "copyM", "copyB"], "fork").install(
        graph.variables, graph.factors, graph.variables["next"])
    for bit, name in enumerate("BMA"):
        graph.variables[name] = VariableSpec(name, 2)
        graph.ports[name] = PortSpec(name, name, PortRole.DATA)
        factor(graph, arrays, "read" + name, "matrix_cat", {"in": "copy"+name, "out": name},
               matrix=np.eye(2)[:, (np.arange(8) >> bit) & 1])
    graph.clock = ClockSpec(tuple(EventSource(k, k) for k in "AMB"), "op")
    return graph, arrays


@pytest.mark.parametrize("x64,reserve", [(False, True), (True, False)])
def test_exact_parity_carry_survives_restore_and_refuses_undersized_tables(x64, reserve):
    with jax.enable_x64(x64):
        graph, arrays = parity_graph()
        engine = Engine.from_template(graph, arrays=arrays, reserve=reserve)
        state, cursor = engine.init_state(), TickCursor()
        ex = Execution(0, 0)
        # First advance from (A, B, B) to (A, A xor B, B).
        size = engine.separator_cost().peak_cells
        first = engine.run_tick(state, cursor, 24, execution=ex, carry_budget=size)
        first.result.require_converged()
        assert first.separator.cost.local_solves == 0
        assert first.separator.free_energy == pytest.approx(0, abs=1.e-6)
        belief = np.exp(first.cursor.carries[0][-1]).reshape(2, 2, 2)
        for axis in range(3):
            np.testing.assert_allclose(belief.sum(axis=axis), .25)
        for a, m, b in np.ndindex(2, 2, 2):
            assert belief[a, m, b] == pytest.approx(.25 if m == a ^ b else 0.)
        joint = first.separator.joint_query(("A", "M", "B"), budget=size)
        np.testing.assert_allclose(joint.probabilities, belief)

        record = first.cursor.checkpoint(graph.clock)
        saved = TickCursor.restore(graph.clock, json.loads(json.dumps(record)))
        assert saved == first.cursor
        identity = Execution(1, 1)
        for m, b in np.ndindex(2, 2):
            events = [packet("M", 2, m), packet("B", 2, b)]
            # The second transition is identity. No new XOR is available.
            refused = engine.run_tick(first.state, saved, 24, execution=identity, events=events,
                                      carry_budget=size-1)
            assert refused.result.status == refused.separator.status == RunStatus.BUDGET_EXHAUSTED
            assert refused.result.iterations == 0 and refused.result.failure.phase == "carry"
            assert refused.cursor is saved and refused.state is first.state and not refused.events
            recovered = engine.run_tick(first.state, saved, 24, execution=identity, events=events,
                                        carry_budget=size)
            recovered.result.require_converged()
            answer = np.eye(2)[m ^ b]
            np.testing.assert_array_equal(engine.marginals(recovered.state)["A"], answer)
            np.testing.assert_array_equal(recovered.separator.discrete_marginals["A"], answer)
            assert recovered.separator.free_energy == pytest.approx(np.log(4), abs=1.e-6)
            retry = engine.run_tick(recovered.state, recovered.cursor, 24, execution=identity,
                                    events=events, carry_budget=0)
            assert retry.cursor is recovered.cursor and retry.result is retry.separator is None

        # A product of any pair and the remaining marginal erases the bit.
        binding = saved.carries[0]
        flat = tuple(np.full(8, -np.log(8), dtype=binding[3]).tolist())
        lost = replace(saved, carries=((*binding[:-1], flat),))
        control = engine.run_tick(first.state, lost, 24, execution=identity, events=events,
                                  carry_budget=size)
        np.testing.assert_allclose(control.separator.discrete_marginals["A"], .5)
        for invalid in (0., -1.e30):
            fake = replace(saved, carries=((*binding[:-1], (invalid,)*8),))
            with pytest.raises(ValueError, match="categorical boundary|finite normalizer"):
                engine.run_tick(first.state, fake, 24, execution=identity, events=events, carry_budget=size)
        assert first.cursor.checkpoint(graph.clock) == record


def test_exact_carry_preserves_an_underflowed_log_tail_until_late_evidence():
    from test_carry import region
    from cffg.core import BlobRef

    graph, arrays = region()
    graph.clock = ClockSpec((EventSource("s", "read"),))
    graph.blobs["observation"] = BlobRef("observation", "observation.npy")
    graph.factors["read"].param_blobs["matrix"] = "observation"
    arrays["observation"] = np.array([[1., 1.e-10], [0., 1.]])
    with jax.enable_x64(False):
        engine = Engine.from_template(graph, arrays=arrays)
        state, cursor = engine.init_state(), TickCursor()
        for i in range(1, 36):
            step = engine.run_tick(state, cursor, 8, events=[packet("s", i, 0)], carry_budget=4)
            step.result.require_converged()
            state, cursor = step.state, step.cursor
        assert step.separator.discrete_marginals["u"][1] == 0
        assert cursor.carries[0][-1][1] == pytest.approx(35*np.log(1.e-10), rel=2.e-6)
        proof = engine.run_tick(state, cursor, 8, events=[packet("s", 36, 1)], carry_budget=4)
        np.testing.assert_array_equal(proof.separator.discrete_marginals["u"], [0, 1])
        np.testing.assert_array_equal(engine.marginals(proof.result.require_converged())["u"], [0, 1])


@pytest.mark.parametrize("x64,steps", [(False, 5), (True, 35)])
@pytest.mark.parametrize("mixture,hazard", [
    (False, None), (True, None), (False, 0.), (True, 0.), (False, .1)
])
def test_transition_credit_preserves_underflowed_source_conditionals(x64, steps, mixture, hazard):
    from cffg.core import observe_interior

    t, arrays = Template("tail"), {}
    for v in ("x", "u", "y"):
        t.variables[v] = VariableSpec(v, 2)
    factor(t, arrays, "prior", "categorical", {"out": "x"}, statistic=[.5, .5])
    law = np.array([[1 - 1e-6, .2], [1e-6, .8]])
    if mixture:
        t.variables["act"] = VariableSpec("act", 2)
        t.ports["action"] = PortSpec("action", "act", PortRole.DATA)
        factor(t, arrays, "move", "transition_mixture", {"in": "x", "selector": "act", "out": "u"},
               matrices=np.stack((law, law[::-1])))
    else:
        factor(t, arrays, "move", "matrix_cat", {"in": "x", "out": "u"}, matrix=law)
    factor(t, arrays, "emit", "matrix_cat", {"in": "u", "out": "y"},
           matrix=[[1., 1e-10], [0., 1 - 1e-10]])
    t.ports["read"] = PortSpec("read", "y", PortRole.DATA)
    t.carries["next"] = CarrySpec("next", ("state",), "prior", "u")
    key = "move/matrices" if mixture else "move/matrix"
    t.learnables["dyn"] = LearnableSpec("dyn", "dirichlet", (key,), change_hazard=hazard)
    t, tap = observe_interior(t, "x")
    t.clock = ClockSpec((EventSource("source", tap), EventSource("dest", "read")),
                        "action" if mixture else None,
                        (Component("owner", ("dest", "source"), learn=Rate(), parameters=("dyn",),
                                   under="gate"), Component("gate", gate=TerminationGate((("go", 1),)))))
    with jax.enable_x64(x64):
        engine = Engine.from_template(t, arrays=arrays, schedule="auto" if mixture else "flood")
        learner = Learnables(engine, {"dyn": arrays[key]})
        state, cursor = engine.init_state(), TickCursor()

        def advance(source, i, value):
            step = engine.run_tick(state, cursor, 32, events=[packet(source, i, value)],
                                   execution=Execution(primitive=0, options={"gate": 0}), learner=learner)
            step.result.require_converged()
            return step

        for i in range(1, steps + 1):
            step = advance("dest", i, 0)
            state, cursor, learner = step.state, step.cursor, step.learner
        tail = cursor.carries[0][-1][1]
        assert np.isfinite(tail) and np.exp(state.messages.dtype.type(tail)) == 0.
        before = learner.predicted_transition_counts("dyn")
        revived = advance("dest", steps + 1, 1)
        expected = before.copy()
        if hazard:
            from test_transition_change_derivation import update
            carry = learner.params["dyn"]["alpha"][:, 1]
            expected[:, 1] = update(law[:, 1], carry, [0., 1.], hazard)
        else:
            expected.reshape(-1, 2, 2)[0, 1, 1] += 1
        np.testing.assert_allclose(revived.learner.params["dyn"]["alpha"], expected, atol=1e-6)
        upstream = advance("source", steps + 1, 1)
        np.testing.assert_array_equal(upstream.learner.params["dyn"]["alpha"], before)


def _controller(engine, learner, **options):
    return RollingAgent.from_engine(engine, command="L1/decision", learner=learner, n_iters=32, **options)


def _bits(step):
    from cffg.kernels.neural_artifacts import array_digest

    arrays = {str(i): v for i, v in enumerate(jax.tree_util.tree_leaves(step.state))}
    if step.learner is not None:
        arrays.update(step.learner.state_dict())
    return (array_digest(arrays), step.cursor, step.phases, step.events, step.result.free_energies)


@pytest.mark.parametrize("x64,reserve", [(True, False), (False, True)])
def test_thin_agent_and_engine_replay_pending_options_and_unpublished_credit(tmp_path, x64, reserve):
    with jax.enable_x64(x64):
        dtype = np.float64 if x64 else np.float32
        engine, original = build(dtype=dtype, publication=3, reserve=reserve)
        state, cursor, learner = engine.init_state(), TickCursor(), original
        agent = _controller(engine, learner)
        manifest = tmp_path/"hold.npz"
        totals_due = np.zeros(3)
        for i in range(1, 13):
            start = agent.boundary()
            proposal = agent.propose(expected=start)
            ex = proposal.action
            assert isinstance(ex, Execution) and agent.act() == ex
            assert proposal.command == ex.primitive == dict(ex.options)["L1/control"]
            assert agent.tick == i-1
            if i == 1:
                with pytest.raises(ValueError, match="stale"):
                    agent.observe(ex, events=[], expected=start)
                before = agent.boundary()
                possible = agent.forecast(ex, expected=before)
                assert possible.cursor.tick == 1 and agent.boundary() == before
                np.testing.assert_array_equal(totals(possible.learner), 0.)
            if i == 3:
                # Two transitions are complete. Slow and middle holds, pending
                # counts and a fresh proposal all have to survive the restart.
                assert cursor.phase.deferred
                assert cursor.remaining_for("L2/control") == 1
                assert cursor.remaining_for("L3/control") == 7
                agent.checkpoint(manifest)
                fresh_engine, fresh_priors = build(dtype=dtype, publication=3, reserve=reserve)
                resumed = _controller(fresh_engine, fresh_priors)
                resumed.restore(manifest)
                assert resumed.boundary() == agent.boundary()
                assert resumed.propose() == proposal
                assert resumed.cursor == cursor
            events = [packet("L1/cue", i, int(i % 3 == 1))]
            if i == 5:
                events.append(packet("L2/cut", i, True))
            if i == 7:
                events.append(packet("L3/cut", i, True))
            if i == 8:
                ex = applied(primitive=1, L3=1, L2=1)
            totals_due += [cursor.can_renew(engine.arena.clock, f"L{j}/control") for j in (3, 2, 1)]
            direct = engine.run_tick(state, cursor, 32, learner=learner, execution=ex, events=events)
            direct.result.require_converged()
            observed = agent.observe(ex, events=events)
            assert _bits(observed) == _bits(direct)
            assert agent.boundary().evidence == engine.boundary(direct).evidence
            if i >= 3:
                assert resumed.propose() == proposal
                restored = resumed.observe(ex, events=events)
                assert _bits(restored) == _bits(direct)
                assert resumed.boundary() == agent.boundary()
            if i in (5, 7):
                assert direct.phases.renew == (("L2/control", "L1/control") if i == 5 else
                                               ("L3/control", "L2/control", "L1/control"))
            state, cursor, learner = direct.state, direct.cursor, direct.learner
            np.testing.assert_allclose(totals(resume_learning(learner, cursor)), totals_due, atol=1.e-4)
            if i % 3 == 0:
                np.testing.assert_allclose(totals(learner), totals_due, atol=1.e-4)
                assert not cursor.phase.deferred
            if i == 2:
                new = agent.propose()
                token = agent.boundary()
                retry = agent.observe(ex, events=events)
                assert retry.cursor is agent.cursor and retry.result is None
                assert agent.propose() == new and agent.boundary() == token
        np.testing.assert_array_equal(totals(original), 0.)


def test_incompatible_or_corrupt_graph_checkpoint_rolls_back_and_failure_keeps_receipts(tmp_path):
    from cffg.vm.runtime_types import InferenceError

    e, learner = build()
    agent = _controller(e, learner)
    path = tmp_path/"clock.npz"
    agent.observe(applied(), events=[packet("L1/cue", 1, 1)])
    agent.checkpoint(path)
    variant = _controller(*build(preference=(.4, .6)))
    token = variant.boundary()
    with pytest.raises(ValueError, match="incompatible"):
        variant.restore(path)
    assert variant.boundary() == token
    before = agent.boundary()
    with np.load(path, allow_pickle=False) as saved:
        contents = dict(saved)
    contents["state:0"] = np.zeros_like(contents["state:0"])
    np.savez(path, **contents)
    with pytest.raises(ValueError, match="checkpoint"):
        agent.restore(path)
    assert agent.boundary() == before
    failed = RollingAgent.from_engine(e, command="L1/decision", learner=learner, n_iters=0)
    with pytest.raises(InferenceError):
        failed.observe(applied(), events=[packet("L1/cue", 1, 1)])
    assert failed.tick == 0 and failed.cursor == TickCursor()
    np.testing.assert_array_equal(totals(failed.learnables), 0.)


def test_graph_window_exact_parity_and_rollback(tmp_path):
    graph, arrays = parity_graph()
    engine = Engine.from_template(graph, arrays=arrays)
    cost = engine.separator_cost()
    refused = RollingAgent.from_engine(engine, carry_budget=cost.peak_cells-1)
    original = refused.boundary()
    stop = refused.run_tick(execution=Execution(0, 0))
    assert stop.result.status == RunStatus.BUDGET_EXHAUSTED and refused.boundary() == original
    agent = RollingAgent.from_engine(engine, carry_budget=cost.peak_cells)
    first = agent.observe(Execution(0, 0), events=())
    assert first.separator is not None
    saved = tmp_path/"joint"
    agent.checkpoint(saved)
    copy = RollingAgent.from_engine(engine, carry_budget=cost.peak_cells)
    copy.restore(saved)
    cue = [packet("M", 2, 0), packet("B", 2, 1)]
    second = copy.observe(Execution(1, 1), events=cue)
    assert _bits(second) == _bits(agent.observe(Execution(1, 1), events=cue))
    np.testing.assert_array_equal(second.separator.discrete_marginals["A"], [0, 1])
    assert copy.cursor.tick == 2


def test_a_prospective_goal_can_change_all_three_commands_without_training():
    from cffg.core import fan_out

    # A separate future effect and terminal preference. Only the real sensor
    # is allowed to provide credit on the realized transition.
    graph, arrays = hierarchy()
    graph, (tap,) = fan_out(graph, "L1/decision", 1)
    effect = Template("future", variables={k: VariableSpec(k, 2) for k in ("action", "outcome")})
    effect.ports["action"] = PortSpec("action", "action", PortRole.GLUE)
    factor(effect, arrays, "predict", "matrix_cat", {"in": "action", "out": "outcome"},
           matrix=channel(2, .99))
    factor(effect, arrays, "goal", "categorical", {"out": "outcome"}, statistic=[.5, .5])
    model = bond(merge(graph, effect, "plan"), tap, "action")
    energies = []
    for wanted in (0, 1):
        arrays["goal/statistic"] = channel(2, .99)[wanted]
        engine = Engine.from_template(model, arrays=arrays)
        initial = Learnables(engine, {k: arrays[k.split("/")[0]+"/move/matrices"]*100
                                       for k in model.learnables})
        agent = _controller(engine, initial)
        step = agent.observe(applied(), events=[packet("L3/cut", 1, 1)])
        assert set(step.commands.values()) == {wanted}
        assert set(dict(agent.propose().action.options).values()) == {wanted}
        np.testing.assert_array_equal(totals(step.learner), 0)
        prediction = agent.forecast(agent.propose().action)
        np.testing.assert_array_equal(totals(prediction.learner), 0)
        assert agent.tick == 1
        energies.append(step.result.free_energies[-1])
    assert energies[0] < energies[1]


def test_active_plate_copies_match_untiled_and_colony_with_reserved_capacity():
    from cffg import Colony
    from cffg.core import PlateSpec

    template, arrays = hierarchy(learn=False)
    clock = template.clock
    copies = []
    for i in range(3):
        spec = clock.scoped(lambda name: f"bank/{i}/{name}")
        if i:
            # The other replicas receive their own actual options. There is
            # only one physical primitive writer across the whole template.
            parts = tuple(replace(c, option_port=spec.action_port)
                          if c.name.endswith("L1/control") else c for c in spec.components)
            spec = replace(spec, action_port=None, components=parts)
        copies.append(spec)
    joined = copies[0].merged(copies[1]).merged(copies[2])
    plated = Template("bank", clock=joined, plates={"bank": PlateSpec(replace(template, clock=None), (3,))})
    graph = Engine.from_template(plated, arrays=arrays, reserve=True)
    plain = Engine.from_template(template, arrays=arrays)
    assert graph.arena.reserved_layout and graph.separator_cost().peak_cells == 8
    execution = Execution(primitive=0, options={k: 0 for k, _ in joined.gates})
    inputs = [packet(f"bank/{i}/L1/cue", 1, i % 2) for i in range(3)]
    inputs.append(packet("bank/2/L2/cut", 1, 1))
    step = graph.run_tick(graph.init_state(), TickCursor(), 24, events=inputs, execution=execution,
                          carry_budget=8)
    step.result.require_converged()
    assert len(step.cursor.carries) == 3
    assert step.cursor.remaining_for("bank/1/L2/control") == 2
    assert step.cursor.remaining_for("bank/2/L2/control") == 0
    colony = Colony(reserve=True)
    ids = []
    marginal = graph.marginals(step.state)
    for i in range(3):
        observed = [packet("L1/cue", 1, i % 2)]
        target = plain.run_tick(plain.init_state(), TickCursor(), 24, events=observed,
                                execution=applied(), carry_budget=8)
        for key in ("L1/decision", "L2/decision", "L3/decision"):
            val = plain.marginals(target.state)[key]
            np.testing.assert_allclose(marginal[f"bank/{i}/{key}"], val)
            np.testing.assert_allclose(step.separator.discrete_marginals[f"bank/{i}/{key}"], val)
        writes = TickCursor().stage(clock, observed, execution=applied()).writes
        ids.append(colony.spawn(template, arrays, observations=writes))
    results = colony.run(24)
    for i, key in enumerate(ids):
        results[key].require_converged()
        np.testing.assert_allclose(colony.marginals(key)["L3/decision"], marginal[f"bank/{i}/L3/decision"])


def measure(depth, steps):
    start = perf_counter()
    engine, learner = build(depth)
    built = perf_counter()
    state, cursor = engine.init_state(), TickCursor()
    inputs = applied(depth)
    for i in range(1, steps+1):
        cue = packet("L1/cue", i, i % 2)
        step = engine.run_tick(state, cursor, 24, events=[cue], execution=inputs, learner=learner)
        state = step.result.require_converged()
        cursor, learner = step.cursor, step.learner
        if i == 1:
            jax.block_until_ready(state)
            first = perf_counter()
    jax.block_until_ready(state)
    end = perf_counter()
    expected = [1+(steps-1)//3**i for i in reversed(range(depth))]
    np.testing.assert_allclose(totals(learner, depth), expected, atol=1.e-4)
    assert cursor.tick == steps and len(cursor.phase.intervals) == depth
    cost = engine.separator_cost()
    return cost.max_clique, cost.peak_cells, built-start, first-built, (end-first)/(steps-1)


def test_depth_four_has_the_same_separator_width_over_ninety_ticks():
    for depth in (3, 4):
        width, cells, build_time, first, warm = measure(depth, 90)
        assert width == 3 and cells == 8
        print(f"{depth} levels. Build {build_time:.4f}s, first {first:.4f}s, warm {warm:.5f}s")
