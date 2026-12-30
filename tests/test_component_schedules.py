"""Co-fired phases share one solver ledger and one statistical owner."""

from dataclasses import replace
import json
import time

import jax
import numpy as np
import pytest
from test_clock import packet
from test_constraint_data import constraint_model
from test_goal_rolling import _windows

from cffg import Engine, Learnables, RunStatus, compile_template, load_bundle, save_bundle
from cffg.core import ClockSpec, Component, EventSource, Execution, ModelError, Rate, TickCursor, validate
from cffg.core.compose import scoped
from cffg.core.serialize import from_json, structure_hash, to_json


def clock(*, learn=False, reverse=False):
    parts = [
        Component("fast", ("a",), outputs=("z",), mode="absent"),
        Component("control", renew=Rate(2, 1), command="z", after=("fast",)),
        Component("aux", ("b",), sense=Rate(2, 1), infer=Rate(2), outputs=("y1",), mode="held"),
        Component("observer", ("c",), infer=Rate(2), outputs=("y2",), after=("fast",)),
    ]
    if learn:
        parts.append(Component("estimator", learn=Rate(2), parameters=("A", "B")))
    return ClockSpec((EventSource("a", "actual0"), EventSource("b", "actual1"),
                      EventSource("c", "actual2"), EventSource("duplicate", copy_of="a"),
                      EventSource("abort", kind="stop")), "applied",
                     tuple(reversed(parts)) if reverse else parts)


def graph(*, learn=False, reverse=False, dtype=np.float64):
    t, points = _windows(n=3, learn=("A", "B") if learn else (), dtype=dtype)(past=1, steps=1)
    return replace(t, clock=clock(learn=learn, reverse=reverse)), points


def test_phase_identity_order_scoping_and_rejections(tmp_path):
    t, arrays = graph()
    reverse, _ = graph(reverse=True)
    assert structure_hash(t) == structure_hash(reverse) == structure_hash(from_json(to_json(t)))
    path = tmp_path / "f.cffgz"
    save_bundle(path, t, arrays)
    assert load_bundle(path).template.clock == t.clock
    namespaced = scoped(t, "one")
    validate(namespaced)
    assert "one/z" in {c.command for c in namespaced.clock.components}
    with pytest.raises(ValueError, match="cycle"):
        ClockSpec(components=(Component("x", after=("y",)), Component("y", after=("x",))))
    with pytest.raises(ValueError, match="writers"):
        ClockSpec(components=tuple(Component(n, command="z", renew=Rate()) for n in "xy"))
    with pytest.raises(ValueError, match="owner"):
        replace(t.clock, components=(Component("none"),))
    with pytest.raises(ModelError, match="categorical"):
        validate(replace(t, clock=ClockSpec(components=(Component("read", outputs=("wrong",)),))))
    for args in [(0,), (-1,), (2, 2), (1.5,), (1, True), (2**63,)]:
        with pytest.raises(ValueError):
            Rate(*args)


def ledger(engine, state):
    return {(entry.owner_kind, entry.owner_name): entry.total
            for entry in engine.fe_breakdown(state).entries}


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize("schedule", ["auto", "flood"])
def test_native_joint_phases_match_explicit_unrolling_and_preemption(x64, schedule):
    with jax.enable_x64(x64):
        t, arrays = graph(dtype=np.float64 if x64 else np.float32)
        e = Engine(compile_template(t, arrays=arrays), schedule=schedule)
        ref = Engine(compile_template(replace(t, clock=None), arrays=arrays), schedule=schedule)
        actual, reference, cursor = e.init_state(), ref.init_state(), TickCursor()
        expected_command = None
        observations = {"actual1": None, "actual2": None}
        for tick, a in enumerate([1, 0, 0, 1, 0, 1], 1):
            action = tick % 2
            events = [packet("a", tick, a)]
            if tick == 1:
                events.extend([packet("b", tick, 0), packet("c", tick, 1)])
            if tick == 4:
                events.append(packet("abort", tick, True))
            if tick == 2:
                observations.update(actual1=0, actual2=1)
            if tick == 4:
                observations.update(actual2=None)
            observations.update(actual0=a, applied=action)
            expected = ref.run(ref.bind_data(reference, observations), 30, tol=1e-6)
            reference = expected.require_converged()
            command = Execution(action, action)
            outcome = e.run_tick(actual, cursor, 30, events=events[::-1], execution=command)
            actual, cursor = outcome.state, outcome.cursor
            assert outcome.result.status is RunStatus.CONVERGED
            assert outcome.phases.interrupted == (tick == 4)
            assert set(outcome.outputs) == ({"z"} if tick % 2 else {"z", "y1", "y2"})
            q = ref.marginals(reference)["z"]
            if tick % 2 or tick == 4:
                expected_command = int(q.argmax())
            assert outcome.commands == {"z": expected_command}
            np.testing.assert_allclose(outcome.outputs["z"], q, atol=8 * np.finfo(q.dtype).eps)
            assert ledger(e, actual) == pytest.approx(ledger(ref, reference))
            retry = e.run_tick(actual, cursor, 30, execution=command, events=events)
            assert retry.cursor is cursor and retry.state is actual and not retry.phases.infer
            cursor = TickCursor.restore(t.clock, json.loads(json.dumps(cursor.checkpoint(t.clock))))
            if tick == 1:
                assert set(dict(cursor.phase.buffered)) == {"b", "c"}
            if tick == 2:
                assert not cursor.phase.buffered
            if tick == 3:
                with pytest.raises(ValueError, match="off-phase"):
                    e.run_tick(actual, cursor, 1, execution=command, events=[packet("b", 4, 1)], elapsed=1)


def test_idle_and_buffered_phases_use_no_solve_until_due():
    t, arrays = constraint_model("table", [[0, 1], [1, 0]])
    t.clock = ClockSpec((EventSource("left", "a"), EventSource("right", "b")),
                        components=(Component("pair", ("left", "right"), infer=Rate(3)),))
    e = Engine(compile_template(t, arrays=arrays))
    state = e.init_state()
    with pytest.raises(ValueError):
        e.run_tick(state, TickCursor(), 6, events=[packet("left", 1, 9)])
    a = e.run_tick(state, TickCursor(), 6, events=[packet("left", 1, 0)])
    assert a.state is state and a.result is None
    with pytest.raises(ValueError, match="overwritten"):
        e.run_tick(state, a.cursor, 6, events=[packet("left", 2, 1)])
    b = e.run_tick(state, a.cursor, 6)
    fail = e.run_tick(state, b.cursor, 6, events=[packet("right", 3, 0)])
    assert fail.result.status is RunStatus.INFEASIBLE and fail.cursor is b.cursor
    c = e.run_tick(state, b.cursor, 6, events=[packet("right", 3, 1)])
    assert c.result.status is RunStatus.CONVERGED and not c.cursor.phase.buffered
    assert c.cursor.tick == 3


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_deferred_shared_owner_and_zero_elapsed_updates(dtype):
    t, arrays = graph(learn=True, dtype=dtype)
    e = Engine(compile_template(t, arrays=arrays))
    priors = {"A": np.array([[8., 2.], [2., 8.]]), "B": np.full((2, 2, 2), 3.)}
    learner = Learnables(e, priors)
    first = packet("a", 1, 1)
    step = e.run_tick(e.init_state(), TickCursor(), 12, learner=learner,
                      execution=Execution(0, 0), events=[first, packet("b", 1, 1)])
    assert step.cursor.phase.deferred
    for name, prior in priors.items():
        np.testing.assert_array_equal(step.learner.params[name]["alpha"], prior)
    cursor = TickCursor.restore(t.clock, json.loads(json.dumps(step.cursor.checkpoint(t.clock))))
    foreign = step.learner.copy()
    foreign.params["A"]["alpha"][0, 0] += 1.
    with pytest.raises(ValueError, match="frozen parameter version"):
        e.run_tick(step.state, cursor, 12, learner=foreign, execution=Execution(0, 0))
    event = packet("duplicate", 2, 1, capture=1, origin=first.id)
    step = e.run_tick(step.state, cursor, 12, learner=step.learner, execution=Execution(0, 0),
                      events=[event])
    assert not step.cursor.phase.deferred
    for name, prior in priors.items():
        assert (step.learner.params[name]["alpha"] - prior).sum() == pytest.approx(2)
        np.testing.assert_array_equal(learner.params[name]["alpha"], prior)
    sensor = packet("a", 2, 0)
    instant = e.run_tick(step.state, step.cursor, 12, learner=step.learner, events=[sensor], elapsed=0)
    assert instant.cursor.tick == 2 and instant.cursor.execution == step.cursor.execution
    assert instant.phases.observed == ("a",)
    assert (instant.learner.params["A"]["alpha"] - priors["A"]).sum() == pytest.approx(3)
    np.testing.assert_array_equal(instant.learner.params["B"]["alpha"],
                                  step.learner.params["B"]["alpha"])
    replay = e.run_tick(instant.state, instant.cursor, 12, learner=instant.learner,
                        events=[sensor], elapsed=0)
    assert replay.learner is instant.learner


def test_linear_carry_and_per_tick_work_across_many_phases():
    elapsed = []
    for n in (4, 40):
        clock = ClockSpec(components=tuple(Component(str(i), infer=Rate(2, i % 2)) for i in range(n)))
        cursor = TickCursor()
        sizes, work = [], 0
        start = time.perf_counter()
        for i in range(1_000):
            stage = cursor.stage(clock)
            cursor = stage.cursor
            work += len(stage.phases.infer)
            if i in (0, 9, 99, 999):
                sizes.append(len(json.dumps(cursor.checkpoint(clock))))
        elapsed.append((n, (time.perf_counter() - start) / 1_000, max(sizes), work))
        assert work == 500 * n
        assert max(sizes) - min(sizes) < 12
    print("components, seconds/tick, peak checkpoint bytes, due components", elapsed)


def test_discrete_hold_learns_and_replays_at_nonzero_phase(tmp_path):
    from test_goal_rolling import _fields
    from cffg import RollingAgent

    priors = {"A": np.array([[8., 2.], [2., 8.]]), "B": np.full((2, 2, 2), 3.)}
    builder = _windows(learn=priors)
    filt, arrays = builder(past=1, steps=1)
    filt.clock = ClockSpec(
        (EventSource("x", "actual0"), EventSource("y", "actual1"), EventSource("stop", kind="stop")),
        "applied",
        (Component("fast", ("x",), parameters=("B",), learn=Rate()),
         Component("slow", ("y",), sense=Rate(2), infer=Rate(2), learn=Rate(2), parameters=("A",)),
         Component("control", renew=Rate(3))),
    )

    def make():
        return RollingAgent.from_templates(plan=builder(past=0, steps=1), filter=(filt, arrays),
                                           bindings=_fields(2), learn=tuple(priors), priors=priors,
                                           select="sample", seed=0)

    a, b = make(), make()
    request = a.act()
    first = a.observe(1 - request, events=[packet("x", 1, 0)])
    assert not a.decision_due and a.cursor.phase.deferred
    assert (a.b_counts - priors["B"]).sum() == pytest.approx(1)
    assert (a.counts - priors["A"]).sum() == 0
    path = tmp_path / "controller.npz"
    a.checkpoint(path)
    b.restore(path)
    for agent in (a, b):
        before = agent.rng.bit_generator.state
        assert agent.act() == 1 - request and agent.rng.bit_generator.state == before
        current = agent.observe(1 - request, events=[packet("x", 2, 1), packet("y", 2, 1),
                                                     packet("stop", 2, True)])
        assert not np.allclose(first, current)
        assert agent.decision_due and not agent.cursor.phase.deferred
        assert (agent.counts - priors["A"]).sum() == pytest.approx(3)
        assert (agent.b_counts - priors["B"]).sum() == pytest.approx(2)
        assert agent.cursor == agent._progress.cursor
    assert a.act() == b.act()
    assert a.rng.bit_generator.state == b.rng.bit_generator.state
    np.testing.assert_array_equal(a.counts, b.counts)


def test_scheduled_gaussian_hold_survives_restart_and_preemption(tmp_path):
    from test_gaussian_agent import window
    from cffg import RollingAgent

    model, values = window(False)
    model.clock = ClockSpec(
        (EventSource("x", "reading"), EventSource("stop", kind="stop")),
        components=(Component("filter", ("x",)), Component("request", renew=Rate(3))),
    )
    plan, filt = tmp_path / "p.cffgz", tmp_path / "f.cffgz"
    save_bundle(plan, *window(True))
    save_bundle(filt, model, values)
    a, b = (RollingAgent.from_bundles(plan, filt) for _ in range(2))
    assert not a.propose({"target": [1.]}).held
    a.observe([.25], tick=0, events=[packet("x", 1, [-.5])])
    preview = {"target": [-.9]}
    held = a.propose(preview)
    assert held.held and held.failure is None and held.free_energy is None
    checkpoint = tmp_path / "a.npz"
    a.checkpoint(checkpoint)
    b.restore(checkpoint)
    for agent in (a, b):
        item = agent.propose(preview)
        np.testing.assert_array_equal(item.command, [.25])
        assert item.held and item.status is RunStatus.CONVERGED
        agent.observe(item.command, tick=1, events=[packet("x", 2, [-.25]), packet("stop", 2, 1)])
        assert agent.decision_due and not agent.propose(preview).held
    np.testing.assert_array_equal(a.belief[0], b.belief[0])


def test_d16_thinning_preserves_each_child_transition():
    from test_hierarchy import tables
    from cffg.agents.hierarchy import Hierarchy

    clock = ClockSpec((EventSource("y", "reading"),),
                      components=(Component("read", ("y",), sense=Rate(2), infer=Rate(2)),))
    h = Hierarchy.from_tables(*tables(), thickness=2, clock=clock)
    ref = Hierarchy.from_tables(*tables(), thickness=2)
    for tick in range(1, 11):
        value = None if tick % 2 else (tick // 2) % 2
        actual = h.step(events=[] if value is None else [packet("y", tick, value)])
        expected = ref.step(value)
        assert actual.ledger == expected.ledger and actual.period_complete == (tick % 2 == 0)
        np.testing.assert_array_equal(expected.joint, actual.joint)


@pytest.mark.slow
@pytest.mark.parametrize("n", [4, 40])
def test_scaling_live_inputs_use_one_engine_and_bounded_carry(n):
    template, arrays = _windows(n=n)(past=1, steps=1)
    template.clock = ClockSpec(
        tuple(EventSource(f"s{i}", f"actual{i}") for i in range(n)), "applied",
        tuple(Component(f"unit{i}", (f"s{i}",), sense=Rate(1 + i % 2), infer=Rate(1 + i % 2),
                        command=f"y{i}", renew=Rate(1 + i % 2)) for i in range(n)),
    )
    start = time.perf_counter()
    e = Engine(compile_template(template, arrays=arrays))
    cursor, state, program = TickCursor(), e.init_state(), e._schedule_program
    sizes = []
    for tick in range(1, 201):
        events = [packet(f"s{i}", tick, (tick + i) % 2) for i in range(n) if tick % (1 + i % 2) == 0]
        result = e.run_tick(state, cursor, 20, events=events, execution=Execution(tick % 2, tick % 2))
        result.result.require_converged()
        cursor, state = result.cursor, result.state
        assert e._schedule_program is program
        if tick in (2, 100, 200):
            sizes.append(sum(a.nbytes for a in jax.tree.leaves(state))
                         + len(json.dumps(cursor.checkpoint(template.clock))))
        if tick == 2:
            warm = time.perf_counter()
    assert max(sizes) - min(sizes) < 10 * n
    print("components, build and warm seconds, steady ms/tick, peak bytes",
          n, warm - start, 1000 * (time.perf_counter() - warm) / 198, max(sizes))


@pytest.mark.parametrize("x64", [False, True])
def test_absent_terminal_is_vacuous_while_tied_live_sensor_uses_expected_logs(x64):
    from scipy.special import digamma
    from cffg.core import LearnableSpec, PortRole, PortSpec
    from cffg.core.compose import merge
    from test_goal_lowering import chain

    t, _ = chain(prewired=False)
    t.ports = {"see": PortSpec("see", "y", PortRole.DATA)}
    pair = merge(scoped(t, "left"), scoped(t, "right"), "pair")
    pair.factors["right/sensor"].param_blobs["matrix"] = "left/A"
    del pair.blobs["right/A"]
    pair.learnables["lens"] = LearnableSpec("lens", "dirichlet", ("left/A",))
    pair.clock = ClockSpec(
        (EventSource("x", "left/see"), EventSource("y", "right/see")),
        components=(Component("view", ("x", "y"), learn=Rate(), parameters=("lens",)),),
    )
    arrays = {"left/A": np.full((2, 2), .5), "left/d": np.full(2, .5), "right/d": np.full(2, .5)}
    with jax.enable_x64(x64):
        engine = Engine(compile_template(pair, arrays=arrays, reserve=not x64), schedule="flood")
        counts = np.array([[1., 30.], [1., 30.]])
        learner = Learnables(engine, priors={"lens": counts})
        state, cursor = engine.init_state(), TickCursor()
        for tick, (x, y) in enumerate(((None, 0), (1, None)), 1):
            step = engine.run_tick(state, cursor, 12, learner=learner, tol=1.e-9,
                                   events=[packet("x", tick, x), packet("y", tick, y)])
            assert step.result.status is RunStatus.CONVERGED
            state, cursor, learner = step.state, step.cursor, step.learner
            marginals = engine.marginals(state)
            blank, live, row = ("left", "right", y) if x is None else ("right", "left", x)
            likelihood = np.exp(digamma(counts[row])-digamma(counts.sum(0)))
            posterior = likelihood / likelihood.sum()
            np.testing.assert_allclose(marginals[blank+"/u"], [.5, .5], atol=1.e-6)
            np.testing.assert_allclose(marginals[live+"/u"], posterior, atol=1.e-6)
            assert engine.bfe(state) == pytest.approx(-np.log(likelihood.mean()), abs=1.e-5)
            counts[row] += posterior
            np.testing.assert_allclose(learner.params["lens"]["alpha"], counts, atol=1.e-6)
