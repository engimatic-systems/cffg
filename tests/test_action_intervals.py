"""Option timing against explicit primitive schedules at a common horizon."""

from dataclasses import replace
import json

import jax
import numpy as np
import pytest
from test_clock import packet
from test_component_schedules import ledger
from test_gaussian_agent import window
from test_goal_rolling import _fields, _windows
from test_hierarchy import tables

from cffg import Colony, Engine, RollingAgent, RunStatus, compile_template, save_bundle, set_params
from cffg.agents.hierarchy import Hierarchy
from cffg.core import ClockSpec, Component, EventSource, Execution, Rate, TerminationGate, TickCursor
from cffg.core.serialize import from_json, structure_hash, to_json
from cffg.vm.runtime_types import _replace


CHOICES = (("short", 1), ("middle", 3), ("long", 17))


def declaration(options=CHOICES, port="actual0", motor="applied", command=None):
    return ClockSpec((EventSource("sample", port), EventSource("cut", kind="stop")), motor,
                     (Component("observe", ("sample",)), Component("option", command=command,
                                                                  gate=TerminationGate(options))))


def round_trip(cursor, clock):
    return TickCursor.restore(clock, json.loads(json.dumps(cursor.checkpoint(clock))))


def test_gate_structure_validation_and_overflow():
    for invalid in (0, -1, 1.5, 3., True, np.bool_(False), 2**63):
        with pytest.raises(ValueError):
            TerminationGate((("a", invalid),))
    with pytest.raises(ValueError):
        TerminationGate((("a", 1), ("a", 2)))
    with pytest.raises(ValueError):
        Component("a", renew=Rate(), gate=TerminationGate(CHOICES))
    pair = ClockSpec(components=tuple(Component(s, gate=TerminationGate(CHOICES)) for s in "ab"))
    with pytest.raises(ValueError, match="keyed"):
        TickCursor().stage(pair, execution=Execution("short", 1))
    clock = declaration()
    model, _ = _windows(1)(past=1, steps=1)
    model.clock = clock
    assert from_json(to_json(model)).clock == clock
    assert structure_hash(model) != structure_hash(replace(model, clock=declaration(CHOICES[::-1])))
    near_end = TickCursor().advance(2**63 - 3)
    for name in ("middle", "unknown", 3, True, -1):
        with pytest.raises(ValueError):
            near_end.stage(clock, execution=Execution(name, 0))
    assert near_end.phase.interval is None and near_end.tick == 2**63 - 3


def test_common_forecast_horizon_charges_each_transition_and_never_issues():
    clock = declaration()
    gate = clock.gate
    # A decision-only score chooses the 17-tick option after paying just 0.4.
    # A one-tick alternative costs 0.5, then four zero-cost ticks are available.
    costs = np.asarray([.5, 0., .4])
    cheap_then_free = list(gate.forecast(["short", "middle", "middle"], 5))
    long = list(gate.forecast(["long"], 5))
    assert costs[long[0]] < costs[cheap_then_free[0]]
    assert costs[long].sum() == pytest.approx(2.)
    assert costs[cheap_then_free].sum() == pytest.approx(.5)
    held = TickCursor().stage(clock, execution=Execution("middle", 1)).cursor
    assert list(gate.forecast(["short", "long"], 5, cursor=held)) == [1, 1, 0, 2, 2]
    assert list(gate.forecast([], 2, cursor=held)) == [1, 1]
    assert held.remaining == 2 and held.tick == 1
    with pytest.raises(ValueError, match="cover"):
        list(gate.forecast(["short"], 4))
    actions = iter(["long", "middle"])
    assert len(list(gate.forecast(actions, 4))) == 4
    assert next(actions) == "middle"


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize("schedule", ["auto", "flood"])
def test_dense_trace_against_every_primitive_and_signed_ledger(schedule, x64):
    with jax.enable_x64(x64):
        dtype = np.float64 if x64 else np.float32
        template, points = _windows(1, dtype=dtype)(past=1, steps=1)
        e = Engine(compile_template(replace(template, clock=declaration()), arrays=points),
                   schedule=schedule)
        ref = Engine(compile_template(template, arrays=points), schedule=schedule)
        q = points["d"].copy()
        clock, cursor = e.arena.clock, TickCursor()
        boundaries, updates = [], 0
        for tick, name in enumerate(["short"] + ["middle"] * 3 + ["long"] * 17, 1):
            primitive = tick % 2
            applied = Execution(name, primitive, requested="short")
            value = None if tick % 4 == 0 else int(tick % 3 == 0)
            event = packet("sample", tick, value)
            def prior(engine):
                state = engine.init_state()
                return _replace(state, params=set_params(engine, state.params, {"initial": {"statistic": q}}))

            actual = e.run_tick(prior(e), cursor, 20, events=[event], execution=applied)
            expected = ref.run(ref.bind_data(prior(ref), {"actual0": value, "applied": primitive}),
                               20, tol=1e-6)
            assert actual.result.status is expected.status is RunStatus.CONVERGED
            predicted = points["B"][primitive] @ q
            weight = predicted if value is None else predicted * points["A"][value]
            tolerance = 128 * np.finfo(dtype).eps
            assert actual.result.free_energies[-1] == pytest.approx(-np.log(weight.sum()), abs=tolerance)
            assert ledger(e, actual.state) == pytest.approx(ledger(ref, expected.state), abs=tolerance)
            q = weight / weight.sum()
            np.testing.assert_allclose(e.marginals(actual.state)["z"], q, atol=tolerance)
            np.testing.assert_array_equal(e.node_beliefs(actual.state)["motion"],
                                          ref.node_beliefs(expected.state)["motion"])
            cursor = round_trip(actual.cursor, clock)
            assert cursor.can_renew(clock) == (tick in (1, 4, 21))
            assert cursor.remaining == next(end for end in (1, 4, 21) if tick <= end) - tick
            if actual.phases.ending:
                assert actual.phases.ending.disposition == "expired"
                boundaries.append((actual.phases.ending.start, actual.phases.ending.end))
            updates += 1
            retry = e.run_tick(actual.state, cursor, 20, events=[event], execution=applied)
            assert retry.cursor == cursor and retry.phases.ending is None and retry.result is None
        assert boundaries == [(0, 1), (1, 4), (4, 21)] and updates == cursor.tick == 21


@pytest.mark.parametrize("x64", [False, True])
def test_failed_expiry_sparse_support_changed_option_and_zero_time_cut(x64):
    with jax.enable_x64(x64):
        template, points = _windows(1)(past=1, steps=1)
        points.update(d=np.array([1., 0.]), B=np.stack([np.eye(2), np.eye(2)]), A=np.eye(2))
        template.clock = declaration(CHOICES[:2], command="z")
        e = Engine(compile_template(template, arrays=points))
        state, cursor = e.init_state(), TickCursor()
        for t in (1, 2):
            step = e.run_tick(state, cursor, 10, events=[packet("sample", t, None)],
                              execution=Execution("middle", 1, requested="short"))
            state, cursor = step.state, step.cursor
            assert step.commands == {"z": 1}
        cursor = round_trip(cursor, template.clock)
        assert cursor.remaining == 1
        with pytest.raises(ValueError, match="changed option"):
            e.run_tick(state, cursor, 10, execution=Execution("short", 1))
        failed = e.run_tick(state, cursor, 10, events=[packet("sample", 3, 1)],
                            execution=Execution("middle", 1))
        assert failed.result.status is RunStatus.INFEASIBLE
        assert failed.cursor is cursor and failed.state is state and failed.phases.ending is None
        success = e.run_tick(state, cursor, 10, events=[packet("sample", 3, 0)],
                             execution=Execution("middle", 1))
        assert success.phases.ending.end == 3 and success.commands == {"z": 0}
        assert round_trip(success.cursor, template.clock).can_renew(template.clock)
        stopped = e.run_tick(state, cursor, 10, events=[packet("cut", 2, True)], elapsed=0)
        assert stopped.phases.ending.disposition == "interrupted" and stopped.cursor.tick == 2
        next_tick = e.run_tick(stopped.state, stopped.cursor, 10, execution=Execution("short", 1))
        assert next_tick.phases.ending.start == 2 and next_tick.phases.ending.end == 3


def test_rolling_restart_keeps_sampling_and_statistics_through_override(tmp_path):
    priors = {"A": np.array([[8., 2.], [2., 8.]]), "B": np.full((2, 2, 2), 3.)}
    builder = _windows(n=1, learn=priors)

    def make(spec):
        t, arrays = builder(past=1, steps=1)
        t.clock = spec
        return RollingAgent.from_templates(plan=builder(past=0, steps=1), filter=(t, arrays),
                                           bindings=_fields(1), learn=tuple(priors), priors=priors,
                                           seed=89, select="sample")

    clock = declaration(CHOICES[:2])
    live, restored, reference = make(clock), make(clock), make(None)
    path = tmp_path / "control.npz"
    for tick in range(1, 8):
        due = tick in (1, 4, 5)
        assert live.decision_due == due
        expected = reference.act() if due else 1
        name = "short" if tick == 4 else "middle"
        primitive = tick % 2
        value = None if tick == 2 else 1 - primitive
        reference.observe(primitive, {"s0": value})
        for a in (live, restored):
            assert a.act() == expected
            before = a.rng.bit_generator.state
            if tick in (3, 7):
                with pytest.raises(ValueError, match="changed option"):
                    a.observe(Execution("short", 0), events=[packet("sample", tick, value)])
                assert before == a.rng.bit_generator.state
            a.observe(Execution(name, primitive), events=[packet("sample", tick, value)])
            assert a.rng.bit_generator.state == reference.rng.bit_generator.state
            for key in ("belief", "counts", "b_counts"):
                np.testing.assert_array_equal(getattr(a, key), getattr(reference, key))
            assert a.filter_energy == reference.filter_energy
        live.checkpoint(path)
        restored = make(clock)
        restored.restore(path)
        assert restored.cursor == live.cursor
        assert restored.decision_due == (tick in (3, 4, 7))
    assert live.act() == restored.act() == reference.act()


def test_gaussian_and_hierarchy_share_the_same_applied_hold(tmp_path):
    spec = declaration(port="reading", motor=None)
    t, values = window(False)
    plan, filt = tmp_path / "p.cffgz", tmp_path / "f.cffgz"
    save_bundle(plan, *window(True))
    save_bundle(filt, replace(t, clock=spec), values)
    a = RollingAgent.from_bundles(plan, filt)
    h = Hierarchy.from_tables(*tables(), thickness=2, clock=spec)
    reference = Hierarchy.from_tables(*tables(), thickness=2)
    for tick in range(1, 4):
        decision = a.propose({"target": [.2]})
        assert decision.held == (tick > 1)
        a.observe(Execution("middle", [tick / 4]), tick=tick - 1,
                  events=[packet("sample", tick, [tick / 2])])
        observation = tick % 2
        result = h.step(events=[packet("sample", tick, observation)],
                        execution=Execution("middle", observation))
        expected = reference.step(observation)
        assert result.ledger == expected.ledger
        assert h.cursor.phase.interval == a.cursor.phase.interval
        assert h.cursor.remaining == 3 - tick
        assert bool(result.phases.ending) == (tick == 3)
        a.checkpoint(tmp_path / "resume.npz")
        a = RollingAgent.from_bundles(plan, filt)
        a.restore(tmp_path / "resume.npz")
        saved = h.checkpoint()
        h = Hierarchy.from_tables(*tables(), thickness=2, clock=spec)
        h.restore(saved)
    assert a.decision_due and h.cursor.can_renew(spec)


def test_mixed_phases_do_not_share_credit_in_a_vmapped_solve(monkeypatch):
    from test_engine_contracts import record_compiled_batches

    t, arrays = _windows(n=1)(past=1, steps=1)
    t.clock = declaration()
    colony = Colony(schedule="flood")
    members = [colony.spawn(t, arrays) for _ in range(2)]
    phases = [TickCursor(), TickCursor().stage(t.clock, execution=Execution("long", 0)).cursor]
    expected = []
    for i, (iid, cursor) in enumerate(zip(members, phases, strict=True)):
        e = colony.engines[colony.instances[iid].key]
        observation = packet("sample", cursor.tick + 1, i)
        command = Execution("long" if i else "short", i)
        delivery = cursor.stage(t.clock, [observation], execution=command)
        expected.append(e.run_tick(e.init_state(), cursor, 20, events=[observation], execution=command))
        colony.bind(iid, delivery.writes)
    batches = record_compiled_batches(monkeypatch)
    solved = colony.run(20, tol=1e-6)
    assert [len(batch) for batch, _ in batches] == [2]
    assert [r.cursor.remaining for r in expected] == [0, 15]
    for iid, result in zip(members, expected, strict=True):
        np.testing.assert_allclose(solved[iid].require_converged().messages, result.state.messages)
        np.testing.assert_allclose(solved[iid].free_energies, result.result.free_energies)


def test_one_hundred_long_holds_keep_fixed_retained_history():
    clock = declaration()
    cursor = TickCursor()
    sizes, endings = [], []
    for tick in range(1, 1701):
        step = cursor.stage(clock, events=[packet("sample", tick, 1)],
                            execution=Execution("long", tick % 2))
        cursor = step.cursor
        if step.phases.ending:
            endings.append(step.phases.ending.end)
            cursor = round_trip(cursor, clock)
        sizes.append(len(json.dumps(cursor.checkpoint(clock))))
    assert endings == list(range(17, 1701, 17))
    assert max(sizes) - min(sizes) < 64
    assert len(cursor.receipts) == 1
