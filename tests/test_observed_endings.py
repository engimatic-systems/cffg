"""Observed terminations on a declared clock, with no inferred success."""

from dataclasses import replace

import jax
import numpy as np
import pytest

from cffg import Colony, Engine, RunStatus, compile_template, load_bundle, save_bundle
from cffg.core import ClockSpec, Component, EventSource, Execution, Rate, TerminationGate, TickCursor
from cffg.core.compose import scoped
from cffg.core.serialize import from_json, structure_hash, to_json
from cffg.core.validate import validate
from test_action_intervals import round_trip
from test_clock import packet
from test_component_schedules import ledger
from test_goal_rolling import _windows


def clock(length=3, *, sense=Rate(), infer=Rate()):
    gate = TerminationGate((("short", 1), ("long", length)), observed="check")
    return ClockSpec((EventSource("check", "actual0"), EventSource("override", kind="stop"),
                      EventSource("copy", kind="stop", copy_of="check")), "applied", (
        Component("fast", ("check",), sense=sense, infer=infer),
        Component("slow", after=("fast",), infer="ending", gate=gate),
    ))


def controlled(dtype, schedule, spec, *, rate=.25, n=1):
    t, arrays = _windows(n=n, dtype=dtype)(past=1, steps=1)
    arrays["B"][:] = np.eye(2)
    arrays["d"][:] = .5
    arrays["A"][:] = [[1-rate, 1-rate], [rate, rate]] if rate is not None else [[.9, .1], [.1, .9]]
    return (Engine(compile_template(replace(t, clock=spec), arrays=arrays), schedule=schedule),
            Engine(compile_template(t, arrays=arrays), schedule=schedule))


def test_binary_declaration_and_cursor_roundtrip(tmp_path):
    spec = clock()
    assert spec.document()["version"] == 3
    t, arrays = _windows(n=1)(past=1, steps=1)
    t.clock = spec
    assert from_json(to_json(t)).clock == spec
    validate(scoped(t, "agent"))
    path = tmp_path/"gate.cffgz"
    save_bundle(path, t, arrays)
    assert load_bundle(path).template.clock == spec
    assert structure_hash(t) != structure_hash(replace(t, clock=clock(4)))
    with pytest.raises(ValueError, match="version"):
        ClockSpec.from_document({**spec.document(), "version": 2})
    with pytest.raises(ValueError, match="requires a termination gate"):
        ClockSpec(components=(Component("slow", infer="ending"),))
    fast, slow = spec.components
    for invalid in ("copy", "override", "absent"):
        with pytest.raises(ValueError, match="DATA owner"):
            replace(spec, components=(fast, replace(slow, gate=replace(slow.gate, observed=invalid))))
    with pytest.raises(ValueError, match="held"):
        replace(spec, components=(replace(fast, mode="held"), slow))
    with pytest.raises(ValueError, match="binary DATA"):
        validate(replace(t, variables={**t.variables, "y0": replace(t.variables["y0"], cardinality=3)}))
    for value in (2, -1, .5, 0., "stop", [1, 0]):
        with pytest.raises(ValueError, match="binary"):
            TickCursor().stage(spec, [packet("check", 1, value)], execution=Execution(1, 1))
    live = TickCursor().stage(spec, [packet("check", 1, False)], execution=Execution(1, 1)).cursor
    with pytest.raises(ValueError, match="transition"):
        live.stage(spec, [packet("check", 1, True, seq=2)], elapsed=0)
    with pytest.raises(ValueError, match="observed ending"):
        round_trip(replace(live, phase=replace(live.phase, interval=replace(live.phase.interval, checks=0))), spec)
    with pytest.raises(ValueError, match="observed ending"):
        fake = replace(live.phase.interval, disposition="completed", end=1)
        round_trip(replace(live, phase=replace(live.phase, interval=fake)), spec)


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
@pytest.mark.parametrize("schedule", ("auto", "flood"))
def test_hazard_censoring_and_boundary_ties(dtype, schedule):
    with jax.enable_x64(dtype is np.float64):
        spec = clock(2)
        engine, reference = controlled(dtype, schedule, spec)
        tol = 128*np.finfo(dtype).eps
        for last, override, chance, disposition, checks in (
            (0, False, .5625, "expired", 2), (1, False, .1875, "completed", 2),
            (None, True, .75, "interrupted", 1), (1, True, .1875, "completed", 2),
            (0, True, .5625, "interrupted", 2), (None, False, .75, "expired", 1),
        ):
            cursor, f = TickCursor(), 0.
            for tick, value in enumerate((0, last), 1):
                events = [packet("check", tick, value)] if value is not None else []
                if override and tick == 2:
                    events.append(packet("override", tick, 1))
                action = Execution("long", tick % 2, requested="short")
                data = {"actual0": value, "applied": action.primitive}
                expected = reference.run(reference.bind_data(reference.init_state(), data), 24, tol=tol)
                actual = engine.run_tick(engine.init_state(), cursor, 24, events=events[::-1], execution=action, tol=tol)
                assert actual.result.status is expected.status is RunStatus.CONVERGED
                assert ledger(engine, actual.state) == pytest.approx(ledger(reference, expected.state), abs=tol)
                np.testing.assert_allclose(engine.node_beliefs(actual.state)["motion"],
                                           reference.node_beliefs(expected.state)["motion"], atol=tol)
                cursor = round_trip(actual.cursor, spec)
                assert cursor.can_renew(spec) == (tick == 2)
                assert ("slow" in actual.phases.infer) == (tick == 2)
                assert actual.phases.observed == (() if value is None else ("check",))
                f += engine.fe_breakdown(actual.state).total
            assert f == pytest.approx(-np.log(chance), abs=tol)
            closed = actual.phases.ending
            assert (closed.disposition, closed.checks, closed.end) == (disposition, checks, 2)
            assert closed.censored == (disposition != "completed")
            assert actual.phases.interrupted == override
            if events:
                again = engine.run_tick(actual.state, cursor, 24, events=events, execution=action)
                assert again.cursor == cursor and again.phases.ending is None and again.result is None


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
@pytest.mark.parametrize("schedule", ("auto", "flood"))
def test_alarm_stop_copy_late_echo_and_independent_evidence(dtype, schedule):
    with jax.enable_x64(dtype is np.float64):
        sources = (EventSource("alarm", "actual0", kind="stop"), EventSource("other", "actual1"),
                   EventSource("flag", kind="stop", copy_of="alarm"),
                   EventSource("report", kind="stop", copy_of="alarm"), EventSource("external", kind="stop"))
        spec = ClockSpec(sources, "applied", (
            Component("read", ("alarm", "other")),
            Component("control", gate=TerminationGate((("hold", 50),))),
        ))
        engine, _ = controlled(dtype, schedule, spec, rate=None, n=2)
        tol = 128*np.finfo(dtype).eps
        alarm = packet("alarm", 1, 1)
        flag = packet("flag", 1, 1, origin=alarm.id)
        for events, belief, prob in (([alarm], .9, .5), ([flag, alarm], .9, .5),
                                    ([alarm, packet("other", 1, 1)], 81/82, .41),
                                    ([packet("external", 1, 1)], .5, 1.)):
            step = engine.run_tick(engine.init_state(), TickCursor(), 24, events=events, execution=Execution(0, 1))
            assert step.phases.ending.censored and step.phases.ending.checks == 0
            assert step.cursor.tick == 1
            assert step.phases.interrupted
            assert engine.fe_breakdown(step.state).total == pytest.approx(-np.log(prob), abs=tol)
            assert engine.marginals(step.state)["z"][1] == pytest.approx(belief, abs=tol)
            if alarm not in events:
                continue
            echo = engine.run_tick(step.state, step.cursor, 24, elapsed=0,
                                   events=[packet("report", 1, 1, origin=alarm.id)])
            assert echo.result is None and echo.state is step.state and echo.phases.ending is None
            late = packet("report", 2, 1, capture=1, origin=alarm.id)
            renewal = engine.run_tick(engine.init_state(), step.cursor, 24,
                                      events=[late], execution=Execution(0, 0))
            assert renewal.phases.observed == () and not renewal.phases.interrupted
            assert renewal.phases.ending is None and renewal.cursor.remaining == 49


def test_preempted_check_clears_previous_clamp_on_an_off_phase_owner():
    spec = clock(3, sense=Rate(3), infer=Rate(3))
    engine, _ = controlled(float, "auto", spec)
    first = engine.run_tick(engine.init_state(), TickCursor(), 24,
                            events=[packet("check", 1, 0)], execution=Execution(1, 1))
    assert first.phases.observed == ("check",)
    assert engine.fe_breakdown(first.state).total == pytest.approx(-np.log(.75))
    ended = engine.run_tick(first.state, first.cursor, 24, events=[packet("override", 2, 1)],
                            execution=Execution(1, 0))
    assert ended.phases.ending.checks == 1 and ended.phases.ending.censored
    assert ended.phases.observed == () and ended.phases.infer == ("slow",)
    assert engine.fe_breakdown(ended.state).total == pytest.approx(0., abs=256*np.finfo(float).eps)


def test_observed_zero_support_aborts_and_vmapped_lanes_keep_distinct_outcomes(monkeypatch):
    from test_engine_contracts import record_compiled_batches
    spec = clock()
    impossible, _ = controlled(float, "flood", spec, rate=0.)
    cursor = TickCursor().stage(spec, [packet("check", 1, 0)], execution=Execution(1, 1)).cursor
    state = impossible.init_state()
    failure = impossible.run_tick(state, cursor, 24, events=[packet("check", 2, 1)], execution=Execution(1, 1))
    assert failure.cursor is cursor and failure.state is state and failure.phases.ending is None
    assert failure.result.status is RunStatus.INFEASIBLE

    t, arrays = _windows(n=1)(past=1, steps=1)
    t.clock = spec
    colony = Colony(schedule="flood")
    members = [colony.spawn(t, arrays) for _ in range(2)]
    expected = {}
    for iid, check in zip(members, (0, 1), strict=True):
        engine = colony.engines[colony.instances[iid].key]
        events = [packet("check", 2, check)]
        command = Execution(1, 0)
        staged = cursor.stage(spec, events, execution=command)
        expected[iid] = engine.run_tick(engine.init_state(), cursor, 24, events=events, execution=command)
        assert staged.cursor.can_renew(spec) is bool(check)
        colony.bind(iid, staged.writes)
    batches = record_compiled_batches(monkeypatch)
    solved = colony.run(24, tol=1e-6)
    assert [len(lanes) for lanes, _ in batches] == [2]
    for member in members:
        np.testing.assert_allclose(solved[member].require_converged().messages, expected[member].state.messages)
        np.testing.assert_allclose(solved[member].free_energies, expected[member].result.free_energies)
