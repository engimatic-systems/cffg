"""Independent rates on one boundary, with explicit sensor and count oracles."""

from dataclasses import replace
import json
import math
from time import perf_counter

import jax
import numpy as np
import pytest
from scipy.special import digamma

from cffg import Colony, Engine, Learnables, RunStatus, load_bundle, save_bundle
from cffg.core import ClockSpec, Component, EventSource, Execution, Rate, TerminationGate, TickCursor
from test_action_intervals import round_trip
from test_clock import packet
from test_component_schedules import ledger
from test_goal_rolling import _windows


def declaration(periods, *, learn=True):
    sources = [EventSource("cut", kind="stop"), EventSource("echo", kind="stop", copy_of="s0")]
    parts = [Component("option", command="z", infer="ending",
                       gate=TerminationGate((("short", 3), ("long", 7))))]
    for i, period in enumerate(periods):
        source = f"s{i}"
        rate = Rate(period, 1 % period)
        sources.append(EventSource(source, f"actual{i}"))
        # Clear absent clamps every tick. Predictive readouts have independent rates.
        parts.extend((Component(source, (source,), sense=rate, mode="absent"),
                      Component(f"predict{i}", infer=rate, outputs=(f"y{i}",), after=(source,))))
    if learn:
        parts.append(Component("publish", infer=Rate(periods[1]), learn=Rate(periods[1]),
                               parameters=("A",)))
    return ClockSpec(sources[::-1], "applied", parts[::-1])


def trace(periods):
    first = packet("s0", 1, 1)
    horizon = math.ceil(21 / periods[1]) * periods[1]
    for tick in range(1, horizon+1):
        due = [i for i, p in enumerate(periods) if (tick-1) % p == 0]
        readings = {i: (tick//2+i+1) % 2 for i in due if tick not in (2, 6, 9)}
        events = [packet(f"s{i}", tick, value) for i, value in readings.items()]
        if tick == 2:
            events.append(packet("echo", tick, 1, capture=1, origin=first.id))
        if tick == 3:
            events.append(packet("cut", tick, 1))
        yield tick, due, readings, events, Execution(1, (tick+1) % 2)


@pytest.mark.parametrize("periods", [(1, 3, 7), (13, 17, 19)])
@pytest.mark.parametrize("dtype,schedule", [(np.float64, "auto"), (np.float32, "flood")])
def test_three_rates_against_explicit_bindings_and_binary_sum(tmp_path, periods, dtype, schedule):
    with jax.enable_x64(dtype is np.float64):
        t, a = _windows(n=3, learn=("A",), dtype=dtype)(past=1, steps=1)
        ref = Engine.from_template(t, arrays=a, schedule=schedule)
        t = replace(t, clock=declaration(periods))
        e = Engine.from_template(t, arrays=a, schedule=schedule)
        alpha = np.array([[8., 2.], [2., 8.]])
        learner = Learnables(e, {"A": alpha.copy()})
        pending = np.zeros_like(alpha)
        cursor, state = TickCursor(), e.init_state()
        tol = 128*np.finfo(dtype).eps
        for tick, due, readings, events, execution in trace(periods):
            # Independently sum out the previous state. Only observed ports
            # contribute expected logs and only those rows may teach A.
            hist = np.bincount(list(readings.values()), minlength=2)
            log_a = digamma(alpha) - digamma(alpha.sum(axis=0))
            weights = (a["B"][execution.primitive] @ a["d"]) * np.exp(hist @ log_a)
            q = weights / weights.sum()
            bindings = {f"actual{i}": readings.get(i) for i in range(3)}
            missing = [k for k, v in bindings.items() if v is None]
            raw = ref.init_state()
            raw = replace(raw, params=learner.write(ref, raw.params, missing_ports=missing))
            truth = ref.bind_data(raw, dict(bindings, applied=execution.primitive))
            oracle = ref.run(truth, 24, tol=tol).require_converged()

            step = e.run_tick(state, cursor, 24, events=events[::-1], execution=execution,
                              learner=learner, tol=tol)
            assert step.result.status is RunStatus.CONVERGED
            state, cursor, learner = step.state, step.cursor, step.learner
            assert set(step.outputs) == {f"y{i}" for i in due}
            assert step.phases.observed == tuple(f"s{i}" for i in readings)
            assert step.phases.interrupted == (tick == 3)
            ending = tick >= 3 and (tick-3) % 7 == 0
            assert cursor.can_renew(t.clock) is ending
            if ending:
                assert step.phases.ending.disposition == ("interrupted" if tick == 3 else "expired")
            assert step.commands == {"z": int(q.argmax()) if ending else 1}
            posterior = e.marginals(state)["z"]
            np.testing.assert_allclose(posterior, q, atol=tol, rtol=tol)
            assert posterior[1]/posterior[0] == pytest.approx(weights[1]/weights[0], rel=tol)
            entries = e.fe_breakdown(state)
            signed = ledger(e, state)
            assert len(signed) == len(entries.entries)
            assert signed == pytest.approx(ledger(ref, oracle), abs=tol, rel=tol)
            assert entries.total == pytest.approx(-np.log(weights.sum()), abs=tol)
            pending += hist[:, None] * q
            if tick % periods[1] == 0:
                alpha += pending
                pending.fill(0)
            np.testing.assert_allclose(learner.params["A"]["alpha"], alpha, atol=tol, rtol=tol)
            assert bool(cursor.phase.deferred) == bool(pending.any())
            if events:
                retry = e.run_tick(state, cursor, 24, events=events, execution=execution, learner=learner)
                assert retry.state is state and retry.cursor is cursor
                assert retry.learner is learner and retry.result is None
            if tick == 2:
                assert cursor.remaining == 5 and cursor.phase.deferred
                path = tmp_path / "pending.cffgz"
                save_bundle(path, t, a, learnables=learner)
                bundle = load_bundle(path)
                e = Engine.from_template(bundle.template, arrays=bundle.arrays, schedule=schedule)
                cursor = round_trip(cursor, bundle.template.clock)
                state, learner = e.init_state(), bundle.learnables
        assert not cursor.phase.deferred



def test_tie_order_copy_lineage_and_conflicting_writers():
    clock = declaration((1, 3, 7))
    inverse = ClockSpec(clock.sources[::-1], clock.action_port, clock.components[::-1])
    assert inverse == clock and inverse.identity == clock.identity
    events = [packet(f"s{i}", 1, 1) for i in range(3)]
    action = Execution(1, 0)
    first = TickCursor().stage(clock, events[::-1], execution=action)
    assert first == TickCursor().stage(inverse, events, execution=action)
    assert first.events == tuple(events)
    assert first.phases.infer == ("s0", "s1", "s2", "predict0", "predict1", "predict2")
    assert first.cursor.checkpoint(clock)["version"] == 2
    live = round_trip(first.cursor, clock)
    echo = packet("echo", 2, 1, capture=1, origin=events[0].id)
    copy = live.stage(clock, [echo], execution=action)
    assert copy.events == (echo,) and copy.phases.observed == ()
    assert not copy.phases.interrupted and copy.cursor.remaining == 5
    assert copy.cursor.stage(clock, [echo], execution=action).retry
    for invalid, message in ((replace(echo, value=0), "lineage"),
                             (packet("s0", 2, 1, capture=1), "stale"),
                             (packet("s1", 2, 1), "off-phase")):
        with pytest.raises(ValueError, match=message):
            live.stage(clock, [invalid], execution=action)
    with pytest.raises(ValueError, match="simultaneous writes"):
        live.stage(clock, [packet("s0", 2, 0), packet("s0", 2, 1)], execution=action)
    with pytest.raises(ValueError, match="writers"):
        replace(clock, sources=(*clock.sources, EventSource("again", "actual0")))
    for conflict in (Component("other", command="z", renew=Rate(3)),
                     Component("other", learn=Rate(7), parameters=("A",))):
        with pytest.raises(ValueError, match="writers"):
            replace(clock, components=(*clock.components, conflict))

    legacy = ClockSpec(clock.sources, clock.action_port)
    cursor = TickCursor().stage(legacy, events, execution=action).cursor
    assert cursor.checkpoint(legacy)["version"] == 1
    assert round_trip(cursor, legacy).stage(legacy, events, execution=action).retry


def test_impossible_tie_is_atomic_and_each_batched_lane_matches_the_host(monkeypatch):
    from test_engine_contracts import record_compiled_batches

    t, a = _windows(n=3)(past=1, steps=1)
    t.clock = declaration((1, 3, 7), learn=False)
    a["A"][:] = np.eye(2)
    colony = Colony(schedule="flood")
    members = [colony.spawn(t, a) for _ in range(2)]
    engine = colony.engines[colony.instances[members[0]].key]
    action, cursor, state = Execution(1, 0), TickCursor(), engine.init_state()
    events = [packet("s0", 1, 0), packet("s1", 1, 1), packet("s2", 1, 0), packet("cut", 1, 1)]
    failure = engine.run_tick(state, cursor, 24, events=events, execution=action)
    assert failure.result.status is RunStatus.INFEASIBLE
    assert failure.cursor is cursor and failure.state is state and failure.phases.ending is None
    expected = {}
    for i, member in enumerate(members):
        valid = [replace(item, value=i) for item in events]
        stage = cursor.stage(t.clock, valid, execution=action)
        with jax.disable_jit(i == 0):
            step = engine.run_tick(state, cursor, 24, events=valid, execution=action)
        assert step.result.status is RunStatus.CONVERGED
        assert step.cursor.can_renew(t.clock) == bool(i)
        np.testing.assert_array_equal(engine.marginals(step.state)["z"], np.eye(2)[i])
        expected[member] = step
        colony.bind(member, stage.writes)
    batches = record_compiled_batches(monkeypatch)
    results = colony.run(24, tol=1e-6)
    assert [len(lanes) for lanes, _ in batches] == [2]
    for member, step in expected.items():
        actual = results[member].require_converged()
        np.testing.assert_allclose(actual.messages, step.state.messages)
        assert ledger(engine, actual) == pytest.approx(ledger(engine, step.state))


def test_coprime_hold_costs_and_carry_growth():
    periods = (101, 103, 107, 109, 113, 127, 131, 137, 139, 149)
    assert math.lcm(*periods) > 2**63
    sizes = []
    for n in (2, 3, 10):
        t, a = _windows(n=n)(past=1, steps=1)
        rates = [Rate(p, 1) for p in periods[:n]]
        sources = [EventSource(f"s{i}", f"actual{i}") for i in range(n)]
        parts = [Component(f"c{i}", (s.name,), mode="held", sense=r, infer=r)
                 for i, (s, r) in enumerate(zip(sources, rates, strict=True))]
        parts[-1] = replace(parts[-1], command="z", renew=rates[-1])
        t.clock = ClockSpec(sources, "applied", parts)
        engine = Engine.from_template(t, arrays=a)
        cursor, state = TickCursor(), engine.init_state()
        held, fires = {}, np.zeros(n, dtype=int)
        carry = []
        for tick in range(1, 2101):
            due = [i for i, p in enumerate(periods[:n]) if (tick-1) % p == 0]
            events = [packet(f"s{i}", tick, (i+tick) % 2) for i in due]
            step = engine.run_tick(state, cursor, 32, events=events, execution=Execution(1, 0))
            state, cursor = step.result.require_converged(), step.cursor
            assert step.phases.infer == tuple(f"c{i}" for i in due)
            assert len(cursor.receipts) == n and len(cursor.phase.commands) == 1
            for i in due:
                held[i] = (i+tick) % 2
                fires[i] += 1
            if n-1 in due:
                weights = (a["B"][0] @ a["d"]) * a["A"][list(held.values())].prod(axis=0)
                command = int(weights.argmax())
            assert step.commands == {"z": command}
            if tick in (21, 2100):
                size = sum(x.nbytes for x in jax.tree.leaves(state))
                size += len(json.dumps(cursor.checkpoint(t.clock))) + len(json.dumps(t.clock.document()))
                carry.append(size)
                if tick == 21:
                    cursor = round_trip(cursor, t.clock)
                    start = perf_counter()
        seconds = perf_counter() - start
        np.testing.assert_array_equal(fires, [1+2099//p for p in periods[:n]])
        # Only decimal timestamp and sequence fields grow between horizons.
        assert abs(carry[1] - carry[0]) <= 12*n + 8
        sizes.append(max(carry))
        print(n, "components, us/warm tick, retained bytes", 1e6*seconds/(2100-21), carry)
    assert sizes[2] <= 5*sizes[0] and sizes[1]*2 <= 3*sizes[0]
