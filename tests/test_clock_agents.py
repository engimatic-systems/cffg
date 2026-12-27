"""Window and hierarchy restarts around external delivery and execution."""

from dataclasses import replace

import jax
import numpy as np
import pytest
from test_clock import packet
from test_gaussian_agent import window
from test_goal_rolling import _fields, _windows
from test_hierarchy import tables

from cffg import RollingAgent, RunStatus, save_bundle
from cffg.agents.hierarchy import Hierarchy
from cffg.core import ClockSpec, EventSource, Execution


def controller(*, clocked=True, dtype=np.float64, seed=123):
    priors = {"A": np.array([[8., 2.], [2., 8.]]), "B": np.full((2, 2, 2), 3.)}
    builder = _windows(learn=priors, dtype=dtype)
    plan = builder(past=0, steps=1)
    model, arrays = builder(past=1, steps=1)
    if clocked:
        model.clock = ClockSpec((EventSource("left", "actual0"), EventSource("right", "actual1"),
                                 EventSource("echo", copy_of="left")), action_port="applied")
    return RollingAgent.from_templates(plan=plan, filter=(model, arrays), bindings=_fields(2),
                                       learn=tuple(priors), priors=priors, seed=seed, select="sample")


def assert_agents_match(a, b):
    assert a.rng.bit_generator.state == b.rng.bit_generator.state
    assert (a.tick, a.episode_tick) == (b.tick, b.episode_tick)
    for key in ("belief", "counts", "b_counts"):
        np.testing.assert_array_equal(getattr(a, key), getattr(b, key))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_restart_before_request_and_after_override_and_retry(tmp_path, dtype):
    def start():
        return controller(dtype=dtype, seed=999)

    path = tmp_path / "repeat.npz"
    ref, live, restored = controller(clocked=False, dtype=dtype), controller(dtype=dtype), start()
    live.checkpoint(path)
    restored.restore(path)
    requested = live.act()
    assert requested == ref.act() == restored.act()
    live.checkpoint(path)
    restored = start()
    restored.restore(path)
    assert restored.act() == requested
    left = packet("left", 1, 1)
    command = Execution("alternate", 1 - requested)
    with pytest.raises(ValueError):
        live.observe(command, events=[left, packet("right", 1, 5)])
    assert_agents_match(live, restored)
    assert live.cursor == restored.cursor
    ref.observe(command.primitive, {"s0": 1})
    for a in (live, restored):
        a.observe(command, events=[left])
        assert_agents_match(a, ref)
        np.testing.assert_array_equal(a.last_filter_result.free_energies,
                                      ref.last_filter_result.free_energies)
        assert a.cursor.execution == replace(command, requested=requested)
    live.checkpoint(path)
    restored = start()
    restored.restore(path)
    restored.observe(command, events=[left])
    assert_agents_match(restored, ref)
    assert live.cursor == restored.cursor == restored._progress.cursor
    assert live.filter_energy == restored.filter_energy == ref.filter_energy
    assert ref.act() == live.act() == restored.act()
    for a in (live, restored):
        a.observe(command, events=[left])
        a.observe(1, events=[packet("echo", 2, 1, capture=1, origin=left.id)])
    ref.observe(1, {})
    assert_agents_match(live, ref)
    assert_agents_match(restored, ref)
    live.reset_episode()
    live.checkpoint(path)
    restored.restore(path)
    assert restored.cursor.episode == 1
    with pytest.raises(ValueError, match="episode"):
        restored.observe(1, events=[left])
    restored.observe(1, events=[packet("left", 3, 1, seq=1, episode=1)])
    assert restored._progress.ticks == 1 and restored._progress.cursor == restored.cursor


@pytest.mark.parametrize("x64", [False, True])
def test_gaussian_request_and_applied_primitive_are_distinct_on_replay(tmp_path, x64):
    with jax.enable_x64(x64):
        plan, filt = tmp_path / "p.cffgz", tmp_path / "f.cffgz"
        save_bundle(plan, *window(True))
        model, arrays = window(False)
        model.clock = ClockSpec((EventSource("sensor", "reading"),))
        save_bundle(filt, model, arrays)
        a, b = (RollingAgent.from_gaussian_bundles(plan, filt) for _ in range(2))
        path = tmp_path / "restore.npz"
        preview = {"target": [0.5]}
        request = a.propose(preview)
        a.checkpoint(path)
        b.restore(path)
        np.testing.assert_array_equal(request.command, b.propose(preview).command)
        command = Execution("changed", [0.75])
        event = packet("sensor", 1, np.array([0.25]))
        for agent in (a, b):
            agent.observe(command, tick=0, events=[event])
            assert agent.cursor.execution.requested == tuple(request.command)
            assert agent.cursor.execution.primitive == (0.75,)
        assert a.filter_energy == b.filter_energy
        a.checkpoint(path)
        b.restore(path)
        b.observe(command, tick=0, events=[event])
        assert a.cursor == b.cursor
        assert a.filter_energy == b.filter_energy
        for x, y in zip(a.belief, b.belief, strict=True):
            np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(a.propose(preview).command, b.propose(preview).command)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_two_rate_restart_preview_budget_and_replay(tmp_path, dtype):
    clock = ClockSpec((EventSource("sensor", "reading"),))
    reference = Hierarchy.from_tables(*tables(dtype), thickness=2)
    timed = Hierarchy.from_tables(*tables(dtype), thickness=2, clock=clock)
    for tick, value in enumerate([1, None, 0, 0], 1):
        expected = reference.step(value)
        events = [packet("sensor", tick, value)]
        preview = timed.preview(events=events)
        assert preview.free_energy == expected.free_energy
        exhausted = timed.step(events=events, parent_budget=0)
        assert exhausted.status is RunStatus.BUDGET_EXHAUSTED and timed.cursor.tick == tick - 1
        result = timed.step(events=events)
        assert result.free_energy == expected.free_energy
        assert result.period_complete == expected.period_complete
        np.testing.assert_array_equal(result.joint, expected.joint)
        path = tmp_path / "restart.cffgz"
        timed.save_bundle(path)
        timed = Hierarchy.load_bundle(path)
        assert timed.step(events=events) is None
        assert timed.cursor.tick == tick and timed.parent_periods == tick // 2
        for key in ("current_joint", "parent_statistics", "child_statistics"):
            np.testing.assert_array_equal(getattr(timed, key), getattr(reference, key))
