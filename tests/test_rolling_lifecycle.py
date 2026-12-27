"""Rolling decisions and atomic checkpoint publication across window types."""

import json
from pathlib import Path

import numpy as np
import pytest
from test_agent import fresh
from test_gaussian_agent import bundles

from cffg import RollingAgent
from cffg.kernels import neural_artifacts


@pytest.mark.parametrize("gaussian", [False, True])
@pytest.mark.parametrize("failure", ["partial", "disk", "before", "after"])
def test_atomic_checkpoint_is_always_complete(tmp_path, monkeypatch, gaussian, failure):
    paths = bundles(tmp_path) if gaussian else None

    def make():
        return RollingAgent.from_bundles(*paths) if gaussian else fresh()[1]

    a = make()
    path = tmp_path / "latest.npz"
    a.checkpoint(path)
    original = path.read_bytes()
    if gaussian:
        a.propose({"target": [.5]})
        a.observe([.4], [.3], tick=0)
    else:
        a.observe(1, 1)
    publish, save = neural_artifacts.os.replace, np.savez_compressed

    def replace_file(staged, destination):
        assert Path(staged).parent == path.parent
        if failure == "after":
            publish(staged, destination)
        raise InterruptedError(failure)

    def incomplete(stream, **payload):
        if failure == "disk":
            stream.write(b"partial")
            raise OSError("disk full")
        payload.pop(next(iter(payload)))
        save(stream, **payload)

    inventory = set(tmp_path.iterdir())
    with monkeypatch.context() as patch:
        if failure in {"partial", "disk"}:
            patch.setattr(neural_artifacts.np, "savez_compressed", incomplete)
        else:
            patch.setattr(neural_artifacts.os, "replace", replace_file)
        with pytest.raises((ValueError, OSError), match="disk full|inventory|before|after"):
            a.checkpoint(path)
    assert set(tmp_path.iterdir()) == inventory
    assert (path.read_bytes() == original) == (failure != "after")
    b = make()
    b.restore(path)
    assert b.tick == int(failure == "after")
    assert a.tick == 1
    if failure == "after":
        if gaussian:
            for left, right in zip(a.belief, b.belief, strict=True):
                np.testing.assert_array_equal(left, right)
        else:
            np.testing.assert_array_equal(b.belief, a.belief)


def mutate_gaussian(path, edit):
    from cffg.agents._gaussian_agent_checkpoint import _digest

    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    meta = json.loads(str(arrays.pop("metadata")))
    meta.pop("digest")
    edit(meta)
    meta["digest"] = _digest(meta, arrays)
    np.savez(path, **arrays, metadata=json.dumps(meta))


@pytest.mark.parametrize("version", (4, 7))
def test_implicit_hybrid_limits_and_historical_dispatch(tmp_path, monkeypatch, version):
    from test_hybrid_rolling_agent import pair
    from cffg.vm import hybrid_goal_planning as hybrid

    paths, _ = pair(tmp_path, habit=(.5, .5), learning=False)
    a, b = (RollingAgent.from_bundles(*paths, select="sample", seed=22) for _ in range(2))
    preview = {"goal": [1.]}
    requested = a.propose(preview)
    path = tmp_path / "old.npz"
    a.checkpoint(path)

    def historical(meta):
        meta.pop("limits")
        if version == 4:
            meta["version"] = 4
            meta.pop("planning_dispatch")

    mutate_gaussian(path, historical)
    with monkeypatch.context() as patch:
        patch.setattr(hybrid, "_DEFAULT_MAX_PATHS", 99)
        with pytest.raises(ValueError, match="implicit defaults"):
            b.restore(path)
    assert b.tick == 0 and b._pending is None
    b.restore(path)
    recovered = b.propose(preview)
    assert recovered.planner == requested.planner and recovered.command == requested.command
    assert recovered.solver_dispatch.effective_mode == requested.planner
    for agent in (a, b):
        agent.observe(1, None, tick=0)
    assert a.propose(preview).command == b.propose(preview).command
    assert a._rng.bit_generator.state == b._rng.bit_generator.state


def test_missing_and_null_are_distinct_in_named_checkpoint(tmp_path):
    from test_gaussian_rolling_goals import _windows

    paths, bindings, _ = _windows(tmp_path)
    a = RollingAgent.from_bundles(*paths, bindings=bindings)
    path = tmp_path / "named.npz"
    a.checkpoint(path)
    a.restore(path)
    mutate_gaussian(path, lambda meta: meta.pop("last_progress"))
    with pytest.raises(ValueError, match="inventory"):
        a.restore(path)
    assert a.tick == 0 and a._pending is None


def test_binding_identities_match_pre_unification_snapshots(tmp_path):
    from test_clock_agents import controller
    from test_gaussian_rolling_goals import _preferences, _windows

    assert controller()._feedback.identity == (
        "bda48ea5f9d9476856104e776eff3787fe7fcd19ccb8b9037345e212b7fdff60"
    )
    paths, bindings, _ = _windows(tmp_path)
    agent = RollingAgent.from_bundles(*paths, bindings=bindings, goals=_preferences())
    assert agent._bindings.identity == {
        n: dict(data=port, domain=("gaussian", 1), edges=(edge,), generators=((sensor, "out"),),
                labels=None, role="predicted_observation", units=None)
        for n, port, edge, sensor in (("a", "reading", "y", "sensor"),
                                      ("b", "second", "second_y", "second_sensor"))
    }


@pytest.mark.parametrize("gaussian", [False, True])
def test_cancel_reconcile_and_resume_through_one_public_type(tmp_path, gaussian):
    from test_clock_agents import controller

    paths = bundles(tmp_path) if gaussian else None
    preview = {"target": [.5]} if gaussian else {}
    applied, readings = ([.3], [.5]) if gaussian else (1, {"s0": 1})

    def start():
        return RollingAgent.from_bundles(*paths) if gaussian else controller(clocked=False)

    a, b, control = start(), start(), start()
    assert isinstance(a, RollingAgent)
    first = a.propose(preview)
    control.propose(preview)
    if gaussian:
        first.command[:] = np.nan
    else:
        first.probabilities[:] = np.nan
    np.testing.assert_array_equal(a.act(preview), control.act(preview))
    a.abandon()
    control.abandon()
    assert a.tick == a.episode_tick == 0
    if not gaussian:
        assert a.rng.bit_generator.state == control.rng.bit_generator.state
    requested = a.propose(preview)
    np.testing.assert_array_equal(requested.command, control.propose(preview).command)
    with pytest.raises(ValueError, match="reconcile"):
        a.observe(None, readings)
    path = tmp_path / "interrupted.npz"
    a.checkpoint(path)
    b.restore(path)
    for agent in (a, b):
        with pytest.raises(ValueError, match="reconcile"):
            agent.abandon()
        with pytest.raises(ValueError, match="reconcile"):
            agent.propose(preview)
        with pytest.raises(ValueError, match="outstanding"):
            agent.reset_episode()
        with pytest.raises(ValueError, match="reconcile"):
            agent.restore(path)
    for agent in (control, a, b):
        agent.observe(applied=applied, readings=readings, tick=0)
    for agent in (a, b):
        assert agent.tick == 1
        for left, right in zip(agent.belief, control.belief, strict=True):
            np.testing.assert_array_equal(left, right)
        np.testing.assert_array_equal(agent.propose(preview).command, control.propose(preview).command)
        with pytest.raises(ValueError, match="reconcile"):
            agent.abandon(executed=None)
        agent.abandon(executed=False)
        assert agent.tick == 1


def test_external_exception_and_bad_feedback_cannot_drop_execution():
    from test_clock_agents import controller

    agent = controller(clocked=False)
    calls = []

    def interrupted(action):
        calls.append(action)
        raise OSError("lost response")

    with pytest.raises(OSError, match="lost response"):
        agent.step(interrupted)
    with pytest.raises(ValueError, match="reconcile"):
        agent.step(interrupted)
    assert len(calls) == 1 and agent.tick == 0
    with pytest.raises(ValueError, match="categorical index"):
        agent.observe(calls[0], {"s0": 10})
    with pytest.raises(ValueError, match="applied"):
        agent.abandon(executed=False)
    agent.observe(calls[0], {})
    assert agent.tick == 1


def test_locked_feedback_survives_learner_failure_and_restart(tmp_path, monkeypatch):
    from test_clock_agents import controller, assert_agents_match
    from test_clock import packet

    agent, restored, control = controller(), controller(seed=73), controller()
    decision = agent.propose()
    assert control.propose().command == decision.command
    event = packet("left", 1, 1)
    actual = 1 - decision.command

    def reject(*args, **kwargs):
        raise ValueError("bad posterior")

    with monkeypatch.context() as fault:
        fault.setattr(agent.learnables, "accumulate", reject)
        with pytest.raises(ValueError, match="bad posterior"):
            agent.observe(actual, events=[event])
    assert_agents_match(agent, control)
    path = tmp_path / "locked.npz"
    agent.checkpoint(path)
    restored.restore(path)
    for item in (agent, restored):
        with pytest.raises(ValueError, match="applied"):
            item.abandon()
        with pytest.raises(ValueError, match="feedback changed"):
            item.observe(decision.command, events=[event])
        with pytest.raises(ValueError, match="feedback changed"):
            item.observe(actual, events=[packet("left", 1, 0)])
        with pytest.raises(ValueError, match="retry applied"):
            item.act()
        with pytest.raises(ValueError, match="retry applied"):
            item.step(lambda _: pytest.fail("double actuation"))
    for item in (agent, restored, control):
        item.observe(actual, events=[event])
        item.observe(actual, events=[event])
    assert agent.tick == 1
    assert_agents_match(agent, restored)
    assert_agents_match(agent, control)
    assert agent.act() == restored.act() == control.act()


def test_cancel_preserves_prior_trial_update_and_discards_only_this_proposal(tmp_path):
    from functools import partial
    from cffg import build_gridworld

    def make():
        return RollingAgent(partial(build_gridworld, k=4), horizon=2, learn_goal=True,
                            initial_goal_counts=np.array([1., 1., 1., 2.]), n_sweeps=100)

    a, b, c = make(), make(), make()
    path = tmp_path / "pending-goal.npz"
    initial = a.goal_counts
    a.propose()
    a.checkpoint(path)
    b.restore(path)
    b.abandon()
    b.reset_episode()
    np.testing.assert_array_equal(initial, b.goal_counts)
    for item in (a, c):
        item.observe(item.propose().command, 0)
    a.propose()
    a.checkpoint(path)
    b.restore(path)
    for item in (a, b):
        item.abandon()
    for item in (a, b, c):
        np.testing.assert_array_equal(item.goal_counts, initial)
        item.reset_episode()
    assert c.goal_counts.sum() > initial.sum()
    np.testing.assert_array_equal(a.goal_counts, c.goal_counts)
    np.testing.assert_array_equal(b.goal_counts, c.goal_counts)


def test_unknown_or_changed_proposal_cannot_mutate_live_state(tmp_path):
    from test_clock_agents import controller, assert_agents_match

    a, b, control = controller(), controller(seed=444), controller(seed=444)
    a.propose()
    path = tmp_path / "proposal.npz"
    a.checkpoint(path)
    with np.load(path, allow_pickle=False) as archive:
        payload = dict(archive)
    proposal = json.loads(str(payload["rolling:proposal"]))
    proposal["command"] = 1 - proposal["command"]
    payload["rolling:proposal"] = np.asarray(json.dumps(proposal))
    np.savez(path, **payload)
    with pytest.raises(ValueError, match="proposal digest"):
        b.restore(path)
    assert_agents_match(b, control)
    assert b.act() == control.act()
    for key in ("rolling:proposal", "rolling:digest", "checkpoint_fields"):
        payload.pop(key)
    payload["checkpoint_fields"] = json.dumps(sorted((*payload, "checkpoint_fields")))
    np.savez(path, **payload)
    b.restore(path)
    assert b.act() == a.act()
    assert b.propose().objective is None
    assert_agents_match(b, a)


@pytest.mark.slow
def test_cancel_spends_only_selection_key_and_reuses_same_mu3_epoch(tmp_path):
    from test_agent_mu3 import make_agent

    a, b = make_agent(select="sample"), make_agent(select="sample")
    a.propose()
    expected = b.act()
    assert a.propose().command == expected
    key = np.asarray(a.planning_key_cursor).copy()
    epoch = a.planning_epoch
    a.abandon()
    assert a.tick == 0 and a.rng.bit_generator.state == b.rng.bit_generator.state
    assert a.propose().command == b.act()
    assert a.planning_epoch == epoch
    np.testing.assert_array_equal(a.planning_key_cursor, key)
    path = tmp_path / "functional.npz"
    a.checkpoint(path)
    resumed = make_agent(select="sample", seed=92)
    resumed.restore(path)
    for agent in (a, resumed):
        np.testing.assert_array_equal(agent.planning_key_cursor, key)
        agent.observe(0, 0)
    b.observe(0, 0)
    assert a.propose().command == resumed.propose().command == b.act()
    np.testing.assert_array_equal(resumed.planning_key_cursor, b.planning_key_cursor)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_impossible_readings_remain_uncommitted_and_retryable(tmp_path, dtype):
    import jax
    from test_goal_rolling import _windows, _fields
    from cffg.vm.engine import InferenceError, RunStatus

    def start():
        def builder(**kwargs):
            t, arrays = _windows(dtype=dtype)(**kwargs)
            arrays["A"] = np.eye(2, dtype=dtype)
            return t, arrays
        return RollingAgent(builder, horizon=1, bindings=_fields(2), select="sample")

    with jax.enable_x64(dtype is np.float64):
        a, b = start(), start()
        a.observe(0, {})
        a.observe(1, {"s0": 1})
        previous = a.belief.copy()
        a.propose()
        impossible = {"s0": 1, "s1": 0}
        with pytest.raises(InferenceError) as error:
            a.observe(0, impossible)
        assert error.value.result.status is RunStatus.INFEASIBLE
        path = tmp_path / "impossible.npz"
        a.checkpoint(path)
        b.restore(path)
        with pytest.raises(InferenceError):
            b.observe(0, impossible)
        with pytest.raises(ValueError, match="feedback changed"):
            b.observe(0, {})
        assert b.tick == a.tick == 2
        np.testing.assert_array_equal(b.belief, previous)


@pytest.mark.slow
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_hundred_tick_trace_with_missing_samples_and_overrides(tmp_path, dtype):
    import jax
    from test_clock_agents import controller, assert_agents_match
    from test_clock import packet

    with jax.enable_x64(dtype is np.float64):
        a, ref = controller(dtype=dtype), controller(dtype=dtype, clocked=False)
        path = tmp_path / "long.npz"
        for i in range(100):
            cmd = ref.act()
            assert a.propose().command == cmd
            if i in (0, 45, 99):
                a.checkpoint(path)
                a = controller(dtype=dtype, seed=991)
                a.restore(path)
                assert a.act() == cmd
            executed = 1 - cmd if i % 7 == 0 else cmd
            observed = i % 3 != 0
            events = [packet("left", i + 1, i % 2)] if observed else []
            ref.observe(executed, {"s0": i % 2} if observed else {})
            a.observe(executed, events=events)
            if events:
                a.observe(executed, events=events)
            assert_agents_match(a, ref)
        assert a.tick == 100 and a.act() == ref.act()


@pytest.mark.slow
@pytest.mark.parametrize("x64", [False, True])
def test_affine_trace_after_cancellation_and_resume_matches_control(tmp_path, x64):
    import jax

    with jax.enable_x64(x64):
        paths = bundles(tmp_path)
        a, ref = (RollingAgent.from_bundles(*paths) for _ in range(2))
        path = tmp_path / "trace.npz"
        for tick in range(100):
            preview = {"target": [np.sin(tick)]}
            command = ref.propose(preview).command
            if tick % 9 == 0:
                a.propose(preview)
                a.abandon()
            np.testing.assert_array_equal(a.act(preview), command)
            if tick in (0, 50, 99):
                a.checkpoint(path)
                a = RollingAgent.from_bundles(*paths)
                a.restore(path)
                np.testing.assert_array_equal(a.propose(preview).command, command)
            actual = command if tick % 3 else [.1]
            sample = [.2] if tick % 5 else None
            live = a.observe(actual, sample, tick=tick)
            expected = ref.observe(actual, sample)
            for left, right in zip(live, expected, strict=True):
                np.testing.assert_array_equal(left, right)
            assert a.filter_energy == ref.filter_energy
        assert a.tick == ref.tick == 100


def test_checkpoint_cannot_turn_an_active_hold_into_a_fresh_decision(tmp_path):
    from dataclasses import replace
    from test_action_intervals import declaration
    from test_gaussian_agent import window
    from cffg import save_bundle
    from cffg.core import Execution

    plan, filt = tmp_path / "plan.cffgz", tmp_path / "filter.cffgz"
    t, arrays = window(False)
    save_bundle(plan, *window(True))
    save_bundle(filt, replace(t, clock=declaration(port="reading", motor=None)), arrays)
    a = RollingAgent.from_bundles(plan, filt)
    preview = {"target": [.2]}
    a.propose(preview)
    a.observe(Execution("middle", [.4]), events=[])
    decision = a.propose(preview)
    assert decision.held
    path = tmp_path / "hold.npz"
    a.checkpoint(path)
    mutate_gaussian(path, lambda m: m.update(held=False, energy=1.0))
    with pytest.raises(ValueError, match="scheduled hold"):
        a.restore(path)
    assert a.propose(preview).held
    assert a.tick == 1 and a.cursor.remaining == 2
