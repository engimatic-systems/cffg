"""Boundary receipts protect a delayed decision even at an unchanged logical tick."""

from dataclasses import asdict, replace
import json

import jax
import numpy as np
import pytest

from cffg import Engine, RollingAgent, compile_template, save_bundle
from cffg.core import ClockSpec, EventSource, Execution, TickCursor
from test_clock import packet
from test_clock_agents import controller, assert_agents_match
from test_constraint_data import constraint_model
from test_context_planning import controller as period_controller, preference
from test_gaussian_agent import window
from test_two_rate_credit import model


def graph(schedule):
    t, arrays = constraint_model("table", [[0, 1], [1, 0]])
    spec = ClockSpec((EventSource("a", "a"), EventSource("b", "b")))
    return Engine(compile_template(replace(t, clock=spec), arrays=arrays), schedule=schedule)


@pytest.mark.parametrize("schedule,x64", [("flood", False), ("auto", True)])
def test_engine_acceptance_checks_updated_evidence_at_the_same_tick(schedule, x64):
    with jax.enable_x64(x64):
        engine = graph(schedule)
        state, cursor = engine.init_state(), TickCursor()
        start = engine.boundary(state, cursor)
        bad = engine.run_tick(state, cursor, 10, events=[packet("a", 1, 0), packet("b", 1, 0)],
                              expected=start)
        failure = engine.boundary(bad)
        assert failure.status == "proven_impossible" and failure.evidence is None
        assert failure.revision == start.revision
        assert bad.cursor is cursor and bad.state is state
        left = packet("a", 1, 0)
        good = engine.run_tick(state, cursor, 10, events=[left], expected=start)
        first = engine.boundary(good)
        assert first.evidence.mask == (("a", True), ("b", False))
        assert first.evidence.total == pytest.approx(sum(v for _, _, v, _ in first.evidence.owners))
        new = engine.run_tick(good.state, good.cursor, 10, elapsed=0, expected=first,
                              events=[packet("b", 1, 1)])
        now = engine.boundary(new)
        assert first.tick == now.tick and first.cutoff != now.cutoff
        with pytest.raises(ValueError, match="stale"):
            engine.run_tick(new.state, new.cursor, 10, expected=first)
        missing = engine.run_tick(new.state, new.cursor, 10, events=[packet("b", 2, None)],
                                  expected=now)
        assert not any(dict(engine.boundary(missing).evidence.mask).values())


def gaussian(tmp_path):
    plan, filt = tmp_path / "p.cffgz", tmp_path / "f.cffgz"
    save_bundle(plan, *window(True))
    template, arrays = window(False)
    template.clock = ClockSpec((EventSource("sensor", "reading"),))
    save_bundle(filt, template, arrays)
    return RollingAgent.from_bundles(plan, filt)


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
@pytest.mark.parametrize("kind", ("categorical", "gaussian", "period"))
def test_guarded_replay_across_window_types(tmp_path, dtype, kind):
    with jax.enable_x64(dtype is np.float64):
        def build():
            if kind == "categorical":
                return controller(dtype=dtype)
            if kind == "gaussian":
                return gaussian(tmp_path)
            tables = model(dtype)
            return period_controller(tables, preference(dtype),
                                     priors={"B": 4*tables[3], "T": 4*tables[1]})

        item = build()
        preview = {"target": [0.5]} if kind == "gaussian" else {}
        source = {"gaussian": "sensor", "categorical": "left", "period": "reading"}[kind]
        execution = Execution("override", [.75] if kind == "gaussian" else 0)
        events = [packet(source, 1, [.25] if kind == "gaussian" else 1)]
        before = item.boundary()
        item.propose(preview, expected=before)
        after = item.boundary()
        assert before.revision != after.revision and before.cutoff == after.cutoff
        assert after.action_ties or kind == "gaussian"
        path = tmp_path / "checkpoint.npz"
        item.checkpoint(path)
        delayed = build()
        delayed.restore(path)
        assert delayed.boundary() == after
        for runner in (item, delayed):
            for conflict in (before, replace(after, version=True), replace(after, tick=False),
                             replace(after, cutoff="wrong")):
                with pytest.raises(ValueError, match="stale"):
                    runner.observe(execution, events=events, expected=conflict)
                assert runner.boundary() == after
            runner.observe(execution, events=events, expected=after)
            current = runner.boundary()
            assert current.applied == "override" and current.primitive == execution.primitive
            with pytest.raises(ValueError, match="stale"):
                runner.restore(path, expected=after)
            with pytest.raises(ValueError, match="stale"):
                runner.observe(execution, events=events, expected=after)
            assert runner.boundary() == current
            assert current.evidence.total == runner.filter_energy
            assert sum(dict(current.evidence.counts).values()) == 1
            assert current.evidence.owners
        assert item.boundary() == delayed.boundary()
        item.checkpoint(path)
        resumed = build()
        resumed.restore(path)
        assert resumed.boundary() == current
        for runner in (item, resumed):
            runner.propose(preview, expected=current)
            runner.observe(execution, events=[packet(source, 2, None)], expected=runner.boundary())
            facts = runner.boundary().evidence
            assert not any(dict(facts.mask).values())
            assert sum(dict(facts.counts).values()) == int(kind == "period")
        assert item.boundary() == resumed.boundary()
        if kind == "period":
            item.observe(execution, events=[packet(source, 3, 1)])
            previous = item.boundary()
            item.reset_episode(expected=previous)
            new = item.boundary()
            assert (new.applied, new.primitive) == ("override", 0)
            assert new.evidence == previous.evidence and new.episode == 1
            item.checkpoint(path)
            resumed.restore(path)
            assert resumed.boundary() == new


@pytest.mark.slow
@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_bounded_physical_period_carry_through_ten_thousand_ticks(tmp_path, dtype):
    with jax.enable_x64(dtype is np.float64):
        tables = model(dtype)
        period = 7

        def build():
            return period_controller(tables, preference(dtype), period=period)

        agent = build()
        for tick in range(1, 10_001):
            present = tick % 3 != 0
            event = packet("reading", tick, tick % 2 if present else None, episode=agent.cursor.episode)
            agent.observe(tick % 2, events=[event])
            if tick == 17:
                agent.reset_episode()
            if tick == 5_000 or tick % 113 == 0 or tick == 10_000:
                before = agent.boundary()
                start = (tick - 1) // period * period
                assert before.tick == tick and len(before.watermarks) == 1
                assert dict(before.evidence.counts)["reading"] == sum(
                    i % 3 != 0 for i in range(start + 1, tick + 1))
                assert len(json.dumps(asdict(before), allow_nan=False)) < 4096
                if tick == 5_000:
                    path = tmp_path / "resume.npz"
                    agent.checkpoint(path)
                    agent = build()
                    agent.restore(path)
                    assert agent.boundary() == before


def test_failed_attempts_have_no_score_and_keep_the_native_diagnostic():
    from test_runtime_status import categorical_engine
    from cffg.vm.runtime_types import _replace

    engine = categorical_engine(schedule="flood")
    state = engine.init_state()
    for expected, candidate in (
        ("budget_exhausted", state),
        ("diverged", _replace(state, messages=state.messages.at[0].set(np.nan))),
    ):
        step = engine.run_tick(candidate, TickCursor(), 1)
        receipt = engine.boundary(step)
        assert receipt.status == expected and receipt.failure == step.result.failure
        assert receipt.tick == 0 and receipt.evidence is None
        assert step.state is candidate


def test_stale_messages_are_not_a_proof_of_impossible_evidence():
    from test_component_topology import network, bindings

    t, arrays = network(3, link=1., accuracy=1.)
    engine = Engine(compile_template(t, arrays=arrays))
    old = engine.bind_data(engine.init_state(), bindings((1, 1, None)))
    warm = engine.run_tick(old, TickCursor(), 128)
    token = engine.boundary(warm)
    rebind = engine.bind_data(warm.state, bindings((0, 0, None)))
    with pytest.raises(ValueError, match="stale"):
        engine.run_tick(rebind, warm.cursor, 128, expected=token)
    lost = engine.run_tick(rebind, warm.cursor, 128)
    assert engine.boundary(lost).status == "lost_support"


def test_learner_failure_locks_cutoff_before_retry(tmp_path, monkeypatch):
    agent = controller()
    agent.propose()
    old = agent.boundary()
    command = Execution("changed", 1 - old.command)
    readings = [packet("left", 1, 1)]

    def fail(*args, **kwargs):
        raise ValueError("posterior rejected")

    with monkeypatch.context() as faults:
        faults.setattr(agent.learnables, "accumulate", fail)
        with pytest.raises(ValueError, match="posterior rejected"):
            agent.observe(command, events=readings, expected=old)
    locked = agent.boundary()
    assert old.tick == locked.tick and old.cutoff != locked.cutoff
    assert old.beliefs == locked.beliefs
    path = tmp_path / "locked.npz"
    agent.checkpoint(path)
    peer = controller(seed=33)
    peer.restore(path)
    assert locked == peer.boundary()
    with pytest.raises(ValueError, match="stale"):
        peer.observe(command, events=readings, expected=old)
    assert_agents_match(agent, peer)
    for item in (agent, peer):
        item.observe(command, events=readings, expected=locked)
    assert_agents_match(agent, peer)
    assert agent.boundary() == peer.boundary()


def test_old_snapshot_has_unknown_evidence_and_malformed_extension_is_atomic(tmp_path):
    from cffg.core.clock import _digest

    a, b = controller(), controller(seed=456)
    assert a.boundary().revision != b.boundary().revision
    a.observe(1, events=[packet("left", 1, 1)])
    path = tmp_path / "committed.npz"
    a.checkpoint(path)
    with np.load(path) as data:
        payload = dict(data)
    fields = json.loads(str(payload["rolling:boundary"]))
    del fields["digest"]
    fields["version"] = 99
    payload["rolling:boundary"] = np.asarray(json.dumps(dict(fields, digest=_digest(fields))))
    np.savez(path, **payload)
    before = b.boundary()
    with pytest.raises(ValueError, match="boundary"):
        b.restore(path)
    assert b.boundary() == before
    del payload["rolling:boundary"]
    payload["checkpoint_fields"] = np.asarray(json.dumps(sorted(payload)))
    np.savez(path, **payload)
    b.restore(path)
    assert_agents_match(a, b)
    assert b.boundary().evidence is None
    assert b.boundary().cutoff != a.boundary().cutoff


def test_same_tick_cancellation_and_racing_proposals():
    from concurrent.futures import ThreadPoolExecutor

    agent = controller()
    before = agent.boundary()

    def propose(_):
        try:
            return agent.propose(expected=before)
        except ValueError as exc:
            assert "stale" in str(exc)
            return None

    with ThreadPoolExecutor(max_workers=2) as workers:
        assert sum(x is not None for x in workers.map(propose, range(2))) == 1
    selected = agent.boundary()
    agent.abandon(expected=selected)
    with pytest.raises(ValueError, match="stale"):
        agent.propose(expected=before)
    assert before.tick == agent.tick
    control = controller()
    control.propose()
    assert_agents_match(control, agent)


def test_tied_control_exposes_each_maximizer_without_an_extra_draw():
    from cffg.core import Component, Rate

    model, arrays = constraint_model("table", [[0, 1], [1, 0]])
    command = model.ports["a"].variable
    spec = ClockSpec(components=(Component("control", command=command, renew=Rate()),))
    engine = Engine(compile_template(replace(model, clock=spec), arrays=arrays))
    tick = engine.run_tick(engine.init_state(), TickCursor(), 10)
    receipt = engine.boundary(tick)
    assert receipt.action_ties == ((command, (0, 1)),)
    assert dict(receipt.command) == tick.commands == {command: 0}


@pytest.mark.parametrize("x64", [False, True])
def test_singleton_receipt_tracks_disappearance_and_reappearance(x64):
    from test_sensing_information import add_channel, make_engine, prior_model
    from cffg.core import PortRole

    with jax.enable_x64(x64):
        template, arrays = prior_model([.4, .6])
        add_channel(template, arrays, "sole", "query", np.ones((1, 2)), port_role=PortRole.DATA)
        engine = make_engine(template, arrays, np.float64 if x64 else np.float32)
        cursor, state = TickCursor(), engine.init_state()
        previous = None
        for value in (None, 0, None):
            state = engine.bind_data(state, {"sole": value})
            step = engine.run_tick(state, cursor, 8)
            facts = engine.boundary(step)
            assert dict(facts.evidence.mask)["sole"] is (value is not None)
            assert dict(facts.evidence.counts)["sole"] == int(value is not None)
            assert facts.cutoff != previous
            previous = facts.cutoff
            state, cursor = step.state, step.cursor
