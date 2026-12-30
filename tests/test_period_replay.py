"""Freeze the D16 observer against the scheduled rolling path."""

from dataclasses import fields
import os

import jax
import numpy as np
import pytest

from cffg import RunStatus
from cffg.agents.hierarchy import Hierarchy
from cffg.core import Event, EventId, Execution

from test_context_planning import controller, preference
from test_goal_hyperprior import _arrays, _model
from test_two_rate_credit import model, packet


def compare(agent, reference, expected):
    actual = agent.last_filter_result
    assert actual.status is expected.status is RunStatus.CONVERGED
    assert actual.ledger == expected.ledger
    assert len(fields(actual.ledger)) == 7
    assert actual.period_complete == expected.period_complete
    assert agent.filter_energy == expected.free_energy
    assert agent.cursor == reference.cursor
    assert agent.credit_totals == reference.credit_totals
    np.testing.assert_array_equal(actual.joint, expected.joint)
    np.testing.assert_array_equal(actual.log_cavity, expected.log_cavity)
    np.testing.assert_array_equal(agent.current_joint, reference.current_joint)
    for new, old in zip(actual.credit, expected.credit, strict=True):
        for item in fields(old):
            np.testing.assert_array_equal(getattr(new, item.name), getattr(old, item.name))
    for key, array in reference.concentrations.items():
        np.testing.assert_array_equal(agent.concentrations[key], array)


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_complete_period_across_goal_and_checkpoint_boundaries(dtype, tmp_path):
    with jax.enable_x64(dtype is np.float64):
        _, t, d, b, a = model(dtype)
        tables = (np.array([1., 0.], dtype=dtype), t, d, b, a)
        prefs = preference(dtype)
        counts = {"B": 4*b, "T": 4*t}
        goals = _model(), {k: v.astype(dtype) for k, v in _arrays().items()}
        period = 200
        agent_file = tmp_path/"rolling.npz"
        oracle_file = tmp_path/"observer.cffgz"

        def start():
            return controller(tables, prefs, period=period, priors=counts, goal_window=goals, n_sweeps=100)

        reference = Hierarchy.from_tables(
            *tables, thickness=period, credit_lag=2, priors=counts, preference=prefs, goal_window=goals)
        agent = start()
        agent.propose()
        agent.abandon(executed=False)
        agent.checkpoint(agent_file)
        agent = start()
        agent.restore(agent_file)
        for tick in range(1, period+3):
            u = tick % 2
            reading = None if tick in (2, period + 1) else (tick // 3) % 2
            request = None
            if tick in (1, 101, period, period + 2):
                reference.plan_goals(100).require_converged()
                prediction = reference.forecast().require_converged()
                decision = agent.propose()
                request = decision.command
                np.testing.assert_array_equal(prediction.probabilities, decision.probabilities)
                assert decision.free_energy == prediction.free_energy
                if tick == 101:
                    agent.checkpoint(agent_file)
                    agent = start()
                    agent.restore(agent_file)
                    assert agent.propose().command == request
            args = packet(tick, u, reading, request)
            expected = reference.step(**args).require_converged()
            agent.observe(u, events=args["events"])
            compare(agent, reference, expected)
            if tick in (25, period + 1):
                agent.checkpoint(agent_file)
                reference.save_bundle(oracle_file)
                reference = Hierarchy.load_bundle(oracle_file)
                agent = start()
                agent.restore(agent_file)
                np.testing.assert_array_equal(agent.forecast().terms, reference.forecast().terms)
            if tick <= period:
                assert (expected.joint[1] == 0).all()
            if tick in (period, period + 1):
                assert agent.credit_totals["T"] == (1, 0, 0)
        assert agent.credit_totals["T"] == (1, 1, 0)
        original = agent.goal_priors["Cc"]
        np.testing.assert_array_equal(original, goals[1]["Cc"])
        agent.checkpoint(agent_file)
        agent = start()
        agent.restore(agent_file)
        assert reference.finish_episode()
        joint = agent.reset_episode()
        np.testing.assert_array_equal(joint, reference.current_joint)
        np.testing.assert_array_equal(agent.goal_priors["Cc"], reference.goal_priors["Cc"])
        assert agent.goal_priors["Cc"].sum() > original.sum()
        assert agent.tick == period+2 and agent.episode_tick == 0
        agent.checkpoint(agent_file)
        restored = start()
        restored.restore(agent_file)
        event = Event(EventId("reading", 1, 1), agent.tick+1, agent.tick+1, 0)
        for h in (agent, restored):
            h.observe(Execution(0, 0), events=[event])
            assert h.episode_tick == 1
            np.testing.assert_array_equal(h.goal_priors["Cc"], reference.goal_priors["Cc"])
        np.testing.assert_array_equal(agent.current_joint, restored.current_joint)


def test_archived_controlled_model_without_scheduled_components(tmp_path, monkeypatch):
    from cffg.core import ClockSpec, EventSource
    clock = ClockSpec((EventSource("reading", "reading"),), "applied")
    h = Hierarchy.from_tables(*model(float), thickness=2, clock=clock)
    h.step(**packet(1, 0, 0))
    assert h.checkpoint()["version"] == 3
    path = tmp_path/"prior.cffgz"
    h.save_bundle(path)
    before = path.read_bytes()
    expected = h.step(**packet(2, 1, 0))
    with monkeypatch.context() as patch:
        publish = os.replace

        def failed(staged, destination):
            if destination == path:
                raise OSError("injected publish failure")
            publish(staged, destination)

        patch.setattr(os, "replace", failed)
        with pytest.raises(OSError, match="publish"):
            h.save_bundle(path)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]
    loaded = Hierarchy.load_bundle(path)
    assert loaded.step(**packet(2, 1, 0)).ledger == expected.ledger
