"""Hold a slow option and replan a bounded primitive on shared clocks."""

import jax
import numpy as np
import pytest

from cffg import Learnables, RunStatus
from cffg.core import Execution
from cffg.vm.ticks import resume_learning
from switched_options_fixture import (
    GAINS, GOALS, K, OPTIONS, PRIOR, _belief, _model, _plan_check, load_pair, write_pair,
)
from switched_options_reference import assimilate, plan, project
from test_regime_learning import _augmented
from test_clock import packet


@pytest.mark.slow
def test_hundred_holds_retain_one_boundary(tmp_path):
    with jax.enable_x64(False):
        paths = write_pair(tmp_path)
        agent = load_pair(paths, x64=False)
        sizes = []
        records = set()
        for tick in range(1, 2401):
            decision = agent.propose()
            assert decision.option_held == ((tick - 1) % 24 != 0)
            assert decision.status is RunStatus.CONVERGED and not decision.held
            assert -1. < decision.command[0] < 1.
            assert len(agent.last_conditional_plans) == 2
            cue = tick % 24 == 8
            events = [packet("measurement", tick, [(-1.)**(tick // 24)])] if cue else []
            action = Execution(decision.option, [.7]) if cue else decision.action
            agent.observe(action, events=events)
            assert len(agent.cursor.receipts) <= 1
            assert len(agent.cursor.phase.deferred) <= 2
            assert np.isfinite(agent.filter_energy)
            if tick % 24 == 12:
                snapshot = tmp_path / "rolling.npz"
                agent.checkpoint(snapshot)
                with np.load(snapshot) as record:
                    sizes.append(len(str(record["metadata"])))
                    records.add(tuple(sorted((k, record[k].shape) for k in record.files)))
                if tick in (12, 1212, 2388):
                    agent = load_pair(paths, x64=False)
                    agent.restore(snapshot)
            if tick % 24 == 0:
                assert agent.decision_due and not agent.cursor.phase.deferred
        assert agent.tick == 2400 and len(records) == 1
        # Numeric spellings can change, while receipts and carried arrays stay bounded.
        assert max(sizes) < 2 * min(sizes)
        counts = agent.learnables.params["dynamics"]["nu"]
        assert counts.sum() == pytest.approx(8. + 100, abs=.002)


def _restart(paths, agent, snapshot, x64):
    agent.checkpoint(snapshot)
    restored = load_pair(paths, x64=x64, seed=991)
    restored.restore(snapshot)
    # Boundary identity includes the random state, even on deterministic actions.
    assert restored.boundary() == agent.boundary()
    assert restored.cursor == agent.cursor
    assert _belief(restored) == _belief(agent)
    np.testing.assert_equal(restored.learnables.state_dict(), agent.learnables.state_dict())
    return restored


@pytest.mark.parametrize("x64", [False, pytest.param(True, marks=pytest.mark.slow)])
def test_revealing_override_publication_and_replanning(tmp_path, x64, monkeypatch):
    with jax.enable_x64(x64):
        tol = 2.e-3 if not x64 else 5.e-6
        paths = write_pair(tmp_path)
        agent = load_pair(paths, x64=x64)
        model = _model(agent.learnables)
        initial = [(p, i, 0., 1.) for i, p in enumerate(PRIOR)]
        belief = initial
        start = _augmented(agent.learnables.params["dynamics"])
        expected_counts = 20.*K
        stats = np.zeros_like(start)
        snapshot = tmp_path / "before.npz"
        commands = []
        for tick in range(1, 25):
            request = _plan_check(agent, model, belief, None if tick == 1 else "up", tol)
            assert request.option == "up"
            commands.append(request.command[0])
            reading = -3. if tick == 8 else None
            events = [packet("measurement", tick, [reading])] if reading is not None else []
            execution = Execution(request.option, [.95]) if events else request.action
            u = execution.primitive[0]
            if tick == 8:
                old = agent.boundary()
                stale = packet("measurement", tick, [reading], capture=tick - 1)
                with pytest.raises(ValueError, match="delayed"):
                    agent.observe(execution, events=[stale])
                assert agent.boundary() == old and not agent.cursor.phase.deferred
                # A failed sibling update cannot consume evidence or publish the first owner.
                original = Learnables._fold
                calls = []
                def fail(self, owner, *args, **kwargs):
                    row = original(self, owner, *args, **kwargs)
                    calls.append(owner.name)
                    if len(calls) == 2:
                        raise ValueError("injected owner failure")
                    return row
                with monkeypatch.context() as patch:
                    patch.setattr(Learnables, "_fold", fail)
                    with pytest.raises(ValueError, match="owner failure"):
                        agent.observe(execution, events=events)
                assert set(calls) == {"transition", "dynamics"}
                assert agent.tick == 7 and not agent.cursor.phase.deferred
                agent = _restart(paths, agent, snapshot, x64)
                with pytest.raises(ValueError, match="feedback changed"):
                    agent.observe(request.action, events=events)
            if tick == 12:
                agent = _restart(paths, agent, snapshot, x64)
                assert agent.propose().action == request.action
            updated, fe, counts, observed = assimilate(belief, model, K, u, reading)
            belief = project(updated)
            if events:
                stats += observed
                expected_counts += counts
            agent.observe(execution, events=events)
            assert agent.cursor.execution.primitive == (u,)
            assert agent.cursor.execution.requested == ("up", tuple(request.command))
            assert agent.tick == tick and agent.cursor.remaining == 24 - tick
            assert agent.filter_energy == pytest.approx(fe, abs=tol)
            np.testing.assert_allclose(_belief(agent), belief, atol=tol)
            if events:
                assert agent.regime_belief.probabilities[1] > .99
                receipt = agent.boundary()
                agent.observe(execution, events=events)
                assert agent.boundary() == receipt
            bank = agent.learnables
            staged = resume_learning(bank, agent.cursor)
            np.testing.assert_allclose(staged.params["transition"]["alpha"], expected_counts, atol=tol)
            np.testing.assert_allclose(_augmented(staged.params["dynamics"]), start + stats, atol=tol)
            assert len(agent.cursor.phase.deferred) == (2 if 8 <= tick < 24 else 0)
            np.testing.assert_allclose(bank.params["transition"]["alpha"],
                                       expected_counts if tick == 24 else 20.*K, atol=tol)
            np.testing.assert_allclose(_augmented(bank.params["dynamics"]),
                                       start + stats if tick == 24 else start, atol=tol)
        assert commands[7] > 0 > commands[8]
        fresh = _plan_check(agent, _model(agent.learnables), belief, None, tol)
        assert fresh.option == "down" and fresh.command[0] > 0


@pytest.mark.slow
@pytest.mark.parametrize("hold,gains,cue,next_option,renewed", [
    (1, GAINS, -3., "down", "down"),
    (24, np.ones(2), -3., "up", "down"),
    (24, GAINS, 3., "up", "up"),
])
def test_one_rate_shared_gain_and_retained_option(tmp_path, hold, gains, cue, next_option, renewed):
    agent = load_pair(write_pair(tmp_path, hold=hold, gains=gains))
    belief = [(p, i, 0., 1.) for i, p in enumerate(PRIOR)]
    model = _model(agent.learnables)
    for tick in range(1, 25):
        decision = _plan_check(agent, model, belief, None if (tick-1) % hold == 0 else "up", 1.e-5)
        if tick == 9:
            assert decision.option == next_option
            assert decision.option_held == (hold > 1)
            if gains[0] == gains[1]:
                # The reading moves x, but cannot distinguish two identical gains.
                assert agent.regime_belief.probabilities[1] == pytest.approx(
                    (np.linalg.matrix_power(K, 8) @ PRIOR)[1])
                assert decision.command[0] > 0
            else:
                assert decision.command[0] < 0
        reading = cue if tick == 8 else None
        events = [] if reading is None else [packet("measurement", tick, [reading])]
        action = Execution(decision.option, [.95]) if events else decision.action
        updated = assimilate(belief, model, K, action.primitive[0], reading)[0]
        belief = project(updated)
        agent.observe(action, events=events)
    fresh = _plan_check(agent, _model(agent.learnables), belief, None, 1.e-5)
    assert fresh.option == renewed
    if gains[0] == gains[1]:
        # The applied input taught the plant despite zero transition information.
        frozen = {key: plan(model, GOALS, value, belief)[0] for key, value in OPTIONS.items()}
        assert min(frozen, key=frozen.get) == "up"
        np.testing.assert_array_equal(agent.learnables.params["transition"]["alpha"], 20.*K)
