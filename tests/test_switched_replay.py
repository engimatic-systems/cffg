"""Enumerated switching paths, signed projected owners and simulator-free replay."""

import json

import numpy as np
import pytest

from cffg import RunStatus
from cffg.core import Execution
from cffg.vm.ticks import resume_learning
from switched_options_fixture import PRIOR, _belief, _model, _plan_check, load_pair, write_pair
from switched_options_reference import assimilate, project
from test_regime_learning import _augmented
from test_clock import packet


def _filter_terms(agent, prior, kernel, joint, expected, tol):
    receipt = agent.boundary()
    assert receipt.status == RunStatus.CONVERGED.value
    evidence = receipt.evidence
    assert evidence.objective == "projected"
    assert evidence.total == pytest.approx(expected, abs=tol)
    assert sum(r[2] for r in evidence.owners) == pytest.approx(expected, abs=tol)
    kl, = (value for kind, owner, value, _ in evidence.owners
           if kind == "regime_kl" and owner == "jump")
    predicted = np.zeros_like(joint)
    for p, i, *_ in prior:
        predicted[:, i] += p * kernel[:, i]
    live = joint > 0
    target = np.sum(joint[live] * np.log(joint[live] / predicted[live]))
    assert kl == pytest.approx(target, abs=tol)


def test_switching_path_enumeration_and_simulator_free_replay(tmp_path):
    from zipfile import ZipFile

    matrix = np.array([[.72, .2], [.28, .8]])
    windows = write_pair(tmp_path, kernel=matrix, commit=3)
    tape = [(.9, .6), (-.7, -.2), (.9, 1.5)]
    archive = tmp_path / "switch.zip"
    with ZipFile(archive, "w") as z:
        for path in windows:
            z.write(path, path.name)
        z.writestr("events.json", json.dumps(tape, allow_nan=False))
    agent = load_pair(windows)
    model = _model(agent.learnables)
    prior = _augmented(agent.learnables.params["dynamics"])
    counts, stats = 20.*matrix, np.zeros_like(prior)
    paths = belief = [(p, i, 0., 1.) for i, p in enumerate(PRIOR)]
    history = []
    for tick, (control, reading) in enumerate(tape, 1):
        proposal = _plan_check(agent, model, belief, None if tick == 1 else "up", 5.e-6)
        agent.observe(Execution(proposal.option, [control]),
                      events=[packet("measurement", tick, [reading])])
        paths, exact, _, full = assimilate(paths, model, matrix, control, reading)
        updated, score, credit, observed = assimilate(belief, model, matrix, control, reading)
        assert len(paths) == 2**(tick + 1)
        _filter_terms(agent, belief, matrix, credit, score, 5.e-7)
        belief = project(updated)
        np.testing.assert_allclose(_belief(agent), belief, atol=5.e-7)
        if tick <= 2:
            assert score == pytest.approx(exact, abs=1.e-12)
            np.testing.assert_allclose(observed, full, atol=1.e-12)
        else:
            # The first histories with distinct continuous posteriors merged at tick two.
            assert abs(agent.filter_energy - exact) > 3.e-5
            assert np.max(np.abs(observed - full)) > 2.e-4
        counts += credit
        stats += observed
        staged = resume_learning(agent.learnables, agent.cursor)
        assert bool(agent.cursor.phase.deferred) == (tick < 3)
        np.testing.assert_allclose(staged.params["transition"]["alpha"], counts, atol=5.e-7)
        np.testing.assert_allclose(_augmented(staged.params["dynamics"]), prior + stats, atol=5.e-7)
        history.append((proposal.action, agent.boundary()))
    replay = tmp_path / "replay"
    replay.mkdir()
    with ZipFile(archive) as z:
        windows = (replay / "plan.cffgz", replay / "filter.cffgz")
        for path in windows:
            path.write_bytes(z.read(path.name))
        events = json.loads(z.read("events.json"))
    fresh = load_pair(windows)
    for tick, (control, reading) in enumerate(events, 1):
        action = fresh.propose().action
        fresh.observe(Execution(action.applied, [control]),
                      events=[packet("measurement", tick, [reading])])
        assert (action, fresh.boundary()) == history[tick - 1]
    np.testing.assert_equal(fresh.learnables.state_dict(), agent.learnables.state_dict())


def test_impossible_mode_and_vacuous_reading(tmp_path):
    kernel = np.eye(2)
    agent = load_pair(write_pair(tmp_path, kernel=kernel, masses=(1., 0.), commit=2))
    before = agent.learnables.state_dict()
    model = _model(agent.learnables)
    belief = [(1., 0, 0., 1.)]
    for tick, y in enumerate((None, -3.), 1):
        decision = _plan_check(agent, model, belief, None if tick == 1 else "up", 5.e-6)
        assert len(agent.last_conditional_plans) == 1
        events = [packet("measurement", tick, None if y is None else [y])]
        agent.observe(decision.action, events=events)
        updated, score, counts, _ = assimilate(belief, model, kernel, decision.command[0], y)
        _filter_terms(agent, belief, kernel, counts, score, 5.e-7)
        belief = project(updated)
        assert np.isneginf(agent.regime_belief.log_weights[1])
        if y is None:
            assert agent.filter_energy == pytest.approx(0., abs=5.e-7)
            assert not agent.cursor.phase.deferred
            np.testing.assert_equal(agent.learnables.state_dict(), before)
    np.testing.assert_array_equal(agent.learnables.params["transition"]["alpha"], 20.*kernel)
    np.testing.assert_allclose(agent.learnables.params["dynamics"]["nu"], [5., 4.])
