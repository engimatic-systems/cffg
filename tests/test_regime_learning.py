"""Independent Gaussian path sums and natural-statistic checks for joint rolling credit."""

from dataclasses import replace
from math import exp, pi, sqrt

import jax
import numpy as np
import pytest

from cffg import Engine, RollingAgent, save_bundle, set_params
from cffg.core import ClockSpec, Component, EventSource, LearnableSpec, Rate
from cffg.vm.learn import Learnables
from cffg.vm.runtime_types import RunStatus
from cffg.vm.ticks import resume_learning
from switched_affine_fixture import windows
from test_clock import packet

K = np.array([[.8, .3], [.2, .7]])
PREVIEW = {"reading": [1.]}


def _open(folder, *, kernel=K, alpha=None, initial=4., variance=.2, plant=True, own=True, hazard=None,
          masses=(.5, .5), gains=(1., -1.), clock=None):
    paths = folder / "look.cffgz", folder / "read.cffgz"
    for plan, path in zip((True, False), paths, strict=True):
        t, arrays, priors = windows(plan, masses=masses, gains=gains, learn=plant, transition=kernel)
        if not plan:
            t.clock = clock
        hyper = {"dynamics": priors} if plant else {}
        if plan:
            arrays["prior/mean"] = np.array([[-initial], [initial]])
            arrays["prior/cov"] = np.full((2, 1, 1), variance)
        elif own:
            sparse = (kernel == 0).any()
            t.learnables["markov"] = LearnableSpec(
                "markov", "dirichlet", ("jump/matrix",), change_hazard=0. if sparse else hazard
            )
            hyper["markov"] = 10 * kernel if alpha is None else alpha
        bank = Learnables(Engine.from_template(t, arrays=arrays), priors=hyper) if hyper else None
        save_bundle(path, t, arrays, learnables=bank)
    return RollingAgent.from_bundles(*paths, tol=1e-7 if jax.config.jax_enable_x64 else 2e-5)


def _tick(agent, u, observation):
    decision = agent.propose(PREVIEW)
    assert decision.status is RunStatus.CONVERGED
    agent.observe([u], None if observation is None else [observation], tick=decision.tick)
    return decision


def _enumerate(paths, kernel, u, y):
    # Each path retains its own conditional, including after two paths meet.
    joint = np.zeros((2, 2))
    sufficient = np.zeros((2, 4, 4))
    rows = []
    for weight, i, x, v in paths:
        for j, sign in enumerate((1, -1)):
            m = np.array([.5 * x + sign * u, x, u, 1.])
            cov = np.zeros((4, 4))
            cov[:2, :2] = [[.25 * v + .25, .5 * v], [.5 * v, v]]
            total, delta = cov[0, 0] + .5, y - m[0]
            likelihood = exp(-.5 * delta**2 / total) / sqrt(2 * pi * total)
            p = weight * kernel[j, i] * likelihood
            m += cov[:, 0] * delta / total
            cov -= np.outer(cov[:, 0], cov[0]) / total
            joint[j, i] += p
            sufficient[j] += p * (cov + np.outer(m, m))
            rows.append((p, j, m[0], cov[0, 0]))
    z = joint.sum()
    return -np.log(z), joint / z, sufficient / z, [(p / z, *row) for p, *row in rows]


def _augmented(p):
    # Recover the uncentered joint totals from the two centered posterior blocks.
    m, l = p["m"], p["lam"]
    cross = m @ l
    return np.block([[p["psi"] + cross @ m.transpose(0, 2, 1), cross],
                     [cross.transpose(0, 2, 1), l]])


INITIAL = [(.5, 0, -4., .2), (.5, 1, 4., .2)]


@pytest.mark.parametrize("x64", [False, True])
def test_joint_forecast_sibling_rollback_and_locked_restart(tmp_path, monkeypatch, x64):
    with jax.enable_x64(x64):
        tol = 3e-5 if not x64 else 1e-9
        agent, replay = _open(tmp_path), _open(tmp_path)
        table = agent.filter.init_state().params
        with pytest.raises(ValueError, match="learner-owned"):
            set_params(agent.filter, table, {"jump": {"matrix": K}})
        before = agent.learnables.state_dict()
        pending = agent.propose(PREVIEW)
        trace = []
        fold = Learnables._fold

        def fail(self, plan, *args, **kwargs):
            result = fold(self, plan, *args, **kwargs)
            trace.append(plan.name)
            if len(trace) == 2:
                raise ValueError("fault after sibling")
            return result

        with monkeypatch.context() as patch:
            patch.setattr(Learnables, "_fold", fail)
            with pytest.raises(ValueError, match="after sibling"):
                agent.observe([.2], [0.], tick=0)
        assert set(trace) == {"markov", "dynamics"}
        assert agent.filter_energy is None and agent.tick == 0
        for key, value in before.items():
            np.testing.assert_array_equal(agent.learnables.state_dict()[key], value)

        checkpoint = tmp_path / "locked.npz"
        agent.checkpoint(checkpoint)
        replay.restore(checkpoint)
        np.testing.assert_array_equal(replay.propose(PREVIEW).command, pending.command)
        with pytest.raises(ValueError, match="feedback changed"):
            replay.observe([.3], [0.], tick=0)
        energy, joint, stats, _ = _enumerate(INITIAL, K, .2, 0.)
        assert abs(joint - np.outer(joint.sum(1), joint.sum(0))).max() > .19
        proposals = []
        for item in (agent, replay):
            item.observe([.2], [0.], tick=0)
            assert item.filter_energy == pytest.approx(energy, abs=tol)
            bank = item.learnables
            learned = bank.params["dynamics"]
            np.testing.assert_allclose(learned["nu"] - 4., joint.sum(1), atol=tol)
            delta = _augmented(learned) - _augmented(bank.initial_params["dynamics"])
            np.testing.assert_allclose(delta, stats, atol=tol)
            np.testing.assert_allclose(bank.params["markov"]["alpha"] - 10 * K, joint, atol=tol)
            np.testing.assert_allclose(item.regime_belief.probabilities, joint.sum(1), atol=tol)
            # In the exact one-observation mixture only the visited column sees a draw.
            exact = K + (joint - K * joint.sum(0)) / 11
            assert abs(exact - bank.expected("markov")).max() > .0003
            proposals.append(item.propose(PREVIEW))
        a, b = proposals
        np.testing.assert_array_equal(a.command, b.command)
        assert a.free_energy == b.free_energy and a.objective == b.objective == "bfe"
        assert a.status is b.status is RunStatus.CONVERGED


def test_frozen_vs_updated_and_early_merge_vs_unmerged(tmp_path):
    # Fix the plant to isolate projection error from parameter drift.
    alpha = K * [2., 19.]
    learned = _open(tmp_path, plant=False, alpha=alpha)
    frozen = _open(tmp_path, plant=False, own=False)
    first, joint, stat, paths = _enumerate(INITIAL, K, .2, 0.)
    merged = []
    for j, mass in enumerate(joint.sum(1)):
        mean = stat[j, 0, -1] / mass
        merged.append((mass, j, mean, stat[j, 0, 0] / mass - mean**2))
    posterior = (alpha + joint) / (alpha + joint).sum(0)
    exact = _enumerate(paths, K, .5, -2.)[0]
    reported = []
    for agent, kernel in ((frozen, K), (learned, posterior)):
        _tick(agent, .2, 0.)
        assert agent.filter_energy == pytest.approx(first, abs=1e-9)
        expected = _enumerate(merged, kernel, .5, -2.)[0]
        _tick(agent, .5, -2.)
        reported.append(agent.filter_energy)
        assert agent.filter_energy == pytest.approx(expected, abs=1e-9)
    assert abs(exact - reported[0]) > .003
    assert abs(reported[0] - reported[1]) > .001


def test_owner_requires_dedicated_transition_and_matching_support(tmp_path):
    from cffg.core import ModelError, validate

    for blob, sources in (("modes/statistic", None), ("jump/matrix", ()), ("jump/matrix", ("step",))):
        t, _, _ = windows(False)
        t.learnables["illegal"] = LearnableSpec("illegal", "dirichlet", (blob,), sources)
        with pytest.raises(ModelError, match="runtime inputs overlap"):
            validate(t)
    # A dense prior cannot silently reopen forbidden transitions.
    with pytest.raises(ValueError, match="support"):
        _open(tmp_path, kernel=np.eye(2), alpha=np.ones((2, 2)))


def test_only_the_informative_column_updates_on_a_sparse_face(tmp_path):
    kernel = np.array([[.8, 0.], [.2, 1.]])
    agent = _open(tmp_path, kernel=kernel)
    energy, joint, _, _ = _enumerate(INITIAL, kernel, .2, 0.)
    _tick(agent, .2, 0.)
    assert agent.filter_energy == pytest.approx(energy, abs=1e-9)
    increment = agent.learnables.params["markov"]["alpha"] - 10 * kernel
    np.testing.assert_allclose(increment[:, 0], joint[:, 0], atol=1e-9)
    np.testing.assert_array_equal(increment[:, 1], 0.)
    assert joint[:, 1].sum() > .3
    np.testing.assert_allclose(agent.learnables.params["dynamics"]["nu"] - 4., joint.sum(1))


@pytest.mark.parametrize("x64", [False, True])
def test_reset_clock_distinguishes_zero_score_and_missing_observation(tmp_path, x64):
    with jax.enable_x64(x64):
        agent = _open(tmp_path, plant=False, hazard=.2)
        _tick(agent, .2, 0.)
        table = agent.learnables.params["markov"]["alpha"].copy()
        forecast = agent.learnables.predicted_transition_counts("markov")
        assert abs(forecast - table).max() > .01
        _tick(agent, .1, None)
        np.testing.assert_array_equal(agent.learnables.params["markov"]["alpha"], table)
        np.testing.assert_array_equal(agent.learnables.predicted_transition_counts("markov"), forecast)
        # A zero applied control removes the only difference between the
        # conditional sensors given the previous state.
        _tick(agent, 0., .7)
        np.testing.assert_array_equal(agent.learnables.params["markov"]["alpha"], forecast)


def test_source_only_reading_and_dropout_do_not_teach_transition(tmp_path):
    alpha = K * [.5, 40.]
    agent = _open(tmp_path, gains=(1., 1.), alpha=alpha)
    before = agent.learnables.state_dict()
    _tick(agent, .4, None)
    np.testing.assert_allclose(agent.regime_belief.probabilities, K.mean(1), atol=1e-9)
    assert abs(agent.filter_energy) < 1e-9
    for key, value in before.items():
        np.testing.assert_array_equal(agent.learnables.state_dict()[key], value)
    prediction = K @ agent.regime_belief.probabilities
    _tick(agent, .2, -1.)
    # The reading resolves the previous state but has no effect given that state.
    assert abs(agent.regime_belief.probabilities - prediction).max() > .02
    np.testing.assert_array_equal(agent.learnables.params["markov"]["alpha"], alpha)
    assert agent.learnables.params["dynamics"]["nu"].sum() == pytest.approx(9.)


def test_f32_device_tail_survives_sparse_restart(tmp_path, monkeypatch):
    from cffg.agents import regime_filter

    normalize = regime_filter._device_posterior
    device = []

    def capture(*args):
        values = normalize(*args)
        device.append(values[1])
        return values

    monkeypatch.setattr(regime_filter, "_device_posterior", capture)
    with jax.enable_x64(False):
        agent, replay = [_open(tmp_path, kernel=np.eye(2), initial=0., variance=1., plant=False)
                         for _ in range(2)]
        _tick(agent, 8., 8.)
        assert isinstance(device[0], jax.Array) and device[0].dtype == np.float32
        assert device[0][1] == pytest.approx(-128., abs=1e-4)
        assert agent.regime_belief.probabilities[1] == 0.
        prepared = agent._prepared(agent.plan, agent._p, PREVIEW, {})
        row = agent.plan.arena.member_of["modes"].parameter("statistic")
        np.testing.assert_array_equal(prepared.params[row.key][row.index], device[0])
        shifted = replace(agent.regime_belief, means=np.array([[0.], [1e30]], np.float32))
        assert shifted.moments()[1][0, 0] == pytest.approx(.25 + exp(-128.) * 1e60, rel=1e-4)
        checkpoint = tmp_path / "rare.npz"
        agent.checkpoint(checkpoint)
        replay.restore(checkpoint)
        np.testing.assert_array_equal(replay.regime_belief.log_weights, device[0])
        for item in (agent, replay):
            _tick(item, 2., -11.)
            np.testing.assert_allclose(item.regime_belief.probabilities, .5, atol=4e-5)
            np.testing.assert_array_equal(item.learnables.params["markov"]["alpha"], 10 * np.eye(2))


@pytest.mark.slow
@pytest.mark.parametrize("x64", [False, True])
def test_long_changing_weight_sequence(tmp_path, x64):
    with jax.enable_x64(x64):
        agent = _open(tmp_path, initial=0., variance=1.)
        for i in range(100):
            y = None if i % 5 == 0 else (-1.)**(i // 7)
            _tick(agent, .5, y)
            assert np.isfinite(agent.filter_energy)
        bank = agent.learnables.params
        np.testing.assert_allclose(bank["markov"]["alpha"].sum(), 100., atol=1e-4)
        np.testing.assert_allclose(bank["dynamics"]["nu"].sum(), 88., atol=1e-4)


def _trajectory(rows, controls, readings):
    """Condition the complete Gaussian state history under frozen per-tick laws."""
    n = len(rows)
    system = np.eye(n + 1)
    offsets, noise = [0.], [1.]
    for t, ((a, b, c, q), u) in enumerate(zip(rows, controls, strict=True), start=1):
        system[t, t - 1] = -a
        offsets.append(b * u + c)
        noise.append(q)
    transform = np.linalg.solve(system, np.eye(n + 1))
    cov = (transform * noise) @ transform.T
    mean = transform @ offsets
    predictive = cov[1:, 1:] + .5 * np.eye(n)
    error = readings - mean[1:]
    correction = np.linalg.solve(predictive, error)
    score = -.5 * (error @ correction + np.linalg.slogdet(predictive)[1])
    mean += cov[:, 1:] @ correction
    cov -= cov[:, 1:] @ np.linalg.solve(predictive, cov[1:])
    stats = []
    for t, u in enumerate(controls, start=1):
        block = [t, t - 1]
        v = np.r_[mean[block], u, 1.]
        moment = np.outer(v, v)
        moment[:2, :2] += cov[np.ix_(block, block)]
        stats.append(moment)
    return np.stack(stats), score


def test_late_context_cue_separates_immediate_pending_and_smoothing(tmp_path):
    agent = _open(tmp_path, kernel=np.eye(2), initial=0., variance=1.)
    controls, readings = [.2] * 8 + [2.], [0.] * 8 + [2.]
    laws, prefix = [], []
    for t, (u, y) in enumerate(zip(controls, readings, strict=True)):
        bank = agent.learnables
        p = bank.params["dynamics"]
        laws.append(np.c_[p["m"][:, 0], p["psi"][:, 0, 0] / p["nu"]])
        if t == 8:
            immediate = _augmented(p) - _augmented(bank.initial_params["dynamics"])
        _tick(agent, u, y)
        if t < 8:
            moments = [_trajectory(rows, controls[:t + 1], readings[:t + 1])[0][-1]
                       for rows in np.stack(laws).transpose(1, 0, 2)]
            prefix.append(moments)
            np.testing.assert_allclose(agent.regime_belief.probabilities, .5, atol=1e-10)

    paths = [_trajectory(rows, controls, readings) for rows in np.stack(laws).transpose(1, 0, 2)]
    scores = np.array([score for _, score in paths])
    weights = np.exp(scores - np.logaddexp.reduce(scores))
    np.testing.assert_allclose(agent.regime_belief.probabilities, weights, atol=1e-10)
    np.testing.assert_array_equal(agent.learnables.params["markov"]["alpha"], 10 * np.eye(2))
    local = np.sum(prefix, axis=0)
    delayed = weights[:, None, None] * local
    smoothed = np.stack([s[:-1].sum(0) * w for (s, _), w in zip(paths, weights, strict=True)])
    np.testing.assert_allclose(immediate, .5 * local, atol=1e-9)
    assert immediate[0, -1, -1] == pytest.approx(4.)
    assert delayed[0, -1, -1] > 7.999
    # A terminal reweighting changes responsibilities. Only smoothing also
    # revises earlier state/control cross moments within a regime.
    np.testing.assert_allclose([m[0, 0, 2] for m in (immediate, delayed, smoothed)],
                               [.10167539, .20334540, .16681807], atol=1e-7)


@pytest.mark.parametrize("x64", [False, pytest.param(True, marks=pytest.mark.slow)])
def test_independent_delayed_owners_publish_at_missing_boundaries(tmp_path, x64):
    clock = ClockSpec((EventSource("measurement", "reading"),), "applied", (
        Component("sense", ("measurement",)),
        Component("transition", parameters=("markov",), learn=Rate(2)),
        Component("plant", parameters=("dynamics",), learn=Rate(3)),
    ))
    with jax.enable_x64(x64):
        agent = _open(tmp_path, clock=clock)
        tol = 1.e-8 if x64 else 2.e-5
        _, joint, stats, _ = _enumerate(INITIAL, K, .2, 0.)
        baseline = _augmented(agent.learnables.params["dynamics"])
        for tick in range(1, 4):
            events = [packet("measurement", 1, [0.])] if tick == 1 else []
            agent.propose(PREVIEW)
            agent.observe([.2], events=events)
            if events:
                agent.observe([.2], events=events)
            carry = resume_learning(agent.learnables, agent.cursor)
            np.testing.assert_allclose(carry.params["markov"]["alpha"], 10*K + joint, atol=tol)
            np.testing.assert_allclose(_augmented(carry.params["dynamics"]), baseline + stats, atol=tol)
            deployed = agent.learnables.params
            np.testing.assert_allclose(deployed["markov"]["alpha"], 10*K + (tick >= 2)*joint, atol=tol)
            np.testing.assert_allclose(_augmented(deployed["dynamics"]), baseline + (tick >= 3)*stats,
                                       atol=tol)
            path = tmp_path / "staged.npz"
            agent.checkpoint(path)
            agent = _open(tmp_path, clock=clock)
            agent.restore(path)
        assert not agent.cursor.phase.deferred
