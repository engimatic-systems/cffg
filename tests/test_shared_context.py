"""Eliminate a shared context with ordinary observations or a substituted marginal."""

import math

import jax
import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import softmax
from scipy.stats import norm

from cffg import Engine, RollingAgent, RunStatus
from cffg.core import ClockSpec, Component, EventSource, Execution, TerminationGate
from shared_context_fixture import shared_bundles, shared_window
from test_clock import packet


def _condition(mu, cov, index, value, noise):
    v = cov[index, index] + noise
    column = cov[:, index]
    return (mu + column * ((value - mu[index]) / v), cov - np.outer(column, column) / v,
            -norm.logpdf(value, mu[index], np.sqrt(v)))


def _prior(horizon, sign, goal, reading, *, strength=1.):
    # Independent standard noises for [x0, control, x1, ..., xK, goal parent].
    L = np.eye(horizon + 3)
    L[2:, :] *= .5
    L[2, :2] = [.5, 1.]
    for j in range(3, horizon + 2):
        L[j] += L[j - 1] * (sign if j == horizon + 1 else 1.)
    L[-1] += strength * L[-2]
    mu = np.zeros(len(L))
    mu[-1] = -goal
    cov = L @ L.T
    return (mu, cov, 0.) if reading is None else _condition(mu, cov, 2, reading, .5)


def _optimum(prior, factorized):
    # Free parameters of q(w|y) = N(m + k y, exp(t)) for y ~ N(0, V).
    # Minimize E_y KL(q(w|y)||p(w)) + E_q[-log C(y|w)] directly.
    mu, cov, evidence = prior
    f, P, V, R = mu[-1], cov[-1, -1], .125, 4.

    def objective(x):
        m, t, *slope = x
        k = 0. if factorized else slope[0]
        v = np.exp(t)
        kl = .5 * ((v + (m - f)**2 + k*k*V) / P - 1. + np.log(P) - t)
        risk = .5 * (np.log(2*np.pi*R) + (m*m + (1-k)**2*V + v) / R)
        jac = [(m-f)/P + m/R, .5*(v/P - 1. + v/R)]
        if not factorized:
            jac.append(V * (k/P + (k-1)/R))
        return kl + risk, np.asarray(jac)

    res = minimize(objective, np.zeros(2 if factorized else 3), jac=True, tol=1.e-11)
    assert np.linalg.norm(res.jac) < 1.e-7
    m, t, *slope = res.x
    k = 0. if factorized else slope[0]
    v = np.exp(t)
    gain = cov[:, -1] / P
    mean = mu + gain * (m - f)
    variance = cov + np.outer(gain, gain) * (v + k*k*V - P)
    signed = {"parent_negative_entropy": -.5*(np.log(2*np.pi*np.e) + t),
              "goal_risk": -norm.logpdf(m, scale=np.sqrt(R)) + (v + (1-k)**2*V)/(2*R)}
    return mean, variance, evidence + res.fun, signed


def _tilt(priors, costs):
    log_p = np.log(priors)
    def objective(x):
        p = softmax(x)
        local = costs + np.log(p) - log_p
        return p @ local, p * (local - p @ local)
    fit = minimize(objective, log_p, jac=True, tol=1.e-11)
    assert np.linalg.norm(fit.jac) < 2.e-8
    assert np.isfinite(fit.fun)
    return softmax(fit.x), fit.fun


def _first_axis(moments):
    return moments[0][0], moments[1][0, 0]


def _contexts(product):
    signs, targets, p = np.array([1., -1.]), np.array([.25, -2.25]), np.array([.8, .2])
    if product:
        return np.repeat(signs, 2), np.tile(targets, 2), np.outer(p, p).ravel()
    return signs, targets, p


def _solve(folder, *, x64, product=False, factorized=False, horizon=2, reading=None,
           solver="picard", strength=1., sparse=False):
    signs, goals, masses = _contexts(product)
    if sparse:
        masses = np.array([0., 1.])
    paths, _ = shared_bundles(folder, horizon=horizon, signs=signs, goals=goals, masses=masses,
                              gains=np.ones_like(masses), factorized=factorized, strength=strength)
    agent = RollingAgent.from_bundles(*paths, n_sweeps=8*horizon + 60, outer_solver=solver,
                                      tol=1.e-8 if x64 else 2.e-5)
    decision = agent.propose({"reading": None if reading is None else [reading]})
    assert decision.objective == "gfe" and decision.evidence_bound is None
    live = np.flatnonzero(masses)
    rows = [_optimum(_prior(horizon, signs[j], goals[j], reading, strength=strength),
                     factorized) for j in live]
    weights, total = _tilt(masses[live], [r[2] for r in rows])
    tol = 2.e-7 if x64 else 3.e-4
    assert agent.last_plan_result is None
    plans = agent.last_conditional_plans
    assert [p.regime for p in plans] == live.tolist()
    for p, (mean, cov, fe, signed), j, weight in zip(plans, rows, live, weights, strict=True):
        assert np.exp(p.log_prior) == pytest.approx(masses[j], abs=tol)
        assert np.exp(p.log_weight) == pytest.approx(weight, abs=tol)
        assert p.command[0] == pytest.approx(mean[1], abs=tol)
        state = p.result.require_converged()
        ledger = agent.plan.fe_breakdown(state)
        assert ledger.total == pytest.approx(fe, abs=tol)
        assert p.result.free_energies[-1] == pytest.approx(fe, abs=tol)
        owner, = (row for row in ledger.entries if row.owner_kind == "hybrid_gfe")
        for key, value in signed.items():
            assert owner.components[key] == pytest.approx(value, abs=tol)
        assert owner.total == pytest.approx(sum(signed.values()), abs=tol)
        for name, i in (("u", 1), ("carry", 2), (f"x{horizon}", -2), ("w", -1)):
            moments = agent.plan.gaussian_marginal(state, name)
            np.testing.assert_allclose(_first_axis(moments), [mean[i], cov[i, i]], atol=tol)
            if name == "carry":
                # The second coordinate has no preference or observation.
                np.testing.assert_allclose([moments[0][1], moments[1][1, 1]], [0., .5], atol=tol)
    assert math.fsum(p.contribution for p in plans) == pytest.approx(total, abs=tol)
    assert decision.free_energy == pytest.approx(total, abs=tol)
    command = weights @ [r[0][1] for r in rows]
    assert decision.command[0] == pytest.approx(command, abs=tol)
    return agent, command


@pytest.mark.parametrize("x64", [False, pytest.param(True, marks=pytest.mark.slow)])
def test_same_marginals_reverse_the_action_without_the_shared_context(tmp_path, x64):
    with jax.enable_x64(x64):
        joint, command = _solve(tmp_path, x64=x64, solver="auto")
        _, independent = _solve(tmp_path, x64=x64, product=True)
        assert independent < 0 < command
        # Planning doesn't turn a preference into sensor evidence for the filter.
        np.testing.assert_allclose(joint.regime_belief.probabilities, [.8, .2])


@pytest.mark.parametrize("x64", [True, False])
@pytest.mark.parametrize("schedule", ["auto", "flood"])
def test_ordinary_observation_joint_moments_and_component_credit(x64, schedule):
    with jax.enable_x64(x64):
        t, arrays, _ = shared_window(True)
        t.constraints.clear()
        engine = Engine.from_template(t, arrays=arrays, schedule=schedule)
        state = engine.bind_data(engine.init_state(), {"reading": [.6]})
        result = engine.condition_discrete(state, budget=2)
        assert result.status is RunStatus.CONVERGED, result.reason
        conditional, = result.conditional_stats
        assert tuple(conditional.rows) == ((0,), (1,))
        expected = []
        for sign, goal in zip(*_contexts(False)[:2]):
            mu, cov, first = _prior(2, sign, goal, .6)
            m, C, z = _condition(mu, cov, -1, 0., 4.125)
            expected.append((m, C, z + first))
        tol = 2.e-8 if x64 else 5.e-5
        weights, total = _tilt([.8, .2], [r[2] for r in expected])
        assert result.free_energy == pytest.approx(total, abs=tol)
        for key in ("s", "choice2", "predictor", "target"):
            np.testing.assert_allclose(result.discrete_marginals[key], weights, atol=tol)
        for branch, (mean, cov, cost) in zip(conditional.rows.values(), expected, strict=True):
            assert -branch.log_evidence == pytest.approx(cost, abs=tol)
            stats = branch.node_stats["step"]
            cross = stats["cov_yx"] + np.outer(stats["mean"][:2], stats["mean"][2:])
            np.testing.assert_allclose(cross[0, [0, 2]], (cov[2] + mean[2]*mean)[[0, 1]], atol=tol)
        means = np.array([r[0][1] for r in expected])
        variance = np.array([r[1][1, 1] for r in expected])
        centered = means - weights @ means
        v = weights @ (variance + centered**2)
        np.testing.assert_allclose(_first_axis(result.gaussian_marginals["u"]),
                                   [weights @ means, v], atol=tol)
        # A Gaussian projection keeps both moments but cannot reproduce the fourth.
        m4 = weights @ (3*variance**2 + 6*variance*centered**2 + centered**4)
        assert abs(3*v**2 - m4) > 1.e-6


@pytest.mark.slow
@pytest.mark.parametrize("x64", [True, False])
@pytest.mark.parametrize("factorized", [True, False])
def test_temporal_scale_and_sparse_support(tmp_path, x64, factorized):
    with jax.enable_x64(x64):
        agent, _ = _solve(tmp_path, x64=x64, horizon=20, reading=.375,
                          factorized=factorized, sparse=factorized,
                          solver="picard" if factorized else "auto")
        assert len(agent.last_conditional_plans) == (1 if factorized else 2)
        assert agent.approximation == "imm_one_step_history_merge"


def test_vacuous_goal_and_no_context_support(tmp_path):
    with jax.enable_x64(False):
        _, command = _solve(tmp_path, x64=False, strength=0., sparse=True)
        assert command == pytest.approx(0., abs=1.e-6)
        with pytest.raises(ValueError, match="categorical|support|positive|simplex"):
            shared_bundles(tmp_path, masses=(0., 0.))


@pytest.mark.slow
def test_globalized_conditional_reference_and_mapped_ordinary_solve(tmp_path):
    # The separator batches all assignments. Compare its two rows to separate,
    # independently compiled one-hot models on a flooded graph.
    agent, _ = _solve(tmp_path, x64=True, reading=.125, solver="trust_region")
    assert agent.last_conditional_plans
    t, arrays, _ = shared_window(True)
    t.constraints.clear()
    def separate(a, schedule):
        engine = Engine.from_template(t, arrays=a, schedule=schedule)
        state = engine.bind_data(engine.init_state(), {"reading": [.125]})
        return engine.condition_discrete(state, budget=2)
    both = separate(arrays, "auto")
    for i, row in enumerate(both.conditional_stats[0].rows.values()):
        single = separate({**arrays, "modes/statistic": np.eye(2)[i]}, "flood")
        assert single.status is RunStatus.CONVERGED
        assert single.free_energy == pytest.approx(-row.log_evidence)
        np.testing.assert_allclose(single.gaussian_marginals["u"][0], row.marginals["u"][0])


def test_mid_hold_restore_and_failure_do_not_reapply_preference(tmp_path, monkeypatch):
    import json
    from cffg.agents._gaussian_agent_checkpoint import _digest

    gate = TerminationGate((("a", 2), ("b", 2)))
    clock = ClockSpec((EventSource("o", "reading"),), "applied", (
        Component("read", ("o",)), Component("decision", gate=gate, infer="ending"),
    ))
    paths, _ = shared_bundles(tmp_path, clock=clock, factorized=True)
    def fresh():
        return RollingAgent.from_bundles(*paths, outer_solver="picard", tol=1.e-8)
    agent = fresh()
    preview = {"reading": None}
    def fail_second(run):
        calls = []
        def wrapped(*args, **kwargs):
            calls.append(True)
            if len(calls) == 2:
                raise ValueError("injected second context failure")
            return run(*args, **kwargs)
        return wrapped

    before = agent.regime_belief
    with monkeypatch.context() as patch:
        patch.setattr(agent.plan, "run", fail_second(agent.plan.run))
        with pytest.raises(ValueError, match="second context"):
            agent.propose(preview)
    assert not agent.last_conditional_plans
    proposed = agent.propose(preview)
    assert len(agent.last_conditional_plans) == 2
    command = Execution(1, [.45])
    feedback = [packet("o", 1, [.25])]
    assert proposed.command[0] != .45
    with monkeypatch.context() as patch:
        patch.setattr(agent.filter, "run", fail_second(agent.filter.run))
        with pytest.raises(ValueError, match="second context"):
            agent.observe(command, events=feedback)
    assert agent.tick == 0 and agent.filter_energy is None
    for name, values in before.arrays().items():
        np.testing.assert_array_equal(agent.regime_belief.arrays()[name], values)
    agent.observe(command, events=feedback)
    mean, cov = agent.belief
    np.testing.assert_allclose(mean, [.35, 0.], atol=1.e-7)
    np.testing.assert_allclose(cov, np.diag([.25, .5]), atol=1.e-7)
    assert agent.filter_energy == pytest.approx(-norm.logpdf(.2))
    held = agent.propose(preview)
    assert held.held and held.free_energy is None and not agent.last_conditional_plans
    assert held.command[0] == .45

    path = tmp_path / "pending.npz"
    agent.checkpoint(path)
    with np.load(path) as record:
        metadata = json.loads(str(record["metadata"]))
        arrays = {key: record[key] for key in record.files if key != "metadata"}
    assert metadata["version"] == 5
    metadata.pop("boundary")
    metadata.pop("digest")
    metadata["digest"] = _digest(metadata, arrays)
    legacy = tmp_path / "before_boundary.npz"
    np.savez(legacy, metadata=np.asarray(json.dumps(metadata)), **arrays)
    requests = []
    for checkpoint in (None, path, legacy):
        resumed = agent if checkpoint is None else fresh()
        if checkpoint:
            resumed.restore(checkpoint)
        np.testing.assert_array_equal(resumed.propose(preview).command, held.command)
        assert not resumed.last_conditional_plans
        resumed.observe(command, events=[])
        assert resumed.tick == 2 and resumed.decision_due
        requests.append(resumed.propose(preview))
    for result in requests[1:]:
        np.testing.assert_array_equal(result.command, requests[0].command)
        assert result.free_energy == requests[0].free_energy
    agent.abandon()
    agent.reset_episode()
    assert not agent.last_conditional_plans
