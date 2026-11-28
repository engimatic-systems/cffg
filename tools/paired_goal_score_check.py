"""Short-horizon dense Gaussian and Markov-path oracles for the research score."""

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.special import logsumexp, softmax
from scipy.stats import multivariate_normal

from paired_goal_score import score, solve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from hybrid_planning_fixture import planning_fixture


def _joint_table(data, goals):
    """Integrate each action path in a single stacked observation normal."""
    model = {name: np.asarray(a, dtype=np.float64) for name, a in data.items()}
    goals = np.asarray(goals, dtype=np.float64)
    prior = model["habit"] / model["habit"].sum()
    paths = np.array(list(product(np.flatnonzero(prior), repeat=len(goals))))
    log_joint = []
    state_dim = len(model["m0"])
    for path in paths:
        mean = model["m0"]
        # The independent root and T process noises are the columns of the design.
        influence = np.zeros((state_dim, (len(goals) + 1) * state_dim))
        influence[:, :state_dim] = np.eye(state_dim)
        obs_mean = []
        obs_map = []
        for t, action in enumerate(path):
            a = model["A"][action]
            mean = a @ mean + model["b"][action]
            influence = a @ influence
            influence[:, (t + 1) * state_dim : (t + 2) * state_dim] = np.eye(state_dim)
            obs_mean.append(model["C"] @ mean + model["offset"])
            obs_map.append(model["C"] @ influence)
        design = np.vstack(obs_map)
        covariance = design @ block_diag(
            model["P0"], *model["Q"][path]
        ) @ design.T + block_diag(*[model["R"] for _ in path])
        log_joint.append(
            np.log(prior[path]).sum()
            + multivariate_normal.logpdf(
                goals.ravel(), mean=np.concatenate(obs_mean), cov=covariance
            )
        )
    return paths, np.asarray(log_joint)


def _path_mass(paths, initial, transition):
    mass = initial[paths[:, 0]].copy()
    for t, matrix in enumerate(transition):
        mass *= matrix[paths[:, t], paths[:, t + 1]]
    return mass


def _energy(mass, log_joint):
    np.testing.assert_allclose(mass.sum(), 1.0, atol=2e-12, rtol=0)
    positive = mass > 0
    return mass[positive] @ (np.log(mass[positive]) - log_joint[positive])


def _from_mass(paths, mass, k):
    t = paths.shape[1]
    probabilities = np.array(
        [np.bincount(column, weights=mass, minlength=k) for column in paths.T]
    )
    pairs = np.zeros((t - 1, k, k))
    for i in range(t - 1):
        np.add.at(pairs[i], (paths[:, i], paths[:, i + 1]), mass)
    return probabilities, pairs


def _conditionals(probabilities, pairs):
    incoming = probabilities[:-1, :, None]
    return np.divide(pairs, incoming, out=np.zeros_like(pairs), where=incoming > 0)


def _best_response(paths, log_joint, initial, transitions, live, t, source=None):
    """Fix one row to each possible action, retaining all other q factors.

    Conditional on reaching that row, the expected log joint minus the log
    probability of all the remaining q factors gives its categorical logits.
    """
    logits = np.full(len(initial), -np.inf)
    visit = np.ones(len(paths), bool) if t == 0 else paths[:, t - 1] == source
    for successor in live:
        initial_forced, transition_forced = initial.copy(), transitions.copy()
        row = initial_forced if t == 0 else transition_forced[t - 1, source]
        row[:] = 0
        row[successor] = 1
        mass = _path_mass(paths, initial_forced, transition_forced)
        active = visit & (mass > 0)
        weights = mass[active] / mass[active].sum()
        logits[successor] = weights @ (log_joint[active] - np.log(mass[active]))
    return softmax(logits)


def _verify_result(result, paths, log_joint, habit):
    k = len(habit)
    p = np.asarray(result["probabilities"], dtype=float)
    assert p.shape == (paths.shape[1], k)
    pairs = np.asarray(result["pairs"], dtype=float).reshape(len(p) - 1, k, k)
    assert np.all(p >= 0) and np.all(pairs >= 0)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=2e-11, rtol=0)
    np.testing.assert_allclose(pairs.sum(axis=2), p[:-1], atol=2e-11, rtol=0)
    np.testing.assert_allclose(pairs.sum(axis=1), p[1:], atol=2e-11, rtol=0)
    np.testing.assert_array_equal(p[:, habit == 0], 0.0)
    trans = _conditionals(p, pairs)
    mass = _path_mass(paths, p[0], trans)
    energy = _energy(mass, log_joint)
    np.testing.assert_allclose(result["free_energy"], energy, atol=2e-10, rtol=2e-12)
    trace = np.asarray(result["trace"])
    assert len(trace) == result["sweeps"] + 1
    np.testing.assert_allclose(trace[-1], energy, atol=2e-10, rtol=2e-12)
    assert np.max(np.diff(trace), initial=0.0) <= 2e-10
    assert energy >= -logsumexp(log_joint) - 2e-10
    if result["converged"]:
        live = np.flatnonzero(habit)
        np.testing.assert_allclose(
            p[0],
            _best_response(paths, log_joint, p[0], trans, live, 0),
            atol=2e-7,
            rtol=0,
        )
        for t in range(1, len(p)):
            for source in np.flatnonzero(p[t - 1]):
                row = _best_response(paths, log_joint, p[0], trans, live, t, source)
                np.testing.assert_allclose(trans[t - 1, source], row, atol=2e-7, rtol=0)
    return p, pairs, mass


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("final", [0.0, 2.0])
def test_two_steps_recover_exact_joint_and_destination_switch(dtype, final):
    _, data, _ = planning_fixture(2, dtype=dtype)
    goals = np.array([0.0, final], dtype=dtype)
    paths, log_joint = _joint_table(data, goals)
    assert len(paths) == 9
    result = solve(data, goals)
    assert result["converged"]
    p, pairs, mass = _verify_result(result, paths, log_joint, data["habit"])
    target = np.exp(log_joint - logsumexp(log_joint))
    np.testing.assert_allclose(mass, target, atol=2e-8, rtol=0)
    np.testing.assert_allclose(pairs[0], target.reshape(3, 3), atol=2e-8, rtol=0)
    np.testing.assert_allclose(
        result["free_energy"], -logsumexp(log_joint), atol=2e-10, rtol=2e-12
    )
    assert np.argmax(p[0]) == (0 if final == 0 else 2)


def _vector_problem():
    _, data, _ = planning_fixture(2, habit=[0.23, 0.41, 0.36])
    data.update(
        P0=np.array([[0.8, 0.2], [0.2, 0.65]]),
        A=np.tile([[0.8, 0.5], [-0.3, 0.6]], (3, 1, 1)),
        Q=np.tile([[0.22, -0.08], [-0.08, 0.26]], (3, 1, 1)),
        b=np.array([[0.8, -0.4], [-0.6, 0.9], [0.7, 0.65]]),
        C=np.array([[0.6, 0.4], [-0.2, 1.0]]),
        offset=np.array([0.23, -0.30]),
        R=np.array([[0.12, 0.04], [0.04, 0.09]]),
    )
    return data


@pytest.mark.parametrize("horizon", [1, 2, 3, 4])
def test_absolute_score_for_correlated_rows_and_nonstationary_vector_goals(horizon):
    data = _vector_problem()
    goals = np.array([[0.5, -0.8], [-0.2, 0.9], [-0.3, 0.1], [0.7, -0.4]])[:horizon]
    initial = np.array([0.22, 0.13, 0.65])
    row = np.array([[0.05, 0.95, 0.0], [0.22, 0.11, 0.67], [0.34, 0.53, 0.13]])
    transitions = np.empty((horizon - 1, 3, 3))
    for t in range(horizon - 1):
        transitions[t] = np.roll(row, t, axis=1)
    paths, log_joint = _joint_table(data, goals)
    mass = _path_mass(paths, initial, transitions)
    np.testing.assert_allclose(
        score(data, goals, initial, transitions),
        _energy(mass, log_joint),
        atol=2e-11,
        rtol=2e-12,
    )
    result = solve(data, goals)
    assert result["converged"]
    _verify_result(result, paths, log_joint, data["habit"])
    if horizon > 1:
        p, _ = _from_mass(paths, mass, 3)
        independent = np.prod(
            [p[t, choices] for t, choices in enumerate(paths.T)], axis=0
        )
        assert abs(_energy(independent, log_joint) - _energy(mass, log_joint)) > 0.05


@pytest.mark.parametrize("habit", [[0.4, 0.0, 0.6], [0.0, 1.0, 0.0]])
def test_declared_zeros_and_unreachable_predecessor_rows(habit):
    horizon = 3
    _, data, _ = planning_fixture(horizon, habit=habit)
    goals = np.array([0.0, 0.5, 0.1])
    paths, log_joint = _joint_table(data, goals)
    live = np.flatnonzero(habit)
    initial = np.zeros(3)
    initial[live[-1]] = 1
    trans = np.zeros((horizon - 1, 3, 3))
    for i in live:
        trans[:, i, :] = np.array(habit)
    np.testing.assert_allclose(
        score(data, goals, initial, trans),
        _energy(_path_mass(paths, initial, trans), log_joint),
        atol=2e-10,
        rtol=2e-12,
    )
    result = solve(data, goals)
    assert result["converged"]
    _verify_result(result, paths, log_joint, data["habit"])
    if len(live) == 1:
        np.testing.assert_allclose(result["free_energy"], -log_joint.item(), atol=2e-10)


def _opposing_pushes(delay):
    if delay == 1:
        a = np.array([[1.0]])
    else:
        # Only the first coordinate is observed. After two transitions the
        # first push is back on this coordinate along with the third push.
        a = np.array([[0.0, 1.0], [1.0, 0.0]])
    d = len(a)
    push = np.zeros((3, d))
    push[:, 0] = [-1.0, 0.0, 1.0]
    return dict(
        m0=np.zeros(d),
        P0=0.01 * np.eye(d),
        A=np.tile(a, (3, 1, 1)),
        b=push,
        Q=np.tile(0.02 * np.eye(d), (3, 1, 1)),
        C=np.eye(d)[:1],
        offset=np.zeros(1),
        R=np.array([[0.04]]),
        habit=np.array([0.5, 0.0, 0.5]),
    )


def test_markov_pair_recovers_symmetric_opposing_pushes():
    data, goals = _opposing_pushes(1), np.zeros(2)
    paths, log_joint = _joint_table(data, goals)
    result = solve(data, goals)
    assert result["converged"]
    _, _, mass = _verify_result(result, paths, log_joint, data["habit"])
    exact = np.exp(log_joint - logsumexp(log_joint))
    np.testing.assert_allclose(mass, exact, atol=2e-8, rtol=0)
    assert mass[paths[:, 0] != paths[:, 1]].sum() > 0.999
    np.testing.assert_allclose(result["free_energy"], -logsumexp(log_joint), atol=2e-10)


def test_reference_dependence_spanning_two_edges():
    data, goals = _opposing_pushes(2), np.zeros(3)
    paths, log_joint = _joint_table(data, goals)
    exact = np.exp(log_joint - logsumexp(log_joint))
    p, edges = _from_mass(paths, exact, 3)
    reconstructed = _path_mass(paths, p[0], _conditionals(p, edges))
    opposite = paths[:, 0] != paths[:, 2]
    assert exact[opposite].sum() > 0.999
    np.testing.assert_allclose(reconstructed[opposite].sum(), 0.5, atol=1e-12)
    # This is I(u1;u3|u2) for the exact posterior. Positive values make an
    # exact first-order action chain impossible, even with exact adjacent pairs.
    conditional_mi = np.sum(exact * (np.log(exact) - np.log(reconstructed)))
    assert conditional_mi > 0.6
    result = solve(data, goals)
    assert result["converged"]
    _verify_result(result, paths, log_joint, data["habit"])
    assert result["free_energy"] + logsumexp(log_joint) > 0.001


def test_intrinsic_markov_gap_for_analytic_lag_two_posterior():
    data, goals = _opposing_pushes(2), np.zeros(3)
    data["b"] *= 3
    data["P0"] = np.eye(2)
    data["Q"] = np.tile(np.eye(2), (3, 1, 1))
    data["R"] = np.ones((1, 1))
    paths, log_joint = _joint_table(data, goals)
    spins = paths.astype(float) - 1
    coupling = 9 / 11
    log_interaction = -coupling * spins[:, 0] * spins[:, 2]
    exact = np.exp(log_joint - logsumexp(log_joint))
    np.testing.assert_allclose(exact, softmax(log_interaction), atol=2e-14, rtol=0)

    # Given the middle action a Markov chain makes the endpoints independent.
    # For their means m,n, the reverse KL cost above uniform is bounded below
    # by (m*m+n*n)/2 + J*m*n >= 0 since |J|<1, plus the middle-action KL.
    result = solve(data, goals)
    assert result["converged"]
    p, pairs, mass = _verify_result(result, paths, log_joint, data["habit"])
    np.testing.assert_allclose(mass, 1 / 8, atol=2e-12, rtol=0)
    exact_p, exact_pairs = _from_mass(paths, exact, 3)
    np.testing.assert_allclose(p, exact_p, atol=2e-12)
    np.testing.assert_allclose(pairs, exact_pairs, atol=2e-12)
    np.testing.assert_allclose(
        result["free_energy"] + logsumexp(log_joint),
        np.log(np.cosh(coupling)),
        atol=2e-12,
        rtol=0,
    )


def test_zero_projection_leaves_habits_and_normalized_goal_density():
    data = _vector_problem()
    data["C"] = np.zeros_like(data["C"])
    goals = np.array([[0.2, -0.8], [1.1, 0.3], [-0.5, 0.6]])
    paths, log_joint = _joint_table(data, goals)
    goal_nll = -multivariate_normal.logpdf(
        goals, mean=data["offset"], cov=data["R"]
    ).sum()
    np.testing.assert_allclose(-logsumexp(log_joint), goal_nll, atol=2e-12, rtol=0)

    result = solve(data, goals)
    assert result["converged"]
    p, pairs, _ = _verify_result(result, paths, log_joint, data["habit"])
    prior = data["habit"]
    np.testing.assert_allclose(p, np.tile(prior, (len(goals), 1)), atol=2e-14, rtol=0)
    independent_pair = np.outer(prior, prior)
    np.testing.assert_allclose(
        pairs, np.stack([independent_pair] * (len(goals) - 1)), atol=2e-14, rtol=0
    )
    np.testing.assert_allclose(result["free_energy"], goal_nll, atol=2e-12, rtol=0)

    # Copying the first action throughout preserves its marginal, but costs
    # (T-1) action entropies relative to the independent prior.
    copies = np.stack([np.eye(len(prior))] * (len(goals) - 1))
    copy_kl = -(len(goals) - 1) * prior @ np.log(prior)
    np.testing.assert_allclose(
        score(data, goals, prior, copies), goal_nll + copy_kl, atol=2e-12, rtol=0
    )


@pytest.mark.parametrize("budget", [0, 1])
def test_small_budget_exposes_last_scored_markov_law(budget):
    _, data, _ = planning_fixture(2)
    goals = np.array([0.0, 2.0])
    paths, log_joint = _joint_table(data, goals)
    prior_mass = np.prod(data["habit"][paths], axis=1)
    result = solve(data, goals, max_sweeps=budget)
    p, _, mass = _verify_result(result, paths, log_joint, data["habit"])
    assert result["sweeps"] == budget and not result["converged"]
    np.testing.assert_allclose(
        result["trace"][0], _energy(prior_mass, log_joint), atol=2e-10, rtol=0
    )
    if budget == 0:
        np.testing.assert_allclose(mass, prior_mass, atol=2e-14, rtol=0)
    else:
        assert result["trace"][1] < result["trace"][0]
        assert np.argmax(p[0]) == 2


def test_positive_conditional_rounded_to_zero_is_refused():
    data = _opposing_pushes(1)
    data["A"][:] = 0.0
    data["Q"][:] = 1.0
    data["R"][:] = 1.0
    data["b"][:, 0] = [0.0, 0.0, 100.0]
    goals = np.zeros(1)
    paths, log_joint = _joint_table(data, goals)
    np.testing.assert_array_equal(paths[:, 0], [0, 2])
    # Both active actions have probability 1/2 before the goal. The losing
    # conditional has finite log odds but lies below float64 subnormal range.
    log_odds = log_joint[1] - log_joint[0]
    np.testing.assert_allclose(log_odds, -2500.0, atol=2e-12, rtol=0)
    assert log_odds < np.log(np.finfo(np.float64).smallest_subnormal)
    with pytest.raises(FloatingPointError, match="conditional"):
        solve(data, goals, max_sweeps=1)


def test_positive_adjacent_pair_rounded_to_zero_is_refused():
    data = _opposing_pushes(1)
    tiny = 1e-200
    initial = np.array([1.0, 0.0, tiny])
    matrix = np.array([[0.5, 0.0, 0.5], [0.0, 0.0, 0.0], [1.0, 0.0, tiny]])
    assert 2 * np.log(tiny) < np.log(np.finfo(np.float64).smallest_subnormal)
    with pytest.raises(FloatingPointError, match="adjacent"):
        score(data, np.zeros(2), initial, matrix[None])
