"""Check the compact two-step variational score against a dense Gaussian path table."""

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.special import logsumexp, softmax, xlogy
from scipy.stats import multivariate_normal

from compact_goal_score import score, solve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from hybrid_planning_fixture import planning_fixture


def _path_table(data, goals, *, independent_observations=False):
    """Log p(u1,u2,y1,y2) from the affine map of independent Gaussian noises."""
    d = {key: np.asarray(value, dtype=np.float64) for key, value in data.items()}
    d["habit"] = d["habit"] / d["habit"].sum()
    targets = np.asarray(goals, dtype=np.float64).ravel()
    k, state_dim = d["b"].shape
    h = d["C"]
    obs_dim = len(h)
    table = np.full((k, k), -np.inf)
    for i, j in product(np.flatnonzero(d["habit"]), repeat=2):
        a1, a2 = d["A"][[i, j]]
        m1 = a1 @ d["m0"] + d["b"][i]
        m2 = a2 @ m1 + d["b"][j]
        mean = np.concatenate((h @ m1 + d["offset"], h @ m2 + d["offset"]))
        # Columns correspond to root noise, first process noise, second process noise.
        projection = np.block(
            [[h @ a1, h, np.zeros((obs_dim, state_dim))], [h @ a2 @ a1, h @ a2, h]]
        )
        covariance = projection @ block_diag(
            d["P0"], d["Q"][i], d["Q"][j]
        ) @ projection.T + block_diag(d["R"], d["R"])
        if independent_observations:
            covariance = block_diag(
                covariance[:obs_dim, :obs_dim], covariance[obs_dim:, obs_dim:]
            )
        table[i, j] = (
            np.log(d["habit"][i])
            + np.log(d["habit"][j])
            + multivariate_normal.logpdf(targets, mean=mean, cov=covariance)
        )
    return table


def _dense_free_energy(table, q):
    mass = np.outer(q[0], q[1])
    live = mass > 0
    return np.sum(xlogy(mass[live], mass[live]) - mass[live] * table[live])


def _dense_coordinate_update(table, q, step):
    """Best response for a single factor; omit impossible conditioning events."""
    other = q[1 - step]
    conditioned = other > 0
    rows = table if step == 0 else table.T
    return softmax(rows[:, conditioned] @ other[conditioned])


def _dense_stationary(table, habit):
    q = np.tile(np.asarray(habit, dtype=np.float64), (2, 1))
    for _ in range(512):
        previous = q.copy()
        for step in (0, 1):
            q[step] = _dense_coordinate_update(table, q, step)
        if np.max(np.abs(q - previous)) < 1e-13:
            return q
    raise AssertionError("dense two-coordinate reference exceeded its sweep budget")


def _check_result(result, table, q0):
    q = np.asarray(result["probabilities"], dtype=np.float64)
    np.testing.assert_allclose(result["first"], q[0], rtol=0, atol=0)
    np.testing.assert_allclose(q.sum(axis=1), 1, atol=2e-12, rtol=0)
    assert np.all(q >= 0)
    f = _dense_free_energy(table, q)
    np.testing.assert_allclose(result["free_energy"], f, atol=2e-10, rtol=2e-12)
    # F(q) + log p(y) = KL(q1*q2 || p(u1,u2|y)), including both action priors.
    log_z = logsumexp(table)
    mass = np.outer(q[0], q[1])
    live = mass > 0
    kl = np.sum(mass[live] * (np.log(mass[live]) - (table[live] - log_z)))
    np.testing.assert_allclose(
        result["free_energy"] + log_z, kl, atol=2e-10, rtol=2e-12
    )
    assert kl >= -2e-12
    trace = np.asarray(result["trace"], dtype=np.float64)
    assert len(trace) == result["sweeps"] + 1
    np.testing.assert_allclose(
        trace[[0, -1]], [_dense_free_energy(table, q0), f], atol=2e-10, rtol=2e-12
    )
    assert np.max(np.diff(trace), initial=0.0) <= 2e-10
    if result["converged"]:
        for step in (0, 1):
            np.testing.assert_allclose(
                q[step], _dense_coordinate_update(table, q, step), atol=2e-8, rtol=0
            )
    return q


@pytest.mark.parametrize("terminal", [0.0, 2.0])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_retained_nine_paths_match_dense_stationary_probabilities_and_absolute_score(
    terminal, dtype
):
    _, data, _ = planning_fixture(2, dtype=dtype)
    goals = np.array([0.0, terminal])
    table = _path_table(data, goals)
    assert np.isfinite(table).sum() == 9
    prior = np.asarray(data["habit"], dtype=np.float64)
    q0 = np.tile(prior / prior.sum(), (2, 1))
    result = solve(data, goals)
    assert result["converged"]
    q = _check_result(result, table, q0)
    np.testing.assert_allclose(
        q, _dense_stationary(table, data["habit"]), atol=2e-8, rtol=0
    )
    exact_first = np.exp(logsumexp(table, axis=1) - logsumexp(table))
    assert np.argmax(q[0]) == np.argmax(exact_first) == (0 if terminal == 0 else 2)
    assert np.max(np.abs(q[0] - exact_first)) < 0.05


@pytest.mark.parametrize(
    "q",
    [
        np.array([[0.26, 0.15, 0.59], [0.64, 0.31, 0.05]]),
        np.array([[1.0, 0.0, 0.0], [0.25, 0.0, 0.75]]),
    ],
)
def test_arbitrary_factorized_score_with_correlated_vector_goals(q):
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
    goals = np.array([[0.5, -0.8], [-0.2, 0.9]])
    f = _dense_free_energy(_path_table(data, goals), q)
    independent = _dense_free_energy(
        _path_table(data, goals, independent_observations=True), q
    )
    assert abs(f - independent) > 0.05
    np.testing.assert_allclose(score(data, goals, q), f, atol=2e-12, rtol=2e-12)


@pytest.mark.parametrize("habit", [[0.4, 0.0, 0.6], [0.0, 1.0, 0.0]])
def test_sparse_and_singleton_habits_preserve_exact_support(habit):
    _, data, _ = planning_fixture(2, habit=habit)
    goals = np.array([0.0, 2.0])
    table = _path_table(data, goals)
    result = solve(data, goals)
    assert result["converged"]
    q = _check_result(result, table, np.tile(habit, (2, 1)))
    np.testing.assert_array_equal(q[:, np.asarray(habit) == 0.0], 0.0)
    np.testing.assert_allclose(
        score(data, goals, q), _dense_free_energy(table, q), atol=2e-10, rtol=2e-12
    )
    if np.count_nonzero(habit) == 1:
        np.testing.assert_allclose(result["free_energy"], -logsumexp(table), rtol=2e-12)


def _symmetric_problem():
    return dict(
        m0=np.array([0.0]),
        P0=np.array([[0.01]]),
        A=np.ones((3, 1, 1)),
        b=np.array([[-1.0], [0.0], [1.0]]),
        Q=np.full((3, 1, 1), 0.02),
        C=np.ones((1, 1)),
        offset=np.zeros(1),
        R=np.array([[0.04]]),
        habit=np.array([0.5, 0.0, 0.5]),
    )


def test_strong_coupling_distinguishes_stationarity_from_global_accuracy():
    data, goals = _symmetric_problem(), np.zeros(2)
    table = _path_table(data, goals)
    exact = np.exp(table - logsumexp(table))
    q = np.tile(data["habit"], (2, 1))
    opposing_actions = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert exact[0, 2] + exact[2, 0] > 0.999
    np.testing.assert_allclose(exact.sum(axis=1), q[0], atol=1e-12)
    for step in (0, 1):
        np.testing.assert_allclose(
            _dense_coordinate_update(table, q, step), q[step], atol=1e-12
        )
    symmetric = score(data, goals, q)
    single_path = score(data, goals, opposing_actions)
    np.testing.assert_allclose(
        [symmetric, single_path],
        [_dense_free_energy(table, x) for x in (q, opposing_actions)],
    )
    assert symmetric - single_path > 1.0
    result = solve(data, goals)
    assert result["converged"]
    _check_result(result, table, q)


@pytest.mark.parametrize("parameter", ["A", "Q"])
def test_out_of_family_covariances_or_dynamics_are_refused_on_live_support(parameter):
    _, data, _ = planning_fixture(2, habit=[0.4, 0.0, 0.6])
    goals = np.array([0.0, 2.0])
    q = np.array([[0.25, 0.0, 0.75], [0.8, 0.0, 0.2]])
    # A different matrix on a zero-prior action cannot affect any path.
    data[parameter][1, 0, 0] += 0.09
    np.testing.assert_allclose(
        score(data, goals, q), _dense_free_energy(_path_table(data, goals), q)
    )
    data[parameter][2, 0, 0] += 0.09
    with pytest.raises(ValueError, match="common"):
        score(data, goals, q)
    with pytest.raises(ValueError, match="common"):
        solve(data, goals)


def test_zero_sweep_budget_reports_the_initial_distribution_and_its_energy():
    _, data, _ = planning_fixture(2)
    goals = [0.0, 2.0]
    q0 = np.tile(data["habit"], (2, 1))
    result = solve(data, goals, max_sweeps=0)
    assert result["sweeps"] == 0 and not result["converged"]
    q = _check_result(result, _path_table(data, goals), q0)
    np.testing.assert_array_equal(q, q0)
