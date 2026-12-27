"""Gaussian conjugate learning (cffg.kernels.conj + Engine.gaussian_node_stats):
D4's update algebra against MLE concentration, and the acceptance pin —
recovering known LGSSM parameters from data through the engine's smoother
in a Dirichlet-style trial loop."""

import jax.numpy as jnp
import numpy as np
import pytest

from cffg.kernels import conj, recurrence
from cffg import set_params
from cffg.compiler import compile_template
from cffg.vm.engine import Engine, _replace
from cffg.vm.learn import Learnables


def _rng():
    return np.random.default_rng(7)


# --- update algebra ----------------------------------------------------------


def test_niw_concentrates_at_empirical_mle():
    rng = _rng()
    mu_true, cov_true = np.array([1.0, -2.0]), np.array([[0.5, 0.2], [0.2, 0.8]])
    xs = rng.multivariate_normal(mu_true, cov_true, size=4000)
    post = conj.vague_niw(2).update(xs, np.einsum("ni,nj->nij", xs, xs))
    mean, cov_roll = post.rollover()
    np.testing.assert_allclose(mean, xs.mean(axis=0), atol=1e-6)
    emp_cov = np.cov(xs.T, bias=True)
    np.testing.assert_allclose(cov_roll, emp_cov, atol=0.02)  # O(1/n) prior drag
    np.testing.assert_allclose(post.mean_cov(), emp_cov, atol=0.02)


def test_niw_soft_stats_equal_hard_stats_in_expectation():
    """Soft statistics (E[x], E[xxᵀ] with within-trial variance) must fold
    the variance into Ψ — the D4 'within' term."""
    means = np.array([[1.0], [3.0]])
    var = 0.25
    seconds = np.array([[[1.0 + var]], [[9.0 + var]]])
    post = conj.vague_niw(1).update(means, seconds)
    hard = conj.vague_niw(1).update(means, np.array([[[1.0]], [[9.0]]]))
    assert post.psi[0, 0] == pytest.approx(hard.psi[0, 0] + 2 * var)


def test_niw_matching_translated_point_preserves_prior_scale():
    prior = conj.NIW(np.array([10001], np.float32), 2, np.array([[3]], np.float32), 4)
    point = np.array([10001.], np.float64)
    post = prior.update(point, np.outer(point, point))
    np.testing.assert_array_equal(post.psi, [[3.]])
    np.testing.assert_array_equal(post.mu, point)
    assert (post.kappa, post.nu) == (3., 5.)

    # Raw second moments are checked through the pooled posterior scale.
    np.testing.assert_array_equal(prior.update(point, point**2 - 1).psi, [[2.]])
    with pytest.raises(ValueError, match="psi_n not positive definite"):
        prior.update(point, point**2 - 4)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("translation", [0, 10001])
def test_niw_centered_fractional_scatter_and_split_batches(dtype, translation):
    location = np.array([translation, -translation], dtype=dtype)
    prior = conj.NIW(location, dtype(2), np.array([[3, 1], [1, 2]], dtype=dtype), dtype(4))
    offsets = np.array([[-3, 2], [1, -2], [5, 1]], dtype=dtype)
    means = location + offsets
    covs = np.array([[[.125, 0], [0, .5]], [[1, -1], [-1, 1]], [[0, 0], [0, 0]]], dtype=dtype)
    weights = np.array([.25, .5, .125], dtype=dtype)

    # Independent scatter identity over all pairs, including the prior mean.
    support = [([0., 0.], 2.), *zip(offsets.astype(float), weights.astype(float))]
    mass = sum(w for _, w in support)
    expected_scale = prior.psi.astype(float) + sum(w * c for w, c in zip(weights, covs))
    for i, (a, wa) in enumerate(support):
        for b, wb in support[i + 1:]:
            delta = a - b
            expected_scale += (wa * wb / mass) * np.outer(delta, delta)
    expected_offset = np.array([.375, -.375]) / mass

    pooled = prior.update_centered(means, covs, weights)
    split = prior.update_centered(means[:2], covs[:2], weights[:2])
    split = split.update_centered(means[2:], covs[2:], weights[2:])
    for post in (pooled, split):
        assert (post.kappa, post.nu) == (mass, 4.875)
        np.testing.assert_allclose(post.mu, location + expected_offset, rtol=0, atol=2e-12)
        np.testing.assert_allclose(post.psi, expected_scale, rtol=0, atol=2e-12)


def test_niw_centered_scatter_survives_sub_ulp_posterior_displacement():
    anchor = float(2**53)
    prior = conj.NIW(np.array([anchor]), 1., np.eye(1), 3.)
    post = prior.update_centered([[anchor + 2]], [[[.125]]], [.25])
    # The true posterior mean rounds to the prior. Its between-mean scale
    # contribution is (1 * .25 / 1.25) * 2**2, independently of that rounding.
    np.testing.assert_array_equal(post.mu, [anchor])
    np.testing.assert_allclose(post.psi, [[1 + .25 * .125 + .8]], rtol=1e-15)

    # Use the same origin across calls when the absolute posterior mean cannot
    # represent the intermediate displacement. The stored local mean can.
    local_prior = conj.NIW(np.zeros(1), prior.kappa, prior.psi, prior.nu)
    local = local_prior.update_centered([[2]], [[[.125]]], [.25])
    split = local.update_centered([[2]], [[[.125]]], [.25])
    pooled = prior.update_centered([[anchor + 2]] * 2, [[[.125]]] * 2, [.25, .25])
    np.testing.assert_array_equal(anchor + split.mu, pooled.mu)
    np.testing.assert_allclose(split.psi, pooled.psi, rtol=1e-15)


def test_niw_centered_accepts_rounded_rank_one_float32_covariance():
    direction = np.array([.3, .7], dtype=np.float32)
    covariance = np.outer(direction, direction)
    assert np.linalg.eigvalsh(covariance.astype(float))[0] < 0
    prior = conj.NIW(np.zeros(2), 1., np.eye(2), 4.)
    post = prior.update_centered([[0, 0]], [covariance], [1.])
    np.testing.assert_allclose(post.psi, prior.psi + covariance, rtol=1e-7)
    assert np.linalg.eigvalsh(post.psi - prior.psi)[0] >= -np.finfo(float).eps


def test_niw_centered_zero_weights_skip_undefined_evidence():
    prior = conj.vague_niw(1)
    means = np.array([[np.nan], [np.inf], [2.]])
    covs = np.array([[[np.nan]], [[-4.]], [[.25]]])
    assert prior.update_centered(means, covs, np.zeros(3)) is prior
    assert prior.update_centered(means[:0], covs[:0], []) is prior
    sparse = prior.update_centered(means, covs, [0, 0, .5])
    single = prior.update_centered(means[-1:], covs[-1:], [.5])
    np.testing.assert_array_equal(sparse.mu, single.mu)
    np.testing.assert_array_equal(sparse.psi, single.psi)
    assert (sparse.kappa, sparse.nu) == (single.kappa, single.nu)


@pytest.mark.parametrize(("means", "covs", "weights", "message"), [
    ([1, 2], [np.eye(2)], [1], "shape"),
    ([[1, 2]], np.eye(2), [1], "shape"),
    ([[1, 2]], [np.eye(2)], [[1]], "shape"),
    ([[1, 2]], [np.eye(2)], [np.nan], "finite"),
    ([[1, 2]], [np.eye(2)], [-1], "nonnegative"),
    ([[1, 2]], [np.eye(2)], [float("inf")], "finite"),
    ([[1, np.nan]], [np.eye(2)], [1], "finite"),
    ([[1, 2]], [[[1, np.nan], [0, 1]]], [1], "finite"),
    ([[1, 2]], [[[1, 1], [0, 1]]], [1], "symmetric"),
    ([[1, 2]], [[[1, 2], [2, 1]]], [1], "semidefinite"),
    ([[1, 2]], [[[-1., 0], [0, 1e24]]], [1], "semidefinite"),
    ([[1, 2]], [[[0., 1], [1, 1e24]]], [1], "zero covariance"),
    ([[1, 2]], [[[1, 0], [10, 1e24]]], [1], "symmetric"),
    ([[1j, 2]], [np.eye(2)], [1], "real"),
])
def test_niw_centered_rejects_invalid_statistics(means, covs, weights, message):
    with pytest.raises(ValueError, match=message):
        conj.vague_niw(2).update_centered(means, covs, weights)


def test_mniw_recovers_regression():
    rng = _rng()
    a_true, b_true, v_true = np.array([[0.9, -0.3], [0.1, 0.7]]), np.array([0.5, -1.0]), 0.04
    xs = rng.normal(size=(5000, 2))
    ys = xs @ a_true.T + b_true + rng.normal(scale=np.sqrt(v_true), size=(5000, 2))
    xt = np.concatenate([xs, np.ones((5000, 1))], axis=1)
    post = conj.vague_mniw(2, 2).update(
        syy=ys.T @ ys, syx=ys.T @ xt, sxx=xt.T @ xt, n=5000
    )
    a_hat, b_hat, cov_hat = post.rollover()
    np.testing.assert_allclose(a_hat, a_true, atol=0.02)
    np.testing.assert_allclose(b_hat, b_true, atol=0.02)
    np.testing.assert_allclose(cov_hat, v_true * np.eye(2), atol=0.01)


def _cancelling_mniw_stats(dtype):
    syy = np.array(
        [
            [3672.369595544183, -576.99777485657],
            [-576.99777485657, 283.5154306582308],
        ],
        dtype=dtype,
    )
    syx = np.array(
        [
            [3755.059223552873, -523.9021787776053, -488.6844571489951],
            [-618.9871372993932, 279.8349336996165, 139.23036412270028],
        ],
        dtype=dtype,
    )
    sxx = np.array(
        [
            [3844.650414323935, -565.2657063690466, -510.582111824199],
            [-565.2657063690466, 277.22146250167305, 133.21032957044474],
            [-510.582111824199, 133.21032957044474, 90.11900695557681],
        ],
        dtype=dtype,
    )
    prior = conj.MNIW(
        np.zeros((2, 3), dtype=dtype),
        np.eye(3, dtype=dtype) * dtype(1e-3),
        np.eye(2, dtype=dtype),
        dtype(4.0),
    )
    return prior, syy, syx, sxx


@pytest.mark.parametrize("dtype", (np.float64, np.float32))
def test_mniw_symmetrizes_roundoff_after_large_statistic_cancellation(dtype):
    prior, syy, syx, sxx = _cancelling_mniw_stats(dtype)
    if dtype is np.float32:
        syy[0, 1] += dtype(1e-4)

    posterior = prior.update(syy, syx, sxx, dtype(90.1190069555768))

    np.testing.assert_array_equal(posterior.psi, posterior.psi.T)
    np.linalg.cholesky(posterior.psi)
    np.testing.assert_allclose(
        posterior.psi,
        np.array(
            [[1.2266, -0.0073], [-0.0073, 1.1286]], dtype=dtype
        ),
        rtol=5e-4,
        atol=5e-4,
    )


@pytest.mark.parametrize("dtype", (np.float64, np.float32))
def test_mniw_rejects_asymmetry_larger_than_cancellation_roundoff(dtype):
    prior, syy, syx, sxx = _cancelling_mniw_stats(dtype)
    syy[0, 1] += dtype(1.0)

    with pytest.raises(ValueError, match="psi_n not symmetric"):
        prior.update(syy, syx, sxx, dtype(90.1190069555768))


def test_broken_stats_are_loud():
    with pytest.raises(ValueError, match="positive definite"):
        conj.vague_mniw(1, 1).update(
            syy=np.array([[-5.0]]), syx=np.zeros((1, 2)), sxx=np.eye(2), n=1.0
        )


def test_pg_weights_natural_update_rollover_and_loudness():
    prior = conj.vague_pg_weights(2, 1, strength=0.2)
    linear = np.array([[[0.3, -0.1]], [[-0.2, 0.4]]])
    quadratic = np.array(
        [
            [[[0.8, 0.1], [0.1, 0.5]]],
            [[[0.6, -0.2], [-0.2, 0.7]]],
        ]
    )
    posterior = prior.update(linear, quadratic)
    expected_precision = prior.precision + quadratic
    expected_mean = np.linalg.solve(
        expected_precision, linear[..., None]
    )[..., 0]
    weights, offsets = posterior.rollover()
    np.testing.assert_allclose(posterior.precision, expected_precision)
    np.testing.assert_allclose(posterior.mean(), expected_mean)
    np.testing.assert_allclose(weights, expected_mean[..., :-1])
    np.testing.assert_allclose(offsets, expected_mean[..., -1])
    np.testing.assert_allclose(
        posterior.covariance(), np.linalg.inv(expected_precision)
    )
    unchanged = posterior.update(
        np.zeros((3, *linear.shape)), np.zeros((3, *quadratic.shape))
    )
    np.testing.assert_array_equal(unchanged.eta, posterior.eta)
    np.testing.assert_array_equal(unchanged.precision, posterior.precision)

    with pytest.raises(ValueError, match="positive semidefinite"):
        prior.update(linear, -quadratic)
    with pytest.raises(ValueError, match="finite"):
        prior.update(np.full_like(linear, np.nan), quadratic)
    with pytest.raises(ValueError, match="positive definite"):
        conj.PGWeights(np.zeros_like(linear), np.zeros_like(quadratic))


def test_pg_weights_recover_soft_stick_dynamics_in_one_vectorized_batch():
    true_weights = np.array([[[1.1]], [[-0.8]]])
    true_offsets = np.array([[-0.25], [0.35]])
    points_per_source = 40
    drive = np.tile(np.linspace(-3.0, 3.0, points_per_source), 2)
    source = np.repeat(np.arange(2), points_per_source)
    logits = (
        true_weights[source, 0, 0] * drive + true_offsets[source, 0]
    )
    success = 1.0 / (1.0 + np.exp(-logits))
    q_in = np.eye(2)[source]
    q_out = np.stack([success, 1.0 - success], axis=-1)
    drive_mean = drive[:, None]
    drive_covariance = np.zeros((drive.shape[0], 1, 1))
    prior = conj.vague_pg_weights(2, 1)
    weights = np.zeros_like(true_weights)
    offsets = np.zeros_like(true_offsets)

    for _ in range(8):
        count = drive.shape[0]
        pair = q_in[:, :, None] * q_out[:, None, :]
        stats = recurrence.weight_stats(
            pair,
            drive_mean,
            drive_covariance,
            np.broadcast_to(weights, (count, *weights.shape)),
            np.broadcast_to(offsets, (count, *offsets.shape)),
        )
        posterior = prior.update(stats.linear, stats.quadratic)
        weights, offsets = posterior.rollover()

    assert np.all((q_out > 0.0) & (q_out < 1.0))
    np.testing.assert_allclose(weights, true_weights, atol=0.01)
    np.testing.assert_allclose(offsets, true_offsets, atol=0.005)


# --- engine stats + trial-loop recovery (acceptance) ---------------------------


def _lgssm_template(d, dy):
    from cffg.core import BlobRef, FactorSpec, PortRole, PortSpec, Template, VariableSpec

    t = Template(name="lgssm_learn")
    for n in ("m0", "P0", "A", "boff", "Q", "H", "h0", "R"):
        t.blobs[n] = BlobRef(n, f"blobs/{n}.npy")
    t.variables["x0"] = VariableSpec("x0", dim=d)
    t.variables["x1"] = VariableSpec("x1", dim=d)
    t.variables["y1"] = VariableSpec("y1", dim=dy)
    t.factors["prior"] = FactorSpec(
        "prior", "gaussian", edges={"out": "x0"}, param_blobs={"mean": "m0", "cov": "P0"}
    )
    t.factors["trans"] = FactorSpec(
        "trans", "gaussian_linear", edges={"out": "x1", "in": "x0"},
        param_blobs={"matrix": "A", "offset": "boff", "cov": "Q"},
    )
    t.factors["em"] = FactorSpec(
        "em", "gaussian_linear", edges={"out": "y1", "in": "x1"},
        param_blobs={"matrix": "H", "offset": "h0", "cov": "R"},
    )
    t.ports["obs"] = PortSpec("obs", "y1", PortRole.DATA)
    return t


def test_stats_readout_matches_hand_computation():
    """gaussian_node_stats on a tiny observed model: the transition node's
    joint stats must equal the smoothed pairwise moments computed by hand
    from the same beliefs."""
    d = 1
    t = _lgssm_template(d, d)
    arrays = {
        "m0": np.zeros(d), "P0": np.eye(d), "A": np.array([[0.8]]),
        "boff": np.zeros(d), "Q": np.array([[0.3]]), "H": np.eye(d),
        "h0": np.zeros(d), "R": np.array([[0.1]]),
    }
    eng = Engine(compile_template(t, arrays=arrays))
    st = eng.bind_data(eng.init_state(), {"obs": np.array([1.2])})
    st = eng.run(st, 20, tol=1e-13).require_converged()
    stats = eng.gaussian_node_stats(st)
    gm = eng.gaussian_marginals(st)
    # prior node: E[x0], E[x0²] match the x0 marginal (tree exactness)
    m0, c0 = gm["x0"]
    np.testing.assert_allclose(stats["prior"]["mean"], m0, atol=1e-9)
    np.testing.assert_allclose(stats["prior"]["second"], c0 + np.outer(m0, m0), atol=1e-9)
    # transition node marginals: Sxx corner blocks match edge marginals
    m1, c1 = gm["x1"]
    np.testing.assert_allclose(stats["trans"]["Syy"], c1 + np.outer(m1, m1), atol=1e-9)
    np.testing.assert_allclose(stats["trans"]["Sxx"][:d, :d], c0 + np.outer(m0, m0), atol=1e-9)
    np.testing.assert_allclose(stats["trans"]["Sxx"][d, :d], m0, atol=1e-9)
    # observed emission node: y is the bound data
    np.testing.assert_allclose(stats["em"]["Syy"], np.outer([1.2], [1.2]), atol=1e-12)
    assert stats["em"]["mask"] == 1.0
    assert all(bool(s["proper"]) for s in stats.values())


def test_stats_readout_marks_mutated_invalid_precision_improper():
    t = _lgssm_template(1, 1)
    arrays = {
        "m0": np.zeros(1), "P0": np.eye(1), "A": np.ones((1, 1)),
        "boff": np.zeros(1), "Q": np.eye(1), "H": np.eye(1),
        "h0": np.zeros(1), "R": np.eye(1),
    }
    eng = Engine(compile_template(t, arrays=arrays))
    st = eng.bind_data(eng.init_state(), {"obs": np.array([0.0])})
    st = eng.run(st, 10, tol=1e-12).require_converged()
    params = dict(st.params)
    key = next(k for k in params if "gaussian_linear" in k and k.endswith(":W"))
    params[key] = -jnp.ones_like(params[key])
    bad = _replace(st, params=params)

    stats = eng.gaussian_node_stats(bad)["trans"]
    assert not bool(stats["proper"])
    assert np.isnan(stats["Syy"]).all()
    assert np.isnan(stats["Syx"]).all()
    assert np.isnan(stats["Sxx"]).all()
    assert np.isposinf(eng.bfe(bad))


@pytest.mark.slow
def test_trial_loop_recovers_lgssm_parameters():
    """Acceptance (cff-7c5o): the Dirichlet-style trial loop — infer with
    current expected parameters, accumulate gaussian_node_stats, MNIW-update,
    roll E-parameters back — recovers the generating transition matrix and
    noise from one-step trials with observed endpoints."""
    rng = _rng()
    a_true, q_true = 0.7, 0.09
    d = 1
    t = _lgssm_template(d, d)
    base = {
        "m0": np.zeros(d), "P0": np.eye(d) * 4.0,  # vague start prior
        "A": np.array([[0.0]]), "boff": np.zeros(d), "Q": np.array([[1.0]]),
        "H": np.eye(d), "h0": np.zeros(d), "R": np.array([[1e-4]]),
    }
    from cffg.core import LearnableSpec

    t.learnables["transition"] = LearnableSpec(
        "transition", "mniw", ("A", "boff", "Q"), sources=("trans",)
    )
    arrays = {**base, "P0": np.eye(d) * 1e-4}  # x0 pinned per trial via :m
    eng = Engine(compile_template(t, arrays=arrays))
    learnables = Learnables(
        eng, priors={"transition": conj.vague_mniw(d, d)}
    )
    for _ in range(400):
        x0 = rng.normal(scale=2.0)
        x1 = a_true * x0 + rng.normal(scale=np.sqrt(q_true))
        state = eng.init_state()
        params = learnables.write(eng, state.params)
        params = set_params(eng, params, {"prior": {"mean": np.array([x0])}})
        state = _replace(state, params=params)
        state = eng.bind_data(state, {"obs": np.array([x1])})
        result = eng.run(state, 15, tol=1e-13)
        result.require_converged()
        learnables.accumulate(eng, result)
    posterior = conj.MNIW(
        m=learnables.params["transition"]["m"],
        lam=learnables.params["transition"]["lam"],
        psi=learnables.params["transition"]["psi"],
        nu=float(learnables.params["transition"]["nu"]),
    )
    a_cur, b_cur, q_cur = posterior.rollover()
    assert abs(a_cur[0, 0] - a_true) < 0.05
    assert abs(b_cur[0]) < 0.05
    assert abs(q_cur[0, 0] - q_true) < 0.03


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_mniw_reporting_covariance_and_64_component_means(dtype):
    from dataclasses import replace
    from cffg.vm.learn import FAMILIES

    posterior = conj.MNIW(
        m=np.zeros((2, 3), dtype=dtype),
        lam=np.eye(3, dtype=dtype),
        psi=np.diag(np.array([2.0, 4.0], dtype=dtype)),
        nu=5.0,
    )
    expected = np.diag(np.array([1.0, 2.0], dtype=dtype))
    np.testing.assert_array_equal(posterior.mean_cov(), expected)
    assert posterior.mean_cov().dtype == dtype
    assert not np.array_equal(posterior.rollover()[2], expected)
    for family_name, given in (("mniw", posterior), ("component_mniw", (posterior,) * 64)):
        family = FAMILIES[family_name]
        params = family.as_params(given)
        report = family.mean(params, "gaussian_linear" if family_name == "mniw" else "gaussian_mixture_linear")
        want = expected if family_name == "mniw" else np.broadcast_to(expected, (64, 2, 2))
        np.testing.assert_array_equal(report["cov"], want)
        assert report["cov"].dtype == dtype
        assert np.all(report["matrix"] == 0)
        assert np.all(report["offset"] == 0)
        params["nu"] = np.full_like(params["nu"], 3.0)
        with pytest.raises(ValueError, match="posterior-mean covariance undefined"):
            family.mean(params, "unused")
    with pytest.raises(ValueError, match="posterior-mean covariance undefined"):
        replace(posterior, nu=2.0).mean_cov()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_centered_mniw_correlated_rows_match_independent_raw_oracle(dtype):
    origin = 2**16 if dtype == np.float32 else 2**32
    mean = np.array([[1., 2., -1.], [-1., .25, 2.], [0., 0., 0.]], dtype)
    # The first row has a rank-one joint covariance; the second is a point.
    root = np.array([1., .5, -.25], dtype)
    covariance = np.zeros((3, 3, 3), dtype)
    covariance[0] = np.outer(root, root)
    weights = np.array([.25, .75, 0.], dtype)
    prior = conj.MNIW(np.array([[.5, -.25, .75]]), np.eye(3), np.array([[3.]]), 5.)
    augmented = np.column_stack((mean[:, 1:], np.ones(3)))
    syy = np.array([[weights @ (mean[:, 0]**2 + covariance[:, 0, 0])]])
    syx = (weights * mean[:, 0]) @ augmented
    syx[:2] += weights @ covariance[:, 0, 1:]
    sxx = augmented.T @ (weights[:, None] * augmented)
    sxx[:2, :2] += np.einsum("n,nij->ij", weights, covariance[:, 1:, 1:])
    reference = prior.update(syy, syx[None], sxx, weights.sum())

    shifted = conj.MNIW(prior.m + [0., 0., origin], prior.lam, prior.psi, prior.nu)
    mean[:, 0] += origin
    mean[-1], covariance[-1] = np.nan, np.nan
    assert shifted.update_centered(mean, covariance, weights * 0) is shifted
    posterior = shifted.update_centered(mean, covariance, weights)
    np.testing.assert_allclose(posterior.m, reference.m + [0., 0., origin], rtol=0, atol=np.spacing(float(origin)))
    np.testing.assert_allclose(posterior.lam, reference.lam)
    np.testing.assert_allclose(posterior.psi, reference.psi)
    assert posterior.nu == reference.nu
    covariance[0, 0, 1] += 2.
    with pytest.raises(ValueError, match="semidefinite|symmetric"):
        shifted.update_centered(mean, covariance, weights)


def test_centered_mniw_rejects_rank_loss_in_stored_precision():
    prior = conj.MNIW(np.zeros((1, 3)), np.eye(3), np.eye(1), 3.)
    mean, covariance = np.zeros((1, 3)), np.eye(3)[None]
    contrast = np.array([1., -1., 0.])
    mean[0, 1:] = 4096.
    good = prior.update_centered(mean, covariance, [1.])
    assert contrast @ good.lam @ contrast == 4.
    mean[0, 1:] = 2.**27
    with pytest.raises(ValueError, match="column precision unresolved at stored precision"):
        prior.update_centered(mean, covariance, [1.])


@pytest.mark.parametrize("regression", [False, True])
def test_joint_samples_match_covariance_precision_logdet_and_conditional_laws(regression):
    from jax import random
    from scipy.special import digamma, multigammaln
    from scipy.stats import chi2, invwishart

    psi = np.array([[3., -.9], [-.9, 1.5]])
    nu, kappa, n = 11.5, 2.5, 8192
    if regression:
        center = np.array([[2., -1., .5], [.3, 4., 1.]])
        lam = np.array([[3., 1., -.4], [1., 2., .5], [-.4, .5, 1.]])
        post = conj.MNIW(center, lam, psi, nu)
    else:
        center = np.array([2., -.5])
        post = conj.NIW(center, kappa, psi, nu)

    parameters, sigma = post.sample(random.key(9183), n)

    def check_mean(values, expected):
        error = np.abs(values.mean(axis=0) - expected)
        assert np.all(error <= 7 * values.std(axis=0, ddof=1) / np.sqrt(len(values)))

    # Sigma^-1 has the Wishart law with scale inv(psi).
    check_mean(sigma, psi / (nu - 3))
    check_mean(np.linalg.inv(sigma), nu * np.linalg.inv(psi))
    d = len(psi)
    log_scale = np.linalg.slogdet(psi)[1]
    logdet = log_scale - d * np.log(2) - digamma((nu - np.arange(d)) / 2).sum()
    check_mean(np.linalg.slogdet(sigma)[1], logdet)
    # The trace term in the inverse-Wishart log density has expectation nu*d.
    log_normalizer = nu * (log_scale - d * np.log(2)) / 2 - multigammaln(nu / 2, d)
    entropy = -log_normalizer + (nu + d + 1) * logdet / 2 + nu * d / 2
    check_mean(-invwishart.logpdf(sigma.transpose(1, 2, 0), df=nu, scale=psi), entropy)
    check_mean(parameters, center)
    delta = parameters - center
    if regression:
        unit = np.linalg.solve(np.linalg.cholesky(sigma), delta) @ np.linalg.cholesky(lam)
    else:
        unit = np.linalg.solve(np.linalg.cholesky(sigma), delta[..., None]) * np.sqrt(kappa)
    unit = unit.reshape(n, -1)
    # The conditional residual is standard normal in either covariance stratum.
    upper = sigma[:, 0, 0] > np.median(sigma[:, 0, 0])
    for group in (unit[upper], unit[~upper]):
        check_mean(group, np.zeros(unit.shape[1]))
        check_mean(group[:, :, None] * group[:, None, :], np.eye(unit.shape[1]))
        qs = np.array([.1, .5, .9])
        squared_radius = (group**2).sum(axis=1)
        below_quantile = squared_radius[:, None] <= chi2.ppf(qs, unit.shape[1])
        check_mean(below_quantile.astype(float), qs)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_joint_samples_shape_replay_independent_keys_and_units(dtype):
    from jax import enable_x64, random

    d = 32
    sd = np.geomspace(1e-9, 1e9, d).astype(dtype)
    psi = sd[:, None] * ((np.eye(d, dtype=dtype) + dtype(.1)) * sd)
    left, right = random.split(random.key(714))
    for post in (conj.NIW(np.zeros(d, dtype), 1., psi, d + 4.),
                 conj.MNIW(np.ones((d, 3), dtype), np.eye(3, dtype=dtype), psi, d + 4.)):
        with enable_x64(False):
            params, cov = post.sample(left)
        again = post.sample(left, (1,))
        other = post.sample(right)
        for a, b, c in zip((params, cov), again, other, strict=True):
            np.testing.assert_array_equal(a, b[0])
            assert a.dtype == dtype and np.isfinite(a).all() and not np.array_equal(a, c)
        for shape in [(2, 3), (0,)]:
            draws, covs = post.sample(left, shape)
            assert draws.shape == shape + params.shape
            assert covs.shape == shape + (d, d)
            np.linalg.cholesky(covs / sd[:, None] / sd)
        assert params.shape == ((d, 3) if isinstance(post, conj.MNIW) else (d,))


def test_joint_samples_accept_fractional_heavy_tails_and_scalar_covariance():
    from jax import random
    from scipy.stats import chi2

    # Degrees between d-1 and d are proper. For d=1, psi / Sigma is chi-square.
    post = conj.NIW(np.array([1.]), 2., np.array([[3.]]), .75)
    with pytest.raises(ValueError, match="undefined"):
        post.mean_cov()
    mu, sigma = post.sample(random.key(86), 4096)
    assert mu.shape == (4096, 1) and sigma.shape == (4096, 1, 1)
    qs = np.array([.1, .5, .9])
    fractions = (3. / sigma[:, 0, 0, None] <= chi2.ppf(qs, .75)).mean(axis=0)
    np.testing.assert_array_less(np.abs(fractions - qs), 7 * np.sqrt(qs * (1 - qs) / len(mu)))


def test_joint_samples_reject_bad_parameters_and_unrepresentable_draws():
    from jax import random

    key = random.key(19)
    psi = np.eye(2, dtype=np.float32)
    for bad in (np.inf, np.nan):
        with pytest.raises(ValueError, match="nu"):
            conj.NIW(np.zeros(2), 1., psi, bad).sample(key)
        with pytest.raises(ValueError, match="kappa"):
            conj.NIW(np.zeros(2), bad, psi, 4).sample(key)
    for make in (lambda: conj.NIW(np.zeros(2), 0., psi, 3),
                 lambda: conj.MNIW(np.ones((2, 3)), np.eye(3), psi, 1),
                 lambda: conj.MNIW(np.ones((2, 3)), np.eye(2), psi, 3),
                 lambda: conj.NIW(np.zeros((2, 1)), 1., psi, 3),
                 lambda: conj.NIW(np.array([0., np.nan]), 1., psi, 3)):
        with pytest.raises(ValueError):
            make().sample(key)
    post = conj.MNIW(np.zeros((2, 2)), psi.copy(), psi.copy(), 4.)
    for matrix in (post.psi, post.lam):
        for bad in ([[1., 1.], [1., 1.]], [[1., np.inf], [np.inf, 1.]],
                    [[1., .8], [.2, 1.]], [[1., .99999994], [.99999994, 1.]]):
            matrix[:] = bad
            with pytest.raises(ValueError, match="positive definite"):
                post.sample(key)
        matrix[:] = psi
    for shape in (-1, 1.5, True):
        with pytest.raises((ValueError, TypeError)):
            post.sample(key, shape)
    with pytest.raises((TypeError, ValueError)):
        post.sample(random.split(key, 2))
    heavy = conj.NIW(np.zeros(1), 1., np.eye(1), np.finfo(float).tiny)
    with pytest.raises(FloatingPointError):
        heavy.sample(key)


def test_joint_sample_fails_when_a_returned_float32_covariance_loses_rank():
    from jax import random

    # The law is proper. In this keyed batch the largest and smallest sample
    # variances along principal axes can no longer both be resolved in float32.
    key = random.key(35)
    post64 = conj.NIW(np.zeros(2), 1., np.eye(2), 1.5)
    _, cov = post64.sample(key, 256)
    sd = np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
    corr = cov / sd[..., None] / sd[:, None, :]
    assert np.linalg.eigvalsh(corr)[:, 0].min() < 2 * np.finfo(np.float32).eps
    post32 = conj.NIW(post64.mu.astype(np.float32), 1., post64.psi.astype(np.float32), post64.nu)
    with pytest.raises(FloatingPointError, match="unresolved"):
        post32.sample(key, 256)
