"""D23 evidence direction, action loss, merge certificates and numerical failures."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import logsumexp, ndtr
from scipy.stats import norm

from history_cases import EXPECTED, INPUTS, correlated, direct, histories, members, scalar
from oracles.history_reduction import Status, reduce_history, replay, summarize

PRECISIONS = (np.float32, np.float64)


def kl_to_matched(weights, means, variance):
    """Integrate over the whole line, splitting the modes to resolve the rare tail."""
    mu = weights @ means
    cov = variance + weights @ (means - mu)**2

    def integrand(x):
        log_p = logsumexp(norm.logpdf(x, means, np.sqrt(variance)), b=weights)
        return np.exp(log_p) * (log_p - norm.logpdf(x, mu, np.sqrt(cov)))

    edge = means.mean()
    return sum(quad(integrand, a, b, epsabs=1e-12)[0] for a, b in
               [(-np.inf, edge), (edge, np.inf)])


@pytest.mark.parametrize("dtype", PRECISIONS)
def test_small_forward_cost_can_reverse_a_declared_tail_decision(dtype):
    with jax.enable_x64(dtype is np.float64):
        item = INPUTS["tail"]
        expected = EXPECTED["tail"]
        p, m = np.asarray(item["prior"]), np.asarray(item["means"])
        prior = scalar(p, [0, 0], m, item["variance"], 2, dtype)
        compressed = reduce_history(prior, 1, width=1)
        eps = EXPECTED["tolerance"]["direct_eps"] * np.finfo(dtype).eps
        assert compressed.status == Status.OK
        assert compressed.bank.mean[0, 0] == pytest.approx(expected["mean"], abs=eps)
        assert compressed.bank.cov[0, 0, 0] == pytest.approx(expected["variance"], abs=eps)
        assert compressed.bound == pytest.approx(expected["bound"], abs=eps)
        assert 0 < kl_to_matched(p, m, item["variance"]) < float(compressed.bound)
        args = direct(prior, item["readings"], item["sensor_variance"], 1)
        run = jax.jit(members)
        full, merged = (jax.device_get(run(*args, k)) for k in (2, 1))
        delta = merged.log_evidence[:, 0] - full.log_evidence[:, 0]
        assert delta[0] > 0 > delta[1]
        np.testing.assert_allclose(delta, expected["log_evidence_change"], atol=eps, rtol=eps)

        # A single normalizer across the action/event table preserves relative stakes.
        log_preference = -np.asarray(item["loss"])
        log_preference -= logsumexp(log_preference)
        decisions = []
        for i, trace in enumerate((full, merged)):
            assert np.all(trace.reductions.status == Status.OK)
            logp, _, mu, cov = [x[1, 0] for x in trace.reductions.bank]
            risk = np.exp(logp) @ ndtr((mu[:, 0]-item["threshold"])/np.sqrt(cov[:, 0, 0]))
            # Relative error matters even for the tiny posterior tail.
            assert risk == pytest.approx(expected["posterior_tail"][i], rel=eps, abs=0)
            choice = np.argmin(-log_preference @ [1-risk, risk])
            decisions.append(item["actions"][choice])
        assert decisions == expected["actions"] == ["pay", "risk"]


@pytest.mark.parametrize("dtype", PRECISIONS)
def test_future_log_evidence_changes_both_ways_at_every_capacity(dtype):
    with jax.enable_x64(dtype is np.float64):
        item = INPUTS["sign"]
        variance, noise = item["variance"], item["sensor_variance"]
        assert 0 < kl_to_matched(np.full(2, .5), np.array(item["means"]), variance) < .5*np.log(10)
        run = jax.jit(members)
        eps = EXPECTED["tolerance"]["direct_eps"] * np.finfo(dtype).eps
        for k in INPUTS["sweep"]["capacities"]:
            # Only the first pair is six units apart. The rest are at least eight apart.
            means = np.r_[item["means"], item["spacing"]*np.arange(1, k)]
            prior = scalar(np.full(k+1, 1/(k+1)), [0, 0]+[1]*(k-1), means, variance, 17, dtype)
            args = direct(prior, item["readings"], noise, 2)
            reduced = jax.device_get(run(*args, k))
            report = reduced.reductions
            assert np.all(report.status == Status.OK)
            np.testing.assert_array_equal(report.pairs[:, 0, 0], [[0, 1], [0, 1]])
            assert np.all(report.pairs[:, 0, 1:] == -1)
            np.testing.assert_allclose(report.bound, np.log(10)/(k+1), atol=eps, rtol=0)
            y = np.asarray(item["readings"])[:, None]
            logp = norm.logpdf(y, means, np.sqrt(variance+noise))
            original = logsumexp(logp, axis=1) - np.log(k+1)
            matched = np.logaddexp(np.log(2)+norm.logpdf(y[:, 0], scale=np.sqrt(10+noise)),
                                   logsumexp(logp[:, 2:], axis=1)) - np.log(k+1)
            delta = original - reduced.log_evidence[:, 0]
            np.testing.assert_allclose(reduced.log_evidence[:, 0], matched, rtol=0, atol=eps)
            assert delta[0] < 0 < delta[1]


@pytest.mark.parametrize("dtype", PRECISIONS)
def test_mode_moments_and_local_cost_telescope_without_an_intervening_reading(dtype):
    with jax.enable_x64(dtype is np.float64):
        means = np.array([[-2., 1.], [4., -2.], [.5, .8], [2., 3.], [1., .6]])
        cov = np.array([[[2., .35], [.35, 1.]], [[.5, -.1], [-.1, 2.]],
                        [[1., .23], [.23, 2.]], [[3., .5], [.5, 1.]], [[1., .1], [.1, 1.]]])
        mode = np.array([7, 2, 7, 2, 7])
        p = np.array([.12, .26, .1, .21, .31])
        bank = histories(p, mode, means, cov, width=6, dtype=dtype)
        with jax.disable_jit():
            eager = reduce_history(bank, 2, width=2)
        run = jax.jit(lambda b: reduce_history(b, 2, width=2))
        result = jax.device_get(run(bank))
        assert result.status == Status.OK
        tol = 128*np.finfo(dtype).eps
        for a, b in zip(jax.tree.leaves(eager), jax.tree.leaves(result), strict=True):
            np.testing.assert_allclose(a, b, atol=tol, rtol=tol)
        np.testing.assert_array_equal(result.bank.mode, [7, 2])
        assert np.all(result.pairs[3:] == -1)
        assert np.all(result.costs[:3] > 0) and np.all(result.costs[3:] == 0)
        expected = -p @ np.linalg.slogdet(cov)[1]
        for i, label in enumerate(result.bank.mode):
            selected = mode == label
            weight = p[selected].sum()
            prob = p[selected]/weight
            mean = prob @ means[selected]
            second = cov[selected] + np.einsum("ni,nj->nij", means[selected], means[selected])
            block = np.einsum("n,nij->ij", prob, second) - np.outer(mean, mean)
            np.testing.assert_allclose(result.bank.mean[i], mean, rtol=0, atol=tol)
            np.testing.assert_allclose(result.bank.cov[i], block, rtol=0, atol=tol)
            assert result.bank.log_mass[i] == pytest.approx(np.log(weight), abs=tol)
            expected += weight * np.linalg.slogdet(block)[1]
        assert result.bound == pytest.approx(expected/2, abs=tol)


@pytest.mark.parametrize("dtype", PRECISIONS)
def test_impossible_improper_and_sparse_members_are_isolated(dtype):
    with jax.enable_x64(dtype is np.float64):
        eps = np.finfo(dtype).eps
        prior, *_ = correlated(3, dtype)
        # Unused storage is not a broad Gaussian. It carries no mass.
        prior = prior._replace(cov=prior.cov.at[2].set(jnp.nan), mean=prior.mean.at[2].set(jnp.nan))
        large = prior._replace(log_mass=jnp.array([-1/eps, -1/eps, -jnp.inf], dtype))
        rare = prior._replace(log_mass=jnp.array([0, -1000, -jnp.inf], dtype))
        impossible = prior._replace(log_mass=jnp.full((3,), -jnp.inf, dtype))
        unsound = [prior._replace(log_mass=prior.log_mass.at[1].set(x)) for x in (jnp.nan, jnp.inf)]
        unsound += [prior._replace(cov=prior.cov.at[0].set(b)) for b in
                    (jnp.array([[1., .5], [.3, 1.]], dtype), jnp.zeros((2, 2), dtype),
                     jnp.array([[1., 2.], [2., 1.]], dtype), jnp.full((2, 2), jnp.inf, dtype))]
        unsound += [prior._replace(mode=prior.mode.at[1].set(-1))]
        skew = prior._replace(cov=prior.cov.at[1, 0, 1].add(2*eps))
        batch = [large, rare, skew, impossible, prior, *unsound]
        capacities = jnp.full((len(batch),), 2).at[4].set(1)
        batched = jax.tree.map(lambda *xs: jnp.stack(xs), *batch)
        run = jax.jit(jax.vmap(lambda b, k: reduce_history(b, k, width=3)))
        out = run(batched, capacities)
        np.testing.assert_array_equal(out.status, [Status.OK]*3 + [Status.EMPTY, Status.CAPACITY]
                                      + [Status.INVALID]*len(unsound))
        assert np.isneginf(out.bank.log_mass[3:]).all() and np.isnan(out.bound[3:]).all()
        np.testing.assert_allclose(out.bank.log_mass[0, :2], -np.log(2.), atol=eps, rtol=0)
        assert out.bank.log_mass[1, 1] == -1000 and np.isneginf(out.bank.log_mass[1, 2])
        assert out.bank.cov[2, 1, 0, 1] == out.bank.cov[2, 1, 1, 0]


@pytest.mark.parametrize("dtype", PRECISIONS)
def test_duplicate_costs_tie_by_slot_and_large_covariance_is_resolved(dtype):
    with jax.enable_x64(dtype is np.float64):
        # A hundred coordinates and three equal-cost choices exercise the vector path.
        d = 100
        m = np.zeros((4, d))
        m[3, 0] = 100.
        v = np.repeat(np.eye(d)[None], 4, axis=0)
        b = histories(np.full(4, .25), [1]*4, m, v, width=4, dtype=dtype)
        result = jax.jit(lambda x: reduce_history(x, 1, width=1))(b)
        assert result.status == Status.OK
        np.testing.assert_array_equal(result.pairs, [[0, 1], [0, 2], [0, 3]])
        expected = np.eye(d)
        expected[0, 0] += 3*100**2/16
        np.testing.assert_allclose(result.bank.cov[0], expected, rtol=64*np.finfo(dtype).eps, atol=0)
        assert result.bound == pytest.approx(.5*np.log(expected[0, 0]), rel=64*np.finfo(dtype).eps)


@pytest.mark.parametrize("dtype", PRECISIONS)
def test_reachability_and_failure_status_follow_each_independent_tape(dtype):
    with jax.enable_x64(dtype is np.float64):
        prior, motion, sensor, y, observed = correlated(4, dtype)
        log_t = motion.log_transition.at[0].set(jnp.array([[0., 0.], [-jnp.inf, -jnp.inf]], dtype))
        log_t = log_t.at[1].set(jnp.array([[-jnp.inf, 0.], [0., -jnp.inf]], dtype))
        motion = motion._replace(log_transition=log_t)
        empty = motion._replace(log_transition=log_t.at[1].set(-jnp.inf))
        invalid = motion._replace(log_transition=log_t.at[2].set(0.))
        bad_noise = motion._replace(noise=motion.noise.at[1, 0, 0, 0].set(-1.))
        motions = jax.tree.map(lambda *x: jnp.stack(x), motion, empty, invalid,
                               bad_noise, motion, motion)
        ys = jnp.stack([y, y, y, y, y.at[2].set(jnp.nan), y.at[2].set(jnp.finfo(dtype).max)])
        batch = jax.jit(jax.vmap(replay, in_axes=(None, 0, None, 0, None, None)))
        actual = jax.device_get(batch(prior, motions, sensor, ys, observed, 4))
        report = actual.reductions
        np.testing.assert_array_equal(report.status, [
            [0, 0, 0, 0], [0, 0, Status.EMPTY, Status.EMPTY],
            [0, 0, 0, Status.INVALID], [0, 0, Status.INVALID, Status.INVALID],
            [0, 0, Status.INVALID, Status.INVALID], [0, 0, Status.NUMERIC, Status.NUMERIC],
        ])
        assert not actual.log_evidence[:, 1].any()
        failed = report.status != Status.OK
        assert np.isnan(actual.log_evidence[failed]).all()
        assert np.isneginf(report.bank.log_mass[failed]).all()

        single = jax.jit(replay)(prior, motion, sensor, y, observed, 4)
        mass, count, _, _ = summarize(single.reductions.bank, 2)
        np.testing.assert_array_equal(count, [[1, 1], [2, 0], [0, 2], [2, 2]])
        np.testing.assert_array_equal(np.isneginf(mass), np.array(count) == 0)
        collapsed = jax.jit(replay)(prior, motion, sensor, y, observed, None)
        assert np.all(collapsed.reductions.status == Status.OK)
        reduced_mass, reduced_count, _, _ = summarize(collapsed.reductions.bank, 2)
        np.testing.assert_array_equal(reduced_count, [[1, 1], [1, 0], [0, 1], [1, 1]])
        np.testing.assert_allclose(reduced_mass[:3], mass[:3], atol=128*np.finfo(dtype).eps, rtol=0)
        for member, isolated in zip(jax.tree.leaves(actual), jax.tree.leaves(single), strict=True):
            np.testing.assert_allclose(member[0], isolated, rtol=0, atol=128*np.finfo(dtype).eps)


@pytest.mark.parametrize("dtype", PRECISIONS)
def test_missing_fixes_over_a_hundred_reversal_lengths_are_vacuous(dtype):
    with jax.enable_x64(dtype is np.float64):
        prior, step, sensor, _, _ = correlated(2, dtype)
        horizon = 100 * len(INPUTS["sweep"]["actions"])
        identity = jnp.log(jnp.eye(2, dtype=dtype))
        step = step._replace(log_transition=jnp.broadcast_to(identity, step.log_transition.shape))
        motion = jax.tree.map(lambda x: jnp.broadcast_to(x[0], (horizon-1, *x.shape[1:])), step)
        values = jnp.full((horizon, 2), jnp.nan, dtype)
        never = jnp.zeros(horizon, bool)
        trace = jax.jit(replay)(prior, motion, sensor, values, never, 2)
        assert np.all(trace.reductions.status == Status.OK)
        assert not trace.log_evidence.any() and not trace.reductions.costs.any()
        np.testing.assert_allclose(trace.reductions.bank.log_mass,
                                   np.broadcast_to(prior.log_mass, (horizon, 2)),
                                   rtol=0, atol=32*np.finfo(dtype).eps)
        assert np.isfinite(trace.reductions.bank.cov).all()


@pytest.mark.parametrize("dtype", PRECISIONS)
def test_common_log_scale_does_not_change_conditional_weights(dtype):
    with jax.enable_x64(dtype is np.float64):
        eps = np.finfo(dtype).eps
        prior = scalar([.8, .2], [0, 1], [1., 1.], 1., 2, dtype)
        args = direct(prior, [1/eps], 1., 2)
        fixed = jax.jit(members)(*args, 2)
        assert fixed.reductions.status[0, 0] == Status.OK
        np.testing.assert_allclose(fixed.reductions.bank.log_mass[0, 0],
                                   prior.log_mass, atol=32*eps, rtol=0)

        # The two histories are equally plausible conditional on a very rare mode.
        rare = scalar([1., 1., 1.], [0, 1, 1], [0., 1., 3.], 1., 3, dtype)
        rare = rare._replace(log_mass=jnp.array([0., -1/eps**2, -1/eps**2], dtype))
        out = reduce_history(rare, 2, width=2)
        assert out.status == Status.OK
        assert out.bank.mean[1, 0] == pytest.approx(2., abs=32*eps)
        assert out.bank.cov[1, 0, 0] == pytest.approx(2., abs=32*eps)
