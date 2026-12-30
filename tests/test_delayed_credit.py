"""D16 endpoint rewards, frozen path law and the separate parameter projection."""

from itertools import product
from math import fsum

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cffg import Engine, RunStatus, compile_template
from cffg.agents.hierarchy import Hierarchy
from cffg.agents.hierarchy_kernel import child_message, initial_cost, parent_message, rollover
from cffg.models.rollout import build_rollout


HOLD, PROBE, COPY = range(3)


def problem(dtype):
    start = np.array([[1., 0.]], dtype=dtype)
    transition = np.array([[np.eye(2), np.full((2, 2), .5), np.eye(2)]], dtype=dtype)
    emission = np.array([[.9, .1], [.1, .9]], dtype=dtype)
    return start, transition, emission


def logs(x):
    with np.errstate(divide="ignore"):
        return jnp.asarray(np.log(x))


def negative_entropy(p):
    positive = p[p > 0]
    return positive @ np.log(positive)


@jax.jit
def transport(reverse, old_moves, old_readings, action, reading):
    """All events in these arrays share a single diagnostic cutoff and version."""
    _, size, _ = reverse.shape
    moves = jnp.einsum("rji,riuab->rjuab", reverse, old_moves)
    readings = jnp.einsum("rji,riyb->rjyb", reverse, old_readings)
    endpoint = jnp.eye(size, dtype=reverse.dtype)
    moves = moves.at[:, :, action].add(jnp.einsum("rji,jk->rjki", reverse, endpoint))
    sample = jax.nn.one_hot(reading, readings.shape[2], dtype=reverse.dtype)
    return moves, readings + jnp.einsum("y,ij->iyj", sample, endpoint)[None]


def period(start, transition, emission, tape):
    regimes, size = start.shape
    prior = start.sum(1)
    conditional = np.divide(start, prior[:, None], out=np.full_like(start, 1 / size),
                            where=prior[:, None] > 0)
    frontier, cavity = logs(conditional), jnp.zeros(regimes, start.dtype)
    costs = initial_cost(frontier)
    lo, residual = jnp.zeros_like(costs), jnp.zeros_like(cavity)
    moves = jnp.zeros((regimes, size, *transition.shape[1:]), start.dtype)
    sensors = jnp.zeros((regimes, size, *emission.shape), start.dtype)
    log_b, log_a = logs(transition), logs(emission)
    for _, applied, reading in tape:
        code = -1 if reading is None else reading
        frontier, costs, reverse, cavity, lo, residual, finite = child_message(
            frontier, cavity, costs, log_b[:, applied], log_a, code, lo, residual)
        assert finite
        moves, sensors = transport(reverse, moves, sensors, applied, code)
    z, log_joint, terms, _ = parent_message(logs(prior), cavity, frontier, costs, reverse)
    if np.isneginf(z):
        return None
    assert np.isfinite(z)
    q = np.exp(np.asarray(log_joint))
    return (q, np.einsum("rx,rxuji->ruji", q, moves),
            np.einsum("rx,rxyj->yj", q, sensors), np.asarray(terms),
            -float(z), moves.nbytes + sensors.nbytes)


def enumerate_paths(start, b, a, tape):
    """Explicitly enumerate even the unobserved emission variables."""
    start, b, a = (array.astype(float) for array in (start, b, a))
    regimes, n = start.shape
    prior = start.sum(1)
    moves = np.zeros_like(b)
    sensors = np.zeros_like(a)
    endpoint = np.zeros_like(start)
    costs = np.zeros(3)
    weights = []
    outcomes = [range(len(a)) if y is None else [y] for _, _, y in tape]
    for r in range(regimes):
        for x in product(range(n), repeat=len(tape)+1):
            if not start[r, x[0]]:
                continue
            motion = np.prod([b[r, u, x[t+1], x[t]] for t, (_, u, _) in enumerate(tape)])
            for obs in product(*outcomes):
                sensing = np.prod([a[y, x[t+1]] for t, y in enumerate(obs)])
                weight = start[r, x[0]] * motion * sensing
                if weight == 0:
                    continue
                weights.append(weight)
                endpoint[r, x[-1]] += weight
                costs -= weight * np.log([start[r, x[0]] / prior[r], motion, sensing])
                for t, (_, u, y) in enumerate(tape):
                    moves[r, u, x[t+1], x[t]] += weight
                    if y is not None:
                        sensors[y, x[t+1]] += weight
    z = fsum(weights)
    if z == 0:
        return None
    joint = endpoint / z
    regime = joint.sum(1)
    live = regime > 0
    kl = regime[live] @ np.log(regime[live] / prior[live])
    end = negative_entropy(joint)
    conditional = negative_entropy(np.asarray(weights)/z) - end
    ledger = np.array([kl, *(costs/z), conditional, end, -negative_entropy(regime)])
    return joint, moves/z, sensors/z, ledger, -np.log(z)


def rollout(start, b, a, tape, schedule):
    """One native template with a joint state and clamped applied actions."""
    nr, nu, nx, _ = b.shape
    tables = np.einsum("ruji,rs->urjsi", b, np.eye(nr)).reshape(nu, nr*nx, nr*nx)
    t, arrays = build_rollout(
        "joint", steps=len(tape), past=len(tape), d=start.ravel(), A=np.tile(a, nr),
        c=np.full(len(a), 1/len(a)), e=np.full(nu, 1/nu), Bs=tables)
    engine = Engine(compile_template(t, arrays=arrays), schedule=schedule)
    observations = {k: v for i, (_, u, y) in enumerate(tape, 1)
                    for k, v in ((f"act{i}", u), (f"obs{i}", y))}
    state = engine.bind_data(engine.init_state(), observations)
    result = engine.run(state, 64, tol=32 * np.finfo(start.dtype).eps)
    if result.status is RunStatus.INFEASIBLE:
        assert np.isposinf(engine.bfe(result.state))
        return None
    state = result.require_converged()
    nodes = engine.node_beliefs(state)
    moves, sensors = np.zeros_like(b), np.zeros_like(a)
    for t, (_, _, y) in enumerate(tape, 1):
        pair = nodes[f"tm{t}"].reshape(nr, nx, nr, nx, nu)
        moves += np.einsum("rjriu->ruji", pair)
        if y is not None:
            sensors += nodes[f"obs{t}"].reshape(len(a), nr, nx).sum(1)
    q = engine.marginals(state)[f"zt{len(tape)}"].reshape(nr, nx)
    return q, moves, sensors, engine.fe_breakdown(state).total


def compare(start, transition, emission, tape):
    inputs = start, transition, emission, tape
    known = enumerate_paths(*inputs)
    tol = 128 * np.finfo(start.dtype).eps
    for eager in (False, True):
        with jax.disable_jit(eager):
            observed = period(*inputs)
        if known is None:
            assert observed is None
        else:
            for got, wanted in zip(observed[:5], known, strict=True):
                np.testing.assert_allclose(got, wanted, atol=tol, rtol=tol)
            assert fsum(observed[3]) == pytest.approx(known[4], abs=tol)
    for schedule in ("two_pass", "flood"):
        actual = rollout(*inputs, schedule)
        if known is None:
            assert actual is None
        else:
            for got, wanted in zip(actual, (*known[:3], known[-1]), strict=True):
                np.testing.assert_allclose(got, wanted, atol=tol, rtol=tol)
    return observed


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_later_observation_changes_applied_joint_without_training_a_missing_sensor(dtype):
    with jax.enable_x64(dtype is np.float64):
        model = problem(dtype)
        tape = [(HOLD, PROBE, None), (COPY, COPY, 1)]
        _, filtered, first, _, cost, _ = compare(*model, tape[:1])
        assert cost == pytest.approx(0., abs=8*np.finfo(dtype).eps)
        assert filtered[0, PROBE, 1, 0] == pytest.approx(.5)
        assert first.sum() == 0
        _, smoothed, sensors, _, cost, _ = compare(*model, tape)
        assert cost == pytest.approx(np.log(2))
        assert smoothed[0, PROBE, 1, 0] == pytest.approx(.9)
        np.testing.assert_allclose(smoothed[0, COPY], np.diag([.1, .9]), atol=4*np.finfo(dtype).eps)
        assert smoothed[0, HOLD].sum() == 0
        np.testing.assert_allclose(sensors, [[0., 0.], [.1, .9]], atol=4*np.finfo(dtype).eps)


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_each_reward_and_ledger_term_at_a_sparse_correlated_boundary(dtype):
    with jax.enable_x64(dtype is np.float64):
        _, b, a = problem(dtype)
        prior = np.array([[.38, .12], [0., .5], [0., 0.]], dtype)
        kernels = np.repeat(b, 3, axis=0)
        kernels[1, PROBE] = np.array([[.8, .3], [.2, .7]])
        tape = [(COPY, PROBE, 0), (HOLD, COPY, None), (PROBE, PROBE, 1)]
        compare(prior, kernels, a, tape)
        _, _, sensors, _, cost, _ = compare(prior, kernels, np.full_like(a, .5), tape)
        assert cost == pytest.approx(2 * np.log(2))
        assert sensors.sum() == pytest.approx(2.)
        impossible = [(COPY, COPY, 1), (COPY, COPY, 0)]
        assert compare(prior, kernels, np.eye(2, dtype=dtype), impossible) is None


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
@pytest.mark.parametrize("dependence", ("missing", "source_only", "destination"))
def test_slow_destination_needs_evidence_beyond_a_source_odds_change(dtype, dependence):
    from test_hierarchy import tables

    with jax.enable_x64(dtype is np.float64):
        p, t, initial, b, a = tables(dtype)
        hierarchy = Hierarchy.from_tables(p, t, initial, b, a, thickness=2)
        hierarchy.step(1).require_converged()
        joint = hierarchy.step(None).require_converged().joint
        prior, boundary, costs, predicted = rollover(logs(joint), logs(t))
        tol = 128*np.finfo(dtype).eps
        np.testing.assert_allclose(hierarchy.parent_statistics, predicted, atol=tol)
        pair = t[:, :, None] * joint[None, :, :]
        marginal = pair.sum(1)
        np.testing.assert_allclose(marginal, hierarchy.current_joint, atol=tol)
        reverse_slow = np.divide(pair, marginal[:, None], out=np.zeros_like(pair),
                                 where=marginal[:, None] > 0)
        if dependence == "source_only":
            b = np.stack([b[0], b[0]])
        y = -1 if dependence == "missing" else 1
        front, costs, reverse, cavity, *_, finite = child_message(
            boundary, jnp.zeros_like(prior), costs, logs(b), logs(a), y)
        assert finite
        z, endpoint, terms, _ = parent_message(prior, cavity, front, costs, reverse)
        credit = np.einsum("sj,sji,sri->sr", np.exp(endpoint), reverse, reverse_slow)

        expected = np.zeros_like(t, dtype=float)
        for r, i, s, j in product(range(2), repeat=4):
            likelihood = 1. if y < 0 else a[y, j]
            expected[s, r] += float(joint[r, i]) * t[s, r] * b[s, j, i] * likelihood
        exact = -np.log(expected.sum())
        np.testing.assert_allclose(credit, expected / expected.sum(), atol=tol)
        np.testing.assert_allclose([-float(z), fsum(terms)], exact, atol=tol)
        score = credit - t * credit.sum(axis=0)
        if dependence == "destination":
            assert np.max(np.abs(score)) > 1.e-3
        else:
            np.testing.assert_allclose(score, 0., atol=tol)
            if dependence == "source_only":
                assert np.max(np.abs(credit - predicted)) > 1.e-3
            else:
                np.testing.assert_allclose(credit, predicted, atol=tol)
                assert exact == pytest.approx(0., abs=tol)


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_bounded_endpoint_recursion_preserves_late_credit_and_exposes_lag_bias(dtype):
    with jax.enable_x64(dtype is np.float64):
        start, b, a = problem(dtype)
        sizes = set()
        for length in (2, 20, 200):
            tape = [(HOLD, PROBE, None)] + [(COPY, COPY, None)] * (length-2) + [(COPY, COPY, 1)]
            q, counts, sensors, ledger, cost, size = period(start, b, a, tape)
            sizes.add(size)
            # Under exact copying all intermediate states equal the final endpoint.
            tol = 64*np.finfo(dtype).eps
            np.testing.assert_allclose(q, [[.1, .9]], atol=tol)
            np.testing.assert_allclose(counts[0, PROBE, :, 0], [.1, .9], atol=tol)
            np.testing.assert_allclose(counts[0, COPY], np.diag([.1, .9]) * (length-1),
                                       atol=tol, rtol=tol)
            assert cost == pytest.approx(np.log(2.), abs=tol)
            assert fsum(ledger) == pytest.approx(cost, abs=tol*length)
            assert sensors.sum() == pytest.approx(1., abs=tol)
            if length > 2:
                _, censored, missing, _, before, _ = period(start, b, a, tape[:2])
                assert missing.sum() == 0 and before == pytest.approx(0., abs=tol)
                gap = counts[0, PROBE, 1, 0] - censored[0, PROBE, 1, 0]
                assert gap == pytest.approx(.4, abs=tol)
        assert len(sizes) == 1


def test_beta_variance_and_two_future_draws_distinguish_the_projection():
    from fractions import Fraction as F

    def moments(success, failure):
        total = success + failure
        return success / total, success*(success+1)/(total*(total+1))

    def variance(pair):
        first, second = pair
        return second - first*first

    prior = moments(F(1), F(1))
    unearned = moments(F(3, 2), F(3, 2))
    assert variance(prior) == F(1, 12) and variance(unearned) == F(1, 16)
    # Marginalize the unknown destination inside the likelihood, including missing data.
    def posterior(likelihood):
        weights = [p * l for p, l in zip((prior[0], 1-prior[0]), likelihood, strict=True)]
        components = (moments(F(2), F(1)), moments(F(1), F(2)))
        return tuple(sum(w*c[k] for w, c in zip(weights, components, strict=True)) / sum(weights)
                     for k in range(2))

    assert posterior((1, 1)) == posterior((F(1, 2), F(1, 2))) == prior
    exact = posterior((F(9, 10), F(1, 10)))
    projected = moments(F(19, 10), F(11, 10))
    assert exact[0] == projected[0] == F(19, 30)
    assert exact[1] == F(7, 15) and projected[1] == F(551, 1200)
    assert projected[1] - exact[1] == variance(projected) - variance(exact) == -F(3, 400)
