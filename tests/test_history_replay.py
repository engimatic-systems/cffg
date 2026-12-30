"""D23 replay, independent enumeration and declared late decisions."""

from hashlib import sha256
from pathlib import Path
from time import perf_counter

import jax
import numpy as np
import pytest

from cffg import Colony, RunStatus
from history_cases import EXPECTED, INPUTS, correlated, direct, members, reversal, scalar, sweep
from history_reference import late_choice, late_reference, scalar_tree, vector_tree
from oracles.history_reduction import Status, replay, summarize
from test_exact_colony import gaussian_goal_chain

PRECISIONS = (np.float32, np.float64)
TOLERANCE = EXPECTED["tolerance"]


def test_public_replay_manifest():
    root = Path(__file__).parent
    records = (root / "fixtures/history-v1.sha256").read_text().splitlines()
    assert len(records) == 5 and INPUTS["version"] == "D23-v1"
    for line in records:
        digest, name = line.split()
        assert sha256((root / name).read_bytes()).hexdigest() == digest, name


def check_sweep(output, k, dtype):
    values, status, count, bound = jax.device_get(output)
    error = abs(values - np.asarray(EXPECTED["sweep"]))
    assert np.all(status == Status.OK) and np.isfinite(bound).all() and np.all(bound >= 0)
    assert np.all(count >= 1)
    sizes = np.minimum(k, 2**np.arange(1, 13))
    np.testing.assert_array_equal(count.sum(-1), np.broadcast_to(sizes, count.shape[:2]))
    eps = np.finfo(dtype).eps
    np.testing.assert_allclose(error.max((0, 1)), EXPECTED["max_error"][k-2],
                               atol=TOLERANCE["sweep_eps"][np.dtype(dtype).name]*eps,
                               rtol=TOLERANCE["relative_rounding"])
    mean = error[:, :, 1].mean()
    assert mean == pytest.approx(EXPECTED["mean_position_error"][k-2],
                                 abs=TOLERANCE["mean_eps"]*eps, rel=TOLERANCE["relative_rounding"])
    return mean, error.max((0, 1))


@pytest.mark.parametrize("dtype", PRECISIONS)
def test_forced_reversals_every_total_capacity(dtype):
    with jax.enable_x64(dtype is np.float64):
        model = INPUTS["sweep"]
        assert model["capacities"] == list(range(2, 17))
        assert model["seeds"] == list(range(20, 36))
        exact = scalar_tree(model)
        np.testing.assert_allclose(exact, EXPECTED["sweep"], atol=128*np.finfo(float).eps, rtol=0)
        args = reversal(16, dtype)
        run = jax.jit(sweep)
        collapsed = run(*args, None)
        check_sweep(collapsed, 2, dtype)
        for k in model["capacities"]:
            actual = run(*args, k)
            check_sweep(actual, k, dtype)
            if k == 2:
                for x, y in zip(actual, collapsed, strict=True):
                    np.testing.assert_array_equal(x, y)


@pytest.mark.slow
def test_unpadded_reversal_cost_and_accuracy():
    """One compilation and warmup per K. Report the full batch, including readout."""
    with jax.enable_x64(True):
        model = INPUTS["sweep"]
        scalar_tree(model)
        times = []
        for _ in range(7):
            start = perf_counter()
            exact = scalar_tree(model)
            times.append(perf_counter()-start)
        np.testing.assert_allclose(exact, EXPECTED["sweep"], rtol=0, atol=128*np.finfo(float).eps)
        print(f"enumeration median ms {np.median(times)*1000:.3f}")
        for budget in [None, *model["capacities"]]:
            k = budget or 2
            args = (*reversal(k, np.float64), budget)
            jax.block_until_ready(args)
            start = perf_counter()
            run = jax.jit(sweep).lower(*args).compile()
            build = perf_counter()-start
            jax.block_until_ready(run(*args))
            times = []
            for _ in range(7):
                start = perf_counter()
                output = jax.block_until_ready(run(*args))
                times.append(perf_counter()-start)
            mean, worst = check_sweep(output, k, np.float64)
            label = f"K={k}" if budget is not None else "one per mode"
            print(f"{label} build {build:.3f}s median {np.median(times)*1000:.3f}ms "
                  f"mean |dx| {mean:.5g} max |dp, dx, dv, dlogZ| {worst}", flush=True)


@pytest.mark.parametrize("dtype", PRECISIONS)
def test_correlated_paths_against_joint_conditioning_at_every_prefix(dtype):
    with jax.enable_x64(dtype is np.float64):
        args = correlated(12, dtype)
        eps = TOLERANCE["vector_eps"]*np.finfo(dtype).eps
        trace = jax.device_get(jax.jit(replay)(*args, 12))
        report = trace.reductions
        assert np.all(report.status == Status.OK) and trace.log_evidence[1] == 0.
        assert not report.costs.any() and np.all(report.pairs == -1)
        mass, count, mu, cov = jax.device_get(summarize(report.bank, 2))
        for tick, expected in enumerate(EXPECTED["vector"]):
            ids, logs, means, covs, z = vector_tree(INPUTS["vector"], tick+1)
            np.testing.assert_array_equal(ids, report.bank.mode[tick, :len(ids)])
            assert np.isneginf(report.bank.log_mass[tick, len(ids):]).all()
            for data, ref in zip(report.bank, (logs, ids, means, covs), strict=True):
                np.testing.assert_allclose(data[tick, :len(ids)], ref, rtol=0, atol=eps)
            np.testing.assert_array_equal(count[tick], expected[0])
            for data, ref in zip((np.exp(mass[tick]), mu[tick], cov[tick], z), expected[1:], strict=True):
                np.testing.assert_allclose(data, ref, rtol=0, atol=eps)
            assert trace.log_evidence[:tick+1].sum() == pytest.approx(z, abs=eps)
        for k in (2, 3, 5):
            reduced = jax.jit(replay)(*args, k)
            assert np.all(reduced.reductions.status == Status.OK)
            final = jax.tree.map(lambda a: np.asarray(a[-1]), reduced.reductions.bank)
            _, sizes, _, _ = summarize(final, 2)
            assert (sizes > 0).all() and sizes.sum() == k
            assert reduced.reductions.bound[-1] > 0


@pytest.mark.parametrize("dtype", PRECISIONS)
def test_late_fix_can_change_both_preferred_targets(dtype):
    with jax.enable_x64(dtype is np.float64):
        item = INPUTS["late"]
        prior = scalar(np.outer(item["mode_prior"], item["prior"]).ravel(), [0, 0, 1, 1],
                       item["targets"]*2, item["sd"]**2, 4, dtype)
        args = direct(prior, item["readings"], item["sensor_sd"]**2, 2)
        run = jax.jit(members)
        eps = TOLERANCE["direct_eps"]*np.finfo(dtype).eps
        choices = []
        for k in (2, 4):
            trace = jax.device_get(run(*args, k))
            assert np.all(trace.reductions.status == Status.OK)
            for i, y in enumerate(item["readings"]):
                row = EXPECTED["late"][len(choices)]
                assert row[:2] == [k, y]
                expected = late_reference(item, y, collapse=k == 2)
                l, s, m, v = [x[i, 0, :k] for x in trace.reductions.bank]
                np.testing.assert_array_equal(s, np.repeat([0, 1], k//2))
                w = np.exp(l.astype(float))
                means = m[:, 0] + np.asarray(item["drift"])[s]
                moments = w, means, v[:, 0, 0]
                actual = (*moments, trace.log_evidence[i, 0])
                for a, ref in zip(actual, expected, strict=True):
                    np.testing.assert_allclose(a, ref, rtol=0, atol=eps)
                density = late_choice(item, *moments)
                hit = late_choice(item, *moments, interval=True)
                np.testing.assert_allclose([w @ means, actual[-1], *density, *hit], row[2:],
                                           rtol=0, atol=eps)
                choices.append((density[0], hit[0]))
        assert choices == [(0, 0), (0, 0), (0, 0), (1, 1)]


@pytest.mark.parametrize("dtype", PRECISIONS)
def test_independent_gaussian_members_use_native_colony(dtype):
    """Each member has one Gaussian. There is no external mixing of Colony scores."""
    with jax.enable_x64(dtype is np.float64):
        item = INPUTS["late"]
        colony = Colony()
        expected = []
        for location in item["targets"]:
            template, arrays, _ = gaussian_goal_chain(length=1, mean=location)
            arrays["prior_cov"] = arrays["process_cov"] = np.array([[item["sd"]**2 / 2]])
            arrays["goal_cov"] = np.array([[item["sensor_sd"]**2]])
            prior = scalar([1.], [0], [location], item["sd"]**2, 1, dtype)
            args = direct(prior, item["readings"], item["sensor_sd"]**2, 1)
            trace = jax.device_get(jax.jit(members)(*args, 1))
            for i, y in enumerate(item["readings"]):
                iid = colony.spawn(template, arrays, observations={"g1": [y]})
                b = trace.reductions.bank
                assert trace.reductions.status[i, 0] == Status.OK
                expected.append((iid, b.mean[i, 0, 0], b.cov[i, 0, 0], -trace.log_evidence[i, 0]))
        results = colony.run(10)
        tol = TOLERANCE["direct_eps"]*np.finfo(dtype).eps
        for iid, mean, cov, cost in expected:
            assert results[iid].status is RunStatus.CONVERGED
            m, v = colony.gaussian_marginals(iid)["s1"]
            np.testing.assert_allclose(m, mean, rtol=0, atol=tol)
            np.testing.assert_allclose(v, cov, rtol=0, atol=tol)
            assert results[iid].free_energies[-1] == pytest.approx(cost, abs=tol)
