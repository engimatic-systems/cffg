"""D12 numerical witnesses and cold compilation measurement for the hybrid scan."""

import json
import re
import sys
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cffg import RunStatus
from cffg.vm.separator import solve_hybrid
from cffg.vm.runtime_types import InferenceError

from cffg.kernels.hybrid_chain import Gate, HybridChain, solve
from cffg.kernels.hybrid_separator import (
    Moments, Natural, canonical, categorical_adapter, gaussian_adapter,
)


def model(steps, d=2, k=2, dtype=np.float64):
    """Nonzero state-dependent logits and unequal destination channels."""
    rng = np.random.default_rng(421)
    eye = np.eye(d)
    shape = steps + 1, k
    sites = Natural(rng.normal(0., .2, shape), rng.normal(0., .25, (*shape, d)),
                    rng.uniform(.8, 1.2, (*shape, 1, 1)) * eye)
    matrix = rng.uniform(.55, .85, (steps, k, 1, 1)) * eye
    matrix += rng.normal(0., .04, matrix.shape) / np.sqrt(d)
    bias = rng.normal(0., .15, (steps, k, d))
    cov = rng.uniform(.75, 1.25, (steps, k, 1, 1)) * eye
    gate = Gate(rng.normal(0., .35, (steps, k, k-1, d)) / np.sqrt(d),
                rng.normal(0., .3, (steps, k, k-1)))
    problem = HybridChain(sites, matrix, bias, cov, np.zeros((steps, k, k)), gate)
    return jax.tree.map(lambda x: np.asarray(x, dtype), problem)


compiled = jax.jit(solve)
budgets = dict(fixed_xi=None, max_iterations=256, max_backtracks=24, tolerance=None)


def inventory(lowered):
    text = lowered.as_text()
    # Count operations, not textual byte size, which includes dimension digits.
    ops = re.findall(r"\bstablehlo\.([a-z0-9_]+)", text)
    return len(ops), ops.count("while"), text.count("func.func ")


def cold_compile(steps, width, dtype):
    """One fresh process per shape. Time lowering, XLA and execution separately."""
    if jax.config.jax_enable_compilation_cache:
        raise RuntimeError("disable the persistent JAX cache for a cold measurement")
    with jax.enable_x64(dtype == np.float64):
        args = jax.device_put(model(steps, d=width, dtype=dtype))
        jax.block_until_ready(args)
        t0 = perf_counter()
        lowered = compiled.lower(args, **budgets)
        t1 = perf_counter()
        executable = lowered.compile()
        t2 = perf_counter()
        answer = jax.block_until_ready(executable(args, **budgets))
        t3 = perf_counter()
        print(json.dumps(dict(steps=steps, width=width, dtype=np.dtype(dtype).name,
                              backend=jax.default_backend(), jax=jax.__version__,
                              lowering=t1-t0, xla=t2-t1, first_call=t3-t2,
                              operations=inventory(lowered), status=int(answer.status),
                              iterations=int(answer.iterations),
                              residual=float(answer.evaluation.residual))), flush=True)
        if t2 - t1 >= 10.:
            raise SystemExit("cold XLA compile gate failed")
        if int(answer.status) != 0:
            raise SystemExit("cold solve did not converge")


def scalar(args):
    h = len(args["matrix"])
    sites = Natural(args["site_constant"], args["site_linear"][..., None],
                    args["site_precision"][..., None, None])
    gate = Gate(args["weights"][..., None, None], args["offsets"][..., None])
    return HybridChain(sites, args["matrix"][..., None, None], args["bias"][..., None],
                       args["noise"][..., None, None], np.zeros((h, 2, 2), sites.constant.dtype), gate)


@pytest.mark.parametrize("x64", [True, False])
@pytest.mark.parametrize("time,independent", [(2, False), (3, False), (4, True)])
def test_fixed_bound_matches_independent_ec_and_decoupled_enumeration(time, independent, x64):
    from oracles.hybrid_separator import solve as reference
    from test_hybrid_separator_derivation import build, enumerate_chain, fixture

    dtype = np.float64 if x64 else np.float32
    args = fixture(time, dtype, independent=independent)
    expected = reference(*build(args))
    literal = enumerate_chain(**args)
    tol = 2e-8 if x64 else .002
    with jax.enable_x64(x64):
        solved = solve_hybrid(scalar(args), fixed_xi=args["c"][..., None]**2)
    result = solved.require_converged()
    b = result.evaluation.regions
    assert b.mean.dtype == dtype
    assert solved.metadata["approximate"] and solved.metadata["jj_bound"]
    assert solved.metadata["history_projection"] == (time > 2)
    assert solved.metadata["evidence_bound"] is None
    assert not solved.metadata["fitted_auxiliaries"]
    assert solved.residual <= 64 * np.finfo(dtype).eps**.75
    assert len(solved.ledger.entries) == 3*(time-1) + (time-2) + time
    assert sum(e.total for e in solved.ledger.entries) == pytest.approx(solved.ledger.total)
    assert solved.ledger.total == pytest.approx(expected.free_energy, abs=tol)
    assert solved.ledger.total == pytest.approx(result.evaluation.dual, abs=tol)
    assert {e.owner_kind for e in solved.ledger.entries if e.bound_direction} == {"recurrence"}
    for t, (region, messages) in enumerate(zip(expected.regions, expected.messages, strict=True)):
        p, m, v = b.probability[t], b.mean[t], b.covariance[t]
        np.testing.assert_allclose(p, region.probability, atol=tol)
        np.testing.assert_allclose(m, region.mean, atol=tol)
        np.testing.assert_allclose(v, region.covariance, atol=tol)
        for message, ref in zip((result.point.left, result.point.right), messages, strict=True):
            for value, oracle in zip(message, ref.arrays(), strict=True):
                np.testing.assert_allclose(value[t], oracle, atol=tol)
        if time == 2 or independent:
            np.testing.assert_allclose(p, literal["pair"][t], atol=tol)
            np.testing.assert_allclose(p[..., None] * m, literal["first"][t], atol=tol)
            second = v + m[..., :, None] * m[..., None, :]
            np.testing.assert_allclose(p[..., None, None] * second, literal["second"][t], atol=tol)
            assert solved.ledger.total == pytest.approx(literal["free_energy"], abs=tol)
        elif x64:
            assert 1.e-8 < abs(solved.ledger.total - literal["free_energy"]) < .002


@pytest.mark.parametrize("x64", (True, False))
def test_signed_adapter_projects_the_full_tilt_and_preserves_relative_log_volume(x64):
    with jax.enable_x64(x64):
        prior, ok = canonical(Moments(jnp.log(jnp.array([.5, .5])), jnp.array([[2.], [-2.]]),
                                      jnp.ones((2, 1, 1))))
        assert ok
        unit = Natural(jnp.array(0.), jnp.zeros(1), jnp.ones((1, 1)))
        result = jax.jit(gaussian_adapter)(prior, unit)
        assert result.proper
        np.testing.assert_allclose(result.tilt.belief.mean[:, 0], (1, -1), atol=1e-6)
        np.testing.assert_allclose(result.tilt.belief.covariance, .5)
        np.testing.assert_allclose(result.to_hybrid.precision, 1.)
        np.testing.assert_allclose(result.outgoing.precision, -1/3, atol=1e-6)
        np.testing.assert_allclose(result.outgoing.linear, 0., atol=1e-6)
        # The cavity may have either sign if the product is proper.
        for scale, proper in ((-.25, True), (0., True), (-1., False), (-2., False)):
            exterior = unit._replace(precision=scale*unit.precision)
            assert bool(gaussian_adapter(prior, exterior).proper) == proper
        uneven = prior._replace(precision=jnp.array([[[1.]], [[4.]]]), linear=jnp.zeros((2, 1)))
        categorical = jax.jit(categorical_adapter)(uneven, jnp.log(jnp.array([.25, .75])))
        assert categorical.proper
        np.testing.assert_allclose(jnp.exp(categorical.outgoing), [2/3, 1/3], atol=1e-6)
        np.testing.assert_allclose(categorical.tilt.belief.probability, [.4, .6], atol=1e-6)


def test_signed_or_vacuous_sites_and_active_propriety():
    problem = model(3)
    a, h, p = problem.sites
    a[1:] = h[1:] = p[1:] = 0.
    for weight in (0., -.01):
        p[-1] = weight * np.eye(2)
        solved = solve_hybrid(problem)
        assert solved.require_converged().evaluation.proper
    p[-1] = -10 * np.eye(2)
    failure = solve_hybrid(problem)
    assert failure.status is RunStatus.DIVERGED and failure.ledger is None
    with pytest.raises(InferenceError):
        failure.require_converged()
    p[-1] = 0.
    problem.covariance[1, 0] = np.diag([1., np.finfo(float).eps])
    assert solve_hybrid(problem).status is RunStatus.DIVERGED
    # A later restriction eliminates this bad destination, even though the
    # adjacent sites alone allow it. The support pass must reach backwards.
    problem.log_transition[2, 0] = -np.inf
    q = solve_hybrid(problem).require_converged().evaluation.separators
    assert np.isneginf(q.log_mass[2, 0])
    problem.log_transition[2, 1] = -np.inf
    assert solve_hybrid(problem).status is RunStatus.INFEASIBLE
    problem.sites.linear[1, 0, 1] = np.nan
    assert solve_hybrid(problem).status is RunStatus.DIVERGED


def test_squared_logit_stationarity_including_inactive_sticks():
    from types import SimpleNamespace
    from oracles.regime_pair import auxiliary_target

    problem = model(3, k=4)
    problem.gate.offsets[:] = 0.
    problem.log_transition[0, 1, 1:] = -np.inf
    problem.sites.constant[2, 0] = -np.inf
    start = solve_hybrid(problem, max_iterations=1)
    assert start.status is RunStatus.BUDGET_EXHAUSTED and start.ledger is None
    assert start.metadata["auxiliary_residual"] > .01
    held = solve_hybrid(problem, fixed_xi=np.zeros_like(problem.gate.offsets))
    assert held.status is RunStatus.CONVERGED and held.metadata["auxiliary_residual"] > .01
    assert not held.metadata["fitted_auxiliaries"]
    solved = solve_hybrid(problem)
    s = solved.require_converged()
    b = s.evaluation.regions
    assert s.point.xi[0, 1, 0] > 0
    np.testing.assert_array_equal(s.point.xi[0, 1, 1:], 0.)
    np.testing.assert_array_equal(s.point.xi[2, 0], 0.)
    for i in range(3):
        region = SimpleNamespace(probability=b.probability[i], mean=b.mean[i, ..., :2],
                                 covariance=b.covariance[i, ..., :2, :2])
        target = auxiliary_target(region, problem.gate.weights[i], problem.gate.offsets[i])
        np.testing.assert_allclose(s.point.xi[i], target**2, atol=1e-8)
    assert solved.metadata["fitted_auxiliaries"]
    assert max(solved.residual, s.energy_delta, s.evaluation.incidence) < 1e-8


def test_residual_backtracking_can_recover_a_rejected_full_update():
    problem = model(3)
    rng = np.random.default_rng(148)
    problem = problem._replace(
        matrix=problem.matrix*1.5, bias=rng.normal(size=problem.bias.shape)*2.,
        gate=Gate(rng.normal(size=problem.gate.weights.shape)*2.,
                  rng.normal(size=problem.gate.offsets.shape)*2.),
        sites=problem.sites._replace(linear=rng.normal(size=problem.sites.linear.shape)*1.5))
    exhausted = solve_hybrid(problem, max_backtracks=1)
    assert exhausted.status is RunStatus.BUDGET_EXHAUSTED and exhausted.residual > .001
    solved = solve_hybrid(problem)
    assert solved.require_converged().backtracks > 0
    assert solved.residual < 1e-8
    invalid = problem.gate.offsets.copy()
    invalid[0, 1] = np.nan
    assert solve_hybrid(problem._replace(gate=Gate(problem.gate.weights, invalid))).status is RunStatus.DIVERGED
    with pytest.raises(ValueError, match="budgets"):
        solve_hybrid(problem, max_iterations=0)


def test_finite_label_tail_can_be_revived_across_a_static_transition():
    with jax.enable_x64(False):
        problem = model(2, d=1, dtype=np.float32)._replace(gate=None)
        problem.sites.constant[:] = [[0., -128.], [0., 0.], [0., 0.]]
        problem.sites.linear[:] = problem.sites.precision[:] = 0.
        problem.sites.precision[0] = 1.
        problem.log_transition[:] = [[0., -np.inf], [-np.inf, 0.]]
        solved = solve_hybrid(problem)
        assert not solved.metadata["jj_bound"] and solved.metadata["history_projection"]
        s = solved.require_converged()
        assert s.evaluation.separators.log_mass[1, 1] == pytest.approx(-128, abs=.001)
        assert s.evaluation.separators.probability[1, 1] == 0.
        problem.sites.constant[-1, 1] = 130.
        revived = solve_hybrid(problem).require_converged()
        np.testing.assert_allclose(revived.evaluation.separators.probability[:, 1],
                                   1/(1 + np.exp(-2.)), atol=1e-5)


def test_batched_status_isolation_and_padding_with_inactive_garbage():
    problem = model(3)
    damaged = problem._replace(covariance=-problem.covariance)
    members = jax.tree.map(lambda x, y: np.stack((x, y)), problem, damaged)
    result = jax.jit(jax.vmap(solve))(members)
    np.testing.assert_array_equal(result.status, [0, 2])
    padded = jax.tree.map(lambda x: np.pad(x, ((0, 2),)*x.ndim, constant_values=np.nan), problem)
    restored = padded.active(3, 2, 2)
    single = solve_hybrid(restored).require_converged()
    np.testing.assert_allclose(result.evaluation.regions.mean[0], single.evaluation.regions.mean,
                               atol=1.e-10)
    np.testing.assert_allclose(result.evaluation.regions.covariance[0],
                               single.evaluation.regions.covariance, atol=1.e-10)
    with pytest.raises(ValueError, match="outside"):
        padded.active(6, 2, 2)


def test_large_common_negative_scale_is_charged_without_changing_posteriors():
    from cffg.kernels.hybrid_separator import collapse, normalize

    with jax.enable_x64(False):
        problem = model(3, dtype=np.float32)
        problem.sites.constant.fill(0.)
        expected = solve_hybrid(problem).require_converged().evaluation
        problem.sites.constant.fill(-1.e8)
        problem.log_transition.fill(-1.e8)
        shifted = solve_hybrid(problem)
        result = shifted.require_converged().evaluation
        np.testing.assert_array_equal(result.regions.log_mass, expected.regions.log_mass)
        np.testing.assert_array_equal(result.separators.covariance, expected.separators.covariance)
        assert shifted.ledger.total == pytest.approx(7.e8, abs=100.)
        tail = jnp.full((2,), -1.e8)
        means, cov = jnp.ones((2, 1)), jnp.ones((2, 1, 1))
        marginal = collapse(tail, means, cov)
        np.testing.assert_array_equal(marginal.mean, 1.)
        np.testing.assert_array_equal(marginal.covariance, 1.)
        tilt = normalize(Natural(tail, means, cov))
        np.testing.assert_allclose(tilt.belief.probability, .5)


def test_terminal_evidence_crosses_latent_slices_after_a_local_residual_increase():
    # Only the endpoints supply evidence. The peak residual can move to
    # another link as the last observation travels toward the source.
    for dtype in (np.float32, np.float64):
        with jax.enable_x64(dtype == np.float64):
            h = 10
            log_mass = np.zeros((h+1, 2), dtype)
            log_mass[-1, 0] = -np.inf
            h0 = np.zeros((h+1, 2, 1), dtype)
            h0[0, :, 0] = (2, -2)
            j = np.zeros((*h0.shape, 1), dtype)
            j[0] = 1
            sites = Natural(log_mass, h0, j)
            rows = np.ones((h, 2, 1, 1), dtype)
            gate = Gate(rows * np.array([.2, -.1], dtype)[None, :, None, None],
                        rows[..., 0] * np.array([-.1, .1], dtype)[None, :, None])
            chain = HybridChain(sites, rows, -gate.offsets, rows * .25, np.zeros((h, 2, 2), dtype), gate)
            sol = solve_hybrid(chain).require_converged()
            assert sol.backtracks > 0
            assert sol.evaluation.residual <= 64 * np.finfo(dtype).eps**.75
            np.testing.assert_array_equal(sol.evaluation.separators.probability[-1], [0., 1.])


def test_horizon_does_not_unroll_the_lowered_program():
    small = inventory(compiled.lower(model(8), **budgets))
    assert small == inventory(compiled.lower(model(32), **budgets))
    assert small[0] > 0 and small[1] >= 2


def test_long_wide_scan_retains_local_blocks_and_matches_across_dtypes():
    results = []
    for dtype in (np.float32, np.float64):
        with jax.enable_x64(dtype == np.float64):
            solved = solve_hybrid(model(80, d=8, dtype=dtype))
            s = solved.require_converged()
            assert s.evaluation.regions.covariance.shape == (80, 2, 2, 16, 16)
            assert s.evaluation.separators.covariance.shape == (81, 2, 8, 8)
            assert solved.residual <= 64 * np.finfo(dtype).eps**.75
            assert s.energy_delta <= 64 * np.finfo(dtype).eps**.75
            results.append(s)
    for x, y in zip(results[0].evaluation.regions, results[1].evaluation.regions, strict=True):
        np.testing.assert_allclose(x, y, atol=1.e-3, rtol=1.e-3)


if __name__ == "__main__":
    cold_compile(int(sys.argv[1]), int(sys.argv[2]), np.dtype(sys.argv[3]).type)
