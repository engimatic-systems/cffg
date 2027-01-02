"""The GFE composite: Newton-solved backward state message (Part II Cor. 1).

Ground truth is brute force: for K=2 the local objective
    J(z) = −zᵀ(ρ(z) + log d) − H[z],  ρ(z) = Aᵀ(log c − log Az) − h(A)
is a 1-D function over the simplex; its grid argmin must match the engine's
z*, and the engine's total BFE must equal J(z*) (prior node + z-edge entropy
+ composite term collapse to exactly J — derivation in ticket cff-007q).
"""

import pytest
import numpy as np
from scipy.special import logsumexp

from cffg.kernels import rules
from cffg.compiler import compile_template
from cffg.core import (
    ConstraintKind,
    ConstraintSpec,
    FactorSpec,
    Template,
    VariableSpec,
)
from cffg.core.ir import BlobRef
from cffg.vm.engine import Engine

K = 2
M = 2


def test_inner_newton_reports_converged_budget_and_diverged():
    """The local solve has falsifiable termination states of its own; the
    engine can therefore distinguish a stationary composite from a usable but
    unfinished iterate or a poisoned linear solve."""
    import jax.numpy as jnp

    abar = jnp.asarray(A_EPI)
    h = -(abar * jnp.log(abar)).sum(axis=0)
    logc = jnp.log(jnp.asarray(UNIF))
    logd = jnp.log(jnp.asarray([0.6, 0.4]))

    converged = rules._gfe_solve_result(abar, h, logc, logd)
    assert int(converged.status) == 0
    assert int(converged.iterations) < rules._N_NEWTON
    assert float(converged.residual) <= 512 * np.finfo(np.float64).eps

    exhausted = rules._gfe_solve_result(abar, h, logc, logd, max_iters=0)
    assert int(exhausted.status) == 1
    assert int(exhausted.iterations) == 0
    assert np.isfinite(float(exhausted.residual))

    diverged = rules._gfe_solve_result(abar, h, logc.at[0].set(jnp.nan), logd)
    assert int(diverged.status) == 2
    assert not np.isfinite(float(diverged.residual))


def test_inner_newton_float32_at_uncomfortable_scale():
    """K=80 is 40x the golden fixture and exercises the dtype-scaled stopping
    rule and explicit gauge projection in consumer-default float32."""
    import jax
    import jax.numpy as jnp

    rng = np.random.default_rng(9)
    k, m = 80, 12
    with jax.enable_x64(False):
        abar = rng.dirichlet(np.full(m, 0.8), size=k).T.astype(np.float32)
        h = -(np.where(abar > 0, abar * np.log(abar), 0.0)).sum(axis=0)
        logc = np.log(np.full(m, 1 / m, dtype=np.float32))
        logd = np.log(rng.dirichlet(np.ones(k)).astype(np.float32))
        result = rules._gfe_solve_result(
            jnp.asarray(abar), jnp.asarray(h), jnp.asarray(logc), jnp.asarray(logd)
        )
        assert int(result.status) == 0
        assert np.isfinite(float(result.residual))
        np.testing.assert_allclose(np.asarray(result.solution).sum(), 1.0, atol=2e-6)


@pytest.mark.parametrize("x64", [False, True])
def test_inner_newton_converges_with_concentrated_cavity(x64):
    import jax
    import jax.numpy as jnp

    dtype = np.float64 if x64 else np.float32
    cavity = np.r_[0., -.38, np.linspace(-5_000., -12_000., 55), [rules.NEG] * 3]
    potential = .75 * np.sin(np.arange(cavity.size))
    live_scores = cavity[:2] + potential[:2]
    expected = np.exp(live_scores - logsumexp(live_scores))
    eps = np.finfo(dtype).eps
    with jax.enable_x64(x64):
        incoming = jnp.asarray(cavity, dtype=dtype)
        finite_potential = jnp.asarray(potential, dtype=dtype)

        def solve(cavity, potential):
            return rules._simplex_solve_raw(lambda q: potential, cavity)

        with jax.disable_jit():
            eager = solve(incoming, finite_potential)
        staged = jax.jit(solve)(incoming, finite_potential)
        for result in (eager, staged):
            assert int(result.status) == 0
            assert float(result.residual) <= 512 * eps
            np.testing.assert_allclose(result.solution[:2], expected, atol=8 * eps, rtol=0)
            np.testing.assert_array_equal(result.solution[2:-3], 0.)


def test_inner_solution_uses_implicit_stationarity_derivative():
    """The outer JVP differentiates the solved equation, not Newton sweeps."""
    import jax
    import jax.numpy as jnp

    abar = jnp.asarray(A_EPI)
    h = -(abar * jnp.log(abar)).sum(axis=0)
    logc = jnp.log(jnp.asarray(UNIF))
    logd = jnp.log(jnp.asarray([0.6, 0.4]))
    direction = jnp.asarray([0.3, -0.2])

    solve = lambda value: rules._gfe_solve(abar, h, logc, value)
    _, tangent = jax.jvp(solve, (logd,), (direction,))
    step = 1e-5
    finite_difference = (
        solve(logd + step * direction)
        - solve(logd - step * direction)
    ) / (2.0 * step)

    np.testing.assert_allclose(tangent, finite_difference, atol=1e-8)
    np.testing.assert_allclose(np.asarray(tangent).sum(), 0.0, atol=1e-12)


def test_implicit_derivative_preserves_exact_unsupported_face():
    """Softmax underflow on an excluded state must not poison the outer JVP."""
    import jax
    import jax.numpy as jnp

    abar = jnp.eye(3)
    h = jnp.zeros(3)
    logc = jnp.asarray([np.log(0.5), np.log(0.5), -1000.0])
    logd = jnp.asarray([np.log(0.5), np.log(0.5), rules.NEG])
    direction = jnp.asarray([0.2, -0.1, 0.3])

    solve = lambda value: rules._gfe_solve(abar, h, logc, value)
    solution, tangent = jax.jvp(solve, (logd,), (direction,))

    assert solution[-1] == 0.0
    assert np.isfinite(tangent).all()
    assert tangent[-1] == 0.0
    np.testing.assert_allclose(np.asarray(tangent).sum(), 0.0, atol=1e-12)
    shifted = jnp.where(logd != rules.NEG, logd + 400.0, logd)
    np.testing.assert_allclose(solve(shifted), solution, atol=1e-14)


def make_model(A, c, d, p_substitute=True) -> Template:
    t = Template(
        name="gfe_unit",
        variables={"z": VariableSpec("z", K), "x": VariableSpec("x", M)},
        factors={
            "prior": FactorSpec("prior", "categorical", edges={"out": "z"}, param_blobs={"statistic": "d"}),
            "obs": FactorSpec("obs", "matrix_cat", edges={"out": "x", "in": "z"}, param_blobs={"matrix": "A"}),
            "goal": FactorSpec("goal", "categorical", edges={"out": "x"}, param_blobs={"statistic": "c"}),
        },
        blobs={"d": BlobRef("d", "d.npy"), "A": BlobRef("A", "A.npy"), "c": BlobRef("c", "c.npy")},
    )
    if p_substitute:
        t.constraints.append(
            ConstraintSpec(ConstraintKind.P_SUBSTITUTION, "obs", (("substituted_role", "out"),))
        )
    return t


def solve(A, c, d, p_substitute=True, iters=8):
    engine = Engine(compile_template(make_model(A, c, d, p_substitute), arrays={"A": A, "c": c, "d": d}))
    state, deltas = engine.run(
        engine.init_state(), iters, tol=1e-14
    ).require_converged_with_trace()
    assert deltas[-1] < 1e-10
    return engine, state


def rho_np(A, c, zbar):
    h = -(A * np.log(np.maximum(A, 1e-300))).sum(axis=0)
    return A.T @ (np.log(c) - np.log(A @ zbar)) - h


def brute_force_zstar(A, c, d):
    p = np.linspace(1e-9, 1 - 1e-9, 200_001)
    z = np.stack([p, 1 - p])  # [K, N]
    h_col = -(A * np.log(np.maximum(A, 1e-300))).sum(axis=0)
    log_qx = np.log(A @ z)  # [M, N]
    rho = A.T @ (np.log(c)[:, None] - log_qx) - h_col[:, None]  # [K, N]
    j = -(z * (rho + np.log(d)[:, None])).sum(0) + (z * np.log(z)).sum(0)
    i = int(np.argmin(j))
    return z[:, i], float(j[i])


# One informative column, one maximally ambiguous column.
A_EPI = np.array([[0.98, 0.5], [0.02, 0.5]])
UNIF = np.array([0.5, 0.5])


def test_newton_matches_brute_force_argmin():
    engine, state = solve(A_EPI, UNIF, UNIF)
    z_ref, _ = brute_force_zstar(A_EPI, UNIF, UNIF)
    np.testing.assert_allclose(engine.marginals(state)["z"], z_ref, atol=1e-4)


def test_raw_mu2_and_local_energy_match_independent_formula():
    import jax.numpy as jnp

    z_ref, _ = brute_force_zstar(A_EPI, UNIF, UNIF)
    rho = rho_np(A_EPI, UNIF, z_ref)
    expected_mu2 = rho - logsumexp(rho)
    expected_log_qx = np.log(A_EPI @ z_ref)
    expected_energy = -z_ref @ rho + z_ref @ np.log(z_ref)

    log_d = jnp.log(jnp.asarray(UNIF))[None, :]
    log_a = jnp.log(jnp.asarray(A_EPI))[None, :, :]
    log_c = jnp.log(jnp.asarray(UNIF))[None, :]
    mu2, log_qx = rules.gfe_update(log_d, log_a, log_c, K)

    np.testing.assert_allclose(mu2[0], expected_mu2, atol=2e-6)
    np.testing.assert_allclose(log_qx[0], expected_log_qx, atol=2e-6)
    np.testing.assert_allclose(
        rules.gfe_energy(log_d, log_a, log_c)[0],
        expected_energy,
        atol=2e-6,
    )


@pytest.mark.slow
def test_ambiguity_aversion_and_bfe_ablation():
    """Uniform goal, uniform prior: the epistemic term alone must pull the
    agent toward the unambiguous state — and removing the single P-bead
    (Part II §7.1 ablation) must collapse the preference to exactly d."""
    engine, state = solve(A_EPI, UNIF, UNIF)
    q = engine.marginals(state)["z"]
    # The pull is modest for a single node (the quantitative anchor is the
    # brute-force parity test); here we assert its direction and that it is
    # strictly epistemic — the BFE ablation below shows 0.5 exactly.
    assert q[0] > 0.51, f"no ambiguity aversion: {q}"

    engine_b, state_b = solve(A_EPI, UNIF, UNIF, p_substitute=False, iters=10)
    np.testing.assert_allclose(engine_b.marginals(state_b)["z"], UNIF, atol=1e-10)


def test_bfe_equals_local_objective_minimum():
    engine, state = solve(A_EPI, UNIF, UNIF)
    _, j_min = brute_force_zstar(A_EPI, UNIF, UNIF)
    np.testing.assert_allclose(engine.bfe(state), j_min, atol=1e-6)


@pytest.mark.slow
def test_goal_seeking_with_informative_observations():
    """Biased goal + near-identity A: extrinsic value tilts the state."""
    a = np.array([[0.99, 0.01], [0.01, 0.99]])
    c = np.array([0.9, 0.1])
    engine, state = solve(a, c, UNIF)
    q = engine.marginals(state)["z"]
    z_ref, j_min = brute_force_zstar(a, c, UNIF)
    np.testing.assert_allclose(q, z_ref, atol=1e-4)
    assert q[0] > 0.5
    np.testing.assert_allclose(engine.bfe(state), j_min, atol=1e-6)


def test_uninformative_A_leaves_prior_untouched():
    """If observations carry no state information, no amount of goal utility
    should move the state posterior."""
    a = np.array([[0.5, 0.5], [0.5, 0.5]])
    c = np.array([0.9, 0.1])
    d = np.array([0.3, 0.7])
    engine, state = solve(a, c, d)
    np.testing.assert_allclose(engine.marginals(state)["z"], d, atol=1e-8)


def test_posterior_predictive_on_x():
    engine, state = solve(A_EPI, UNIF, UNIF)
    zbar = engine.marginals(state)["z"]
    np.testing.assert_allclose(engine.marginals(state)["x"], A_EPI @ zbar, atol=1e-8)


@pytest.mark.slow
def test_learned_composite_recovers_fixed_at_high_counts():
    """Dirichlet mode with enormous counts must converge to the fixed-A
    composite: Ā → A and the closed-form E[A log A] pseudo-entropy → h(A)."""
    from cffg.core import ConstraintKind, ConstraintSpec

    t = make_model(A_EPI, UNIF, UNIF, p_substitute=False)
    t.constraints.append(
        ConstraintSpec(
            ConstraintKind.P_SUBSTITUTION, "obs",
            (("parameter_uncertainty", "dirichlet"), ("substituted_role", "out")),
        )
    )
    counts = A_EPI * 1e7 + 1e-3
    engine = Engine(compile_template(t, arrays={"A": counts, "c": UNIF, "d": UNIF}))
    state, deltas = engine.run(
        engine.init_state(), 8, tol=1e-14
    ).require_converged_with_trace()
    assert deltas[-1] < 1e-10

    fixed_engine, fixed_state = solve(A_EPI, UNIF, UNIF)
    np.testing.assert_allclose(
        engine.marginals(state)["z"], fixed_engine.marginals(fixed_state)["z"], atol=1e-6
    )
    np.testing.assert_allclose(engine.bfe(state), fixed_engine.bfe(fixed_state), atol=1e-5)


def test_learned_composite_novelty_direction():
    """Uncertain-but-maybe-sharp beats confidently-uniform: with a uniform
    goal and prior, the agent should prefer the state whose column is
    unexplored over the one it knows is 50/50."""
    from cffg.core import ConstraintKind, ConstraintSpec

    t = make_model(A_EPI, UNIF, UNIF, p_substitute=False)
    t.constraints.append(
        ConstraintSpec(
            ConstraintKind.P_SUBSTITUTION, "obs",
            (("parameter_uncertainty", "dirichlet"), ("substituted_role", "out")),
        )
    )
    counts = np.array([[50.0, 0.3], [50.0, 0.3]])  # state 0: known 50/50; state 1: unexplored
    engine = Engine(compile_template(t, arrays={"A": counts, "c": UNIF, "d": UNIF}))
    state = engine.run(engine.init_state(), 8, tol=1e-14).require_converged()
    q = engine.marginals(state)["z"]
    assert q[1] > 0.55, f"no parameter-novelty pull toward the unexplored state: {q}"


@pytest.mark.parametrize("x64,reserve", [(False, True), (True, False)])
def test_positive_dirichlet_sensor_cannot_avoid_a_forbidden_outcome(x64, reserve):
    import jax
    from cffg import Colony, RunStatus
    from cffg.vm.runtime_checks import StateChecks

    t = make_model(A_EPI, UNIF, UNIF, p_substitute=False)
    t.constraints.append(ConstraintSpec(
        ConstraintKind.P_SUBSTITUTION, "obs",
        (("parameter_uncertainty", "dirichlet"), ("substituted_role", "out")),
    ))
    hard = np.array([0., 1.])
    with jax.enable_x64(x64):
        colony = Colony(schedule="flood", reserve=reserve)
        for c in (hard, UNIF, hard[::-1]):
            colony.spawn(t, {"A": np.ones_like(A_EPI), "d": UNIF, "c": c})
        results = colony.run(12, tol=1.e-9, outer_solver="compiled_trust_region")
        engine, = colony.engines.values()
        for i, row in enumerate(results.values()):
            bad = i != 1
            assert StateChecks(engine.arena).has_zero_support(row.state) == bad
            assert row.status is (RunStatus.VARIATIONAL_COLLAPSE if bad else RunStatus.CONVERGED)
            assert np.isposinf(engine.fe_breakdown(row.state).total) == bad
        single = engine.run(engine.init_state(), 12, outer_solver="picard")
        assert single.status is RunStatus.VARIATIONAL_COLLAPSE


# --- sparse support (cff-i45j) -----------------------------------------------


def test_sparse_support_prior_stays_finite():
    """A prior with an exact zero (deterministic transitions upstream produce
    these) used to poison the composite: mu2 = log(zbar) − log_d hits +1e30
    at the impossible state and its logsumexp normalization destroys the
    whole message, cascading to NaN on larger models. The impossible state
    must simply stay impossible, everything finite."""
    d = np.array([1.0, 0.0])
    engine = Engine(
        compile_template(make_model(A_EPI, UNIF, d), arrays={"A": A_EPI, "c": UNIF, "d": d})
    )
    state = engine.run(engine.init_state(), 10).state
    assert bool(np.isfinite(state.messages).all()), "messages went non-finite"
    q = engine.marginals(state)
    np.testing.assert_allclose(q["z"], [1.0, 0.0], atol=1e-9)  # z pinned by d
    np.testing.assert_allclose(q["x"], A_EPI[:, 0], atol=1e-6)  # predictive = A col 0
    assert np.isfinite(engine.bfe(state))


def test_run_reports_nonfinite_messages_as_diverged():
    """A poisoned message terminates immediately and cannot masquerade as
    convergence or ordinary budget exhaustion."""
    import jax.numpy as jnp

    from cffg.vm.engine import _replace

    engine, state = solve(A_EPI, UNIF, UNIF)
    poisoned = _replace(state, messages=state.messages.at[0].set(jnp.inf))
    result = engine.run(poisoned, 5, tol=1e-6)
    assert result.status.value == "diverged"
    assert result.iterations == 0
    assert result.message_deltas == ()


def test_sparse_support_messages_stay_bounded_at_scale():
    """K=40 with an exact-zero prior support: pre-fix, mu2 hit +1e30 at the
    impossible states (finite − NEG), and those entries leak probability into
    any downstream update whose log-factor is not also NEG. The rho-form
    message is bounded by the model's own log-scales."""
    rng = np.random.default_rng(0)
    k, m = 40, 8
    a = rng.dirichlet(np.full(m, 0.3), size=k).T
    d = np.zeros(k)
    d[3] = 1.0
    c = np.full(m, 1 / m)
    t = Template(
        "big",
        variables={"z": VariableSpec("z", k), "x": VariableSpec("x", m)},
        factors={
            "prior": FactorSpec("prior", "categorical", edges={"out": "z"}, param_blobs={"statistic": "d"}),
            "obs": FactorSpec("obs", "matrix_cat", edges={"out": "x", "in": "z"}, param_blobs={"matrix": "A"}),
            "goal": FactorSpec("goal", "categorical", edges={"out": "x"}, param_blobs={"statistic": "c"}),
        },
        blobs={n: BlobRef(n, n) for n in ("d", "A", "c")},
    )
    t.constraints.append(
        ConstraintSpec(ConstraintKind.P_SUBSTITUTION, "obs", (("substituted_role", "out"),))
    )
    engine = Engine(compile_template(t, arrays={"A": a, "c": c, "d": d}))
    state = engine.run(engine.init_state(), 10).state
    msgs = np.asarray(state.messages)
    finite = msgs[msgs > -1e29]  # NEG padding/zeros are legitimate
    assert np.abs(finite).max() < 1e4, f"message magnitude {np.abs(finite).max():.3g}"
    np.testing.assert_allclose(engine.marginals(state)["z"][3], 1.0, atol=1e-9)
    np.testing.assert_allclose(engine.marginals(state)["x"], a[:, 3], atol=1e-6)


def test_float32_composite_stays_finite():
    """Consumers on JAX's default f32 (the test suite forces x64) used to NaN:
    a 1e-300 log-floor underflows to 0 in f32, log(0) = -inf, and 0*inf = NaN
    inside rho one matmul later. The floor must track the dtype."""
    import jax

    d = np.array([0.7, 0.3])
    with jax.enable_x64(False):
        engine = Engine(
            compile_template(
                make_model(A_EPI, UNIF, d), arrays={"A": A_EPI, "c": UNIF, "d": d}
            )
        )
        state = engine.run(engine.init_state(), 10).state
        assert bool(np.isfinite(np.asarray(state.messages)).all())
        z_ref, _ = brute_force_zstar(A_EPI, UNIF, d)
        np.testing.assert_allclose(engine.marginals(state)["z"], z_ref, atol=1e-4)
