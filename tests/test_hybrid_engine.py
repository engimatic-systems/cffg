"""Hybrid Gaussian-mixture plumbing (cff-pksr): compiler + engine wiring for
`gaussian_mixture` and `gaussian_mixture_linear`, checked against direct calls
to cffg.kernels.mixg (the math is proven separately in tests/test_mixg.py).

Coverage: the MixGroupPlan shape/param contract and every compile-time
rejection; a single-node fixed point where each written message and the BFE
match hand-assembled mixg terms; the K=1 reduction to plain gaussian_linear;
the vmap/colony contract; and a rendered diagram for the gallery.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cffg.kernels import gauss, mixg
from cffg.compiler import CompileError, MixGroupPlan, compile_template
from cffg.core.ir import (
    BlobRef,
    ConstraintKind,
    ConstraintSpec,
    FactorSpec,
    PortRole,
    PortSpec,
    Template,
    VariableSpec,
)
from cffg.core.validate import ModelError
from cffg.vm.engine import Engine, _replace
from cffg.kernels.rules import NODE_ENERGIES

jax.config.update("jax_enable_x64", True)


# --- template builders --------------------------------------------------------


def _blobs(*names):
    return {n: BlobRef(n, f"{n}.npy") for n in names}


def mixlin_template(name="mixlin", *, K=2, do=1, di=1, seed=0):
    """x: gaussian prior -- gaussian_mixture_linear --> y (dangling glue);
    selector s driven by a categorical prior. y vacuous (a GLUE half-edge)."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(K, do, di))
    b = rng.normal(size=(K, do))
    # SPD covariances per regime.
    V = np.stack([np.eye(do) * (0.3 + 0.4 * k) for k in range(K)])
    mx = rng.normal(size=(di,))
    Vx = np.eye(di) * 0.8
    c = np.full(K, 1.0 / K)
    t = Template(
        name=name,
        variables={
            "x": VariableSpec("x", dim=di),
            "y": VariableSpec("y", dim=do),
            "s": VariableSpec("s", cardinality=K),
        },
        factors={
            "xprior": FactorSpec(
                "xprior", "gaussian", edges={"out": "x"},
                param_blobs={"mean": "mx", "cov": "Vx"},
            ),
            "mix": FactorSpec(
                "mix", "gaussian_mixture_linear",
                edges={"out": "y", "in": "x", "selector": "s"},
                param_blobs={"matrix": "A", "offset": "b", "cov": "V"},
            ),
            "sprior": FactorSpec(
                "sprior", "categorical", edges={"out": "s"},
                param_blobs={"statistic": "c"},
            ),
        },
        ports={"yout": PortSpec("yout", "y", PortRole.GLUE)},
        blobs=_blobs("mx", "Vx", "A", "b", "V", "c"),
    )
    arrays = {"mx": mx, "Vx": Vx, "A": A, "b": b, "V": V, "c": c}
    return t, arrays


# --- (a) compile plan: shapes, params, and every rejection --------------------


def test_mix_group_plan_shapes_and_params():
    t, arrays = mixlin_template(K=3, do=2, di=1)
    arena = compile_template(t, arrays=arrays)

    assert len(arena.mix_groups) == 1
    g = arena.mix_groups[0]
    assert isinstance(g, MixGroupPlan)
    assert g.type == "gaussian_mixture_linear"
    assert g.dims == (2, 1)
    assert g.k_sel == 3
    assert g.members == ("mix",)
    # Gaussian roles (out, in) -> [M, 2]; selector -> [M].
    assert g.g_gather.shape == (1, 2) and g.g_scatter.shape == (1, 2)
    assert g.s_gather.shape == (1,) and g.s_scatter.shape == (1,)
    # read-opposite/write-own: gather != scatter on every slot.
    assert not np.array_equal(g.g_gather, g.g_scatter)
    assert not np.array_equal(g.s_gather, g.s_scatter)

    # Per-regime parameter stacks keyed under the group name.
    W = arena.log_params[g.name + ":W"]
    A = arena.log_params[g.name + ":A"]
    b = arena.log_params[g.name + ":b"]
    assert W.shape == (1, 3, 2, 2)
    assert A.shape == (1, 3, 2, 1)
    assert b.shape == (1, 3, 2)
    # W is the precision of each regime's covariance.
    np.testing.assert_allclose(W[0, 0], np.linalg.inv(arrays["V"][0]), atol=1e-12)

    # The Gaussian out/in edges land in gauss_interior only when interior; here
    # x is interior (degree 2), the selector is an interior discrete edge.
    assert any(d == 1 for d, _ in arena.gauss_interior)  # x edge
    assert arena.interior_slot_pairs.shape[0] >= 1  # selector edge


def test_gaussian_mixture_prior_plan():
    K, d = 2, 2
    rng = np.random.default_rng(1)
    mean = rng.normal(size=(K, d))
    V = np.stack([np.eye(d) * (0.5 + k) for k in range(K)])
    t = Template(
        name="mixprior",
        variables={
            "y": VariableSpec("y", dim=d),
            "s": VariableSpec("s", cardinality=K),
        },
        factors={
            "mix": FactorSpec(
                "mix", "gaussian_mixture",
                edges={"out": "y", "selector": "s"},
                param_blobs={"mean": "m", "cov": "V"},
            ),
            "sprior": FactorSpec(
                "sprior", "categorical", edges={"out": "s"},
                param_blobs={"statistic": "c"},
            ),
        },
        ports={"yout": PortSpec("yout", "y", PortRole.GLUE)},
        blobs=_blobs("m", "V", "c"),
    )
    arena = compile_template(
        t, arrays={"m": mean, "V": V, "c": np.full(K, 1.0 / K)}
    )
    g = arena.mix_groups[0]
    assert g.type == "gaussian_mixture" and g.dims == (d,) and g.k_sel == K
    assert g.g_gather.shape == (1, 1)  # only the out edge
    assert arena.log_params[g.name + ":m"].shape == (1, K, d)
    assert arena.log_params[g.name + ":W"].shape == (1, K, d, d)


def test_non_spd_covariance_rejected():
    t, arrays = mixlin_template(K=2, do=1, di=1)
    arrays["V"] = arrays["V"].copy()
    arrays["V"][1] = np.array([[-1.0]])  # regime 1 not SPD
    with pytest.raises(CompileError, match="positive definite"):
        compile_template(t, arrays=arrays)


def test_non_symmetric_covariance_rejected():
    t, arrays = mixlin_template(K=2, do=2, di=1)
    arrays["V"] = arrays["V"].copy()
    arrays["V"][0] = np.array([[1.0, 0.3], [0.0, 1.0]])  # asymmetric
    with pytest.raises(CompileError, match="not symmetric"):
        compile_template(t, arrays=arrays)


def _observed_mixture(linear, k=2):
    t, arrays = mixlin_template(K=k)
    t.ports["yout"] = PortSpec("yout", "y", PortRole.DATA)
    arrays["mx"][:] = 0.
    arrays["A"][:] = 1.
    arrays["b"][:] = 0.
    if not linear:
        del t.variables["x"], t.factors["xprior"]
        t.factors["mix"] = FactorSpec(
            "mix", "gaussian_mixture", edges={"out": "y", "selector": "s"},
            param_blobs={"mean": "b", "cov": "V"},
        )
        for key in ("mx", "Vx", "A"):
            del arrays[key], t.blobs[key]
    return t, arrays


@pytest.mark.parametrize("linear", [False, True])
@pytest.mark.parametrize("x64,k", [(True, 2), (False, 20)])
def test_direct_mixture_data_and_missing_tick(linear, x64, k):
    t, arrays = _observed_mixture(linear, k)
    if k > 2:
        arrays["c"][2::2] = 0.
        arrays["c"] /= arrays["c"].sum()
    with jax.enable_x64(x64):
        engine = Engine(compile_template(t, arrays=arrays))
        y = 1.25
        initial = engine.bind_data(engine.init_state(), {"yout": [y]})
        assert initial.g_obs.dtype == (jnp.float64 if x64 else jnp.float32)
        state = engine.run(initial, 10, tol=1e-5).require_converged()
        stats = engine.gaussian_node_stats(state)["mix"]
        variance = arrays["V"][:, 0, 0] + (.8 if linear else 0.)
        log_p = -.5 * (np.log(2 * np.pi * variance) + y**2 / variance)
        weights = arrays["c"] * np.exp(log_p)
        rho = weights / weights.sum()
        tol = 1e-10 if x64 else 2e-5
        np.testing.assert_allclose(stats["log_evidence"], log_p, atol=tol)
        np.testing.assert_allclose(engine.marginals(state)["s"], rho, atol=tol)
        np.testing.assert_allclose(stats["responsibility"], rho, atol=tol)
        assert np.all(stats["responsibility"][arrays["c"] == 0] == 0)
        mean, covariance = engine.gaussian_marginals(state)["y"]
        np.testing.assert_allclose(mean, [y], atol=tol)
        np.testing.assert_array_equal(covariance, 0.)
        if linear:
            post_mean = .8 * y / variance
            post_var = .8 * (1 - .8 / variance)
            np.testing.assert_allclose(stats["Sxx"][:, 0, 0], rho * (post_var + post_mean**2), atol=tol)
            np.testing.assert_allclose(stats["Syx"][:, 0, 0], rho * y * post_mean, atol=tol)
            np.testing.assert_allclose(stats["Syy"][:, 0, 0], rho * y**2, atol=tol)
        else:
            np.testing.assert_allclose(engine.bfe(state), -np.log(weights.sum()), atol=tol)
            np.testing.assert_allclose(stats["weighted_mean"][:, 0], rho * y, atol=tol)
        hidden = np.ma.array([np.nan], mask=True) if x64 else None
        missing = engine.bind_data(state, {"yout": hidden})
        assert not missing.g_mask[0]
        missing = engine.run(missing, 10, tol=1e-5).require_converged()
        np.testing.assert_allclose(engine.marginals(missing)["s"], arrays["c"], atol=tol)
        np.testing.assert_allclose(engine.bfe(missing), 0., atol=tol)
        absent = engine.gaussian_node_stats(missing)["mix"]
        assert absent.pop("proper")
        for value in absent.values():
            np.testing.assert_array_equal(value, 0.)


def test_observed_linear_mixture_vacuous_input_retains_jacobian():
    t, arrays = _observed_mixture(True)
    del t.factors["xprior"]
    t.ports["xin"] = PortSpec("xin", "x", PortRole.GLUE)
    arrays["A"][:, 0, 0] = [2., -5.]
    engine = Engine(compile_template(t, arrays=arrays))
    initial = engine.bind_data(engine.init_state(), {"yout": [.75]})
    state = engine.run(initial, 10, tol=1e-6).require_converged()
    stats = engine.gaussian_node_stats(state)["mix"]
    np.testing.assert_allclose(stats["log_evidence"], -np.log([2., 5.]))
    np.testing.assert_allclose(stats["responsibility"], [5 / 7, 2 / 7])


@pytest.mark.parametrize("x64,schedule", [(False, "flood"), (True, "auto")])
def test_dead_singular_regime_preserves_vacuous_input_jacobians(x64, schedule):
    t, arrays = _observed_mixture(True, 3)
    del t.factors["xprior"]
    t.ports["xin"] = PortSpec("xin", "x", PortRole.GLUE)
    arrays["A"][:, 0, 0] = [2., -5., 0.]
    arrays["c"][:] = [.5, .5, 0.]
    with jax.enable_x64(x64):
        engine = Engine(compile_template(t, arrays=arrays), schedule=schedule)
        initial = engine.bind_data(engine.init_state(), {"yout": [.75]})
        state = engine.run(initial, 30, tol=1e-5).require_converged()
        stats = engine.gaussian_node_stats(state)["mix"]
        np.testing.assert_allclose(stats["log_evidence"][:2], -np.log([2., 5.]), atol=2e-6)
        expected = [5 / 7, 2 / 7, 0.]
        np.testing.assert_allclose(engine.marginals(state)["s"], expected, atol=2e-6)
        np.testing.assert_allclose(stats["responsibility"], expected, atol=2e-6)
        assert stats["responsibility"][2] == 0
        np.testing.assert_array_equal(stats["Sxx"][2], 0.)


@pytest.mark.parametrize("schedule,x64", [("auto", True), ("flood", False)])
def test_adaptive_clamp_survives_startup_and_outer_solves(schedule, x64):
    from nonlinear_fixture import model
    from cffg.vm import csp

    t, arrays = model(affine=True)
    t.variables["s"] = VariableSpec("s", cardinality=2)
    t.factors["prior"] = FactorSpec("prior", "gaussian_mixture", {"out": "x", "selector": "s"},
                                    param_blobs={"mean": "m", "cov": "P"})
    t.factors["selector"] = FactorSpec("selector", "categorical", {"out": "s"},
                                       param_blobs={"statistic": "c"})
    t.blobs.update(_blobs("c"))
    arrays.update(m=np.array([[-1.], [1.]]), P=np.array([[[.5]], [[.5]]]), c=np.array([.1, .9]))
    with jax.enable_x64(x64):
        engine = Engine(compile_template(t, arrays=arrays), schedule=schedule)
        assert engine.has_adaptive_gaussian
        for label in (0, 1):
            start = csp.clamp_edge(engine, engine.init_state(), "s", label)
            early = engine.run(start, 1, tol=1e-5)
            np.testing.assert_array_equal(engine.marginals(early.state)["s"], np.eye(2)[label])
            result = engine.run(start, 40, tol=1e-5)
            state = result.require_converged()
            np.testing.assert_array_equal(engine.marginals(state)["s"], np.eye(2)[label])
            assert engine.decode(state)["s"] == label
            mean, variance = engine.gaussian_marginal(state, "x")
            # Identity sensor with independent observation and target noise.
            expected = arrays["m"][label] + .5 / .75 * (arrays["e"] - arrays["m"][label])
            np.testing.assert_allclose(mean, expected, atol=2e-5)
            np.testing.assert_allclose(variance, [[1 / 6]], atol=2e-5)


def test_mean_field_bead_on_hybrid_rejected():
    t, arrays = mixlin_template(K=2)
    t.constraints.append(ConstraintSpec(ConstraintKind.MEAN_FIELD, "mix"))
    with pytest.raises(CompileError, match="hybrid beads are undefined for mean-field"):
        compile_template(t, arrays=arrays)


def test_p_substitution_bead_on_hybrid_rejected():
    t, arrays = mixlin_template(K=2)
    t.constraints.append(
        ConstraintSpec(
            ConstraintKind.P_SUBSTITUTION, "mix",
            detail=(("substituted_role", "out"),),
        )
    )
    with pytest.raises(CompileError, match="must face exactly one fixed Gaussian goal"):
        compile_template(t, arrays=arrays)


def test_wrong_family_edge_rejected():
    # The 'in' role must be a Gaussian edge; make it discrete.
    t, arrays = mixlin_template(K=2, do=1, di=1)
    t.variables["x"] = VariableSpec("x", cardinality=3)
    # xprior was a gaussian leaf on x; drop it and expose x as a glue port so
    # only the family mismatch (not degree) is under test.
    del t.factors["xprior"]
    t.ports["xin"] = PortSpec("xin", "x", PortRole.GLUE)
    with pytest.raises(ModelError, match="role 'in' needs a gaussian edge"):
        compile_template(t, arrays=arrays)


# --- (b) single-node fixed point: messages and BFE vs hand-assembled mixg -----


def _converge(arena):
    engine = Engine(arena)
    state, deltas = engine.run(
        engine.init_state(), 60, tol=1e-13
    ).require_converged_with_trace()
    assert deltas[-1] < 1e-11  # tree fragment: exact convergence
    return engine, state


@pytest.mark.slow
def test_written_messages_match_mixg_calls():
    t, arrays = mixlin_template(K=3, do=2, di=1, seed=7)
    arena = compile_template(t, arrays=arrays)
    engine, state = _converge(arena)
    g = arena.mix_groups[0]
    do, di = g.dims
    W = np.asarray(state.params[g.name + ":W"])
    A = np.asarray(state.params[g.name + ":A"])
    b = np.asarray(state.params[g.name + ":b"])
    ge, gl = np.asarray(state.g_eta), np.asarray(state.g_lam)
    msgs = np.asarray(state.messages)

    mu_e = msgs[arena.message_indices(g.s_gather, g.k_sel)]
    e_o = ge[arena.g_eta_indices(g.g_gather[:, 0], do)]
    l_o = gl[arena.g_lam_indices(g.g_gather[:, 0], do)]
    e_i = ge[arena.g_eta_indices(g.g_gather[:, 1], di)]
    l_i = gl[arena.g_lam_indices(g.g_gather[:, 1], di)]

    # → out (forward collapse)
    eta_out, lam_out = mixg.mixlin_forward(e_i, l_i, mu_e, A, b, W)
    np.testing.assert_allclose(
        ge[arena.g_eta_indices(g.g_scatter[:, 0], do)], eta_out, atol=1e-10
    )
    np.testing.assert_allclose(
        gl[arena.g_lam_indices(g.g_scatter[:, 0], do)], lam_out, atol=1e-10
    )
    # → in (backward collapse, the weight trap)
    eta_in, lam_in = mixg.mixlin_backward(e_o, l_o, mu_e, A, b, W)
    np.testing.assert_allclose(
        ge[arena.g_eta_indices(g.g_scatter[:, 1], di)], eta_in, atol=1e-10
    )
    np.testing.assert_allclose(
        gl[arena.g_lam_indices(g.g_scatter[:, 1], di)], lam_in, atol=1e-10
    )
    # → selector (exact)
    to_sel = mixg.mixlin_to_selector(e_o, l_o, e_i, l_i, A, b, W)
    np.testing.assert_allclose(
        msgs[arena.message_indices(g.s_scatter, g.k_sel)], to_sel, atol=1e-10
    )


def test_bfe_equals_hand_assembled_terms():
    t, arrays = mixlin_template(K=3, do=2, di=1, seed=3)
    arena = compile_template(t, arrays=arrays)
    engine, state = _converge(arena)
    ge, gl = state.g_eta, state.g_lam
    msgs = state.messages
    g = arena.mix_groups[0]
    do, di = g.dims

    # Hybrid node energy (mixg).
    W = state.params[g.name + ":W"]
    A, b = state.params[g.name + ":A"], state.params[g.name + ":b"]
    mu_e = msgs[arena.message_indices(g.s_gather, g.k_sel)]
    e_o = ge[arena.g_eta_indices(g.g_gather[:, 0], do)]
    l_o = gl[arena.g_lam_indices(g.g_gather[:, 0], do)]
    e_i = ge[arena.g_eta_indices(g.g_gather[:, 1], di)]
    l_i = gl[arena.g_lam_indices(g.g_gather[:, 1], di)]
    mix_term = mixg.mixlin_energy(e_o, l_o, e_i, l_i, mu_e, A, b, W).sum()

    # Gaussian prior node energy (xprior). Its incoming is mix's message to x.
    gp = next(gg for gg in arena.gauss_groups if gg.type == "gaussian")
    (d,) = gp.dims
    prior_term = gauss.prior_energy(
        ge[arena.g_eta_indices(gp.gather[:, 0], d)],
        gl[arena.g_lam_indices(gp.gather[:, 0], d)],
        state.params[gp.name + ":m"], state.params[gp.name + ":W"],
    ).sum()

    # Categorical node energy (sprior).
    cg = next(gg for gg in arena.groups if gg.type == "categorical")
    cat_inc = msgs[arena.message_indices(cg.gather[:, 0], cg.cards[0])][:, None, :]
    cat_term = NODE_ENERGIES["categorical"](
        cat_inc, state.params[cg.name], cg.cards
    ).sum()

    # Interior edge entropies: Gaussian x edge + discrete selector edge.
    gauss_H = jnp.asarray(0.0)
    for dd, pairs in arena.gauss_interior:
        gauss_H = gauss_H + gauss.edge_entropy(
            gl[arena.g_lam_indices(pairs[:, 0], dd)],
            gl[arena.g_lam_indices(pairs[:, 1], dd)],
        ).sum()
    pairs = arena.interior_slot_pairs
    lq = (
        msgs[arena.message_indices(pairs[:, 0], g.k_sel)]
        + msgs[arena.message_indices(pairs[:, 1], g.k_sel)]
    )
    lq = lq - jax.scipy.special.logsumexp(lq, axis=-1, keepdims=True)
    q = jnp.exp(lq)
    disc_H = -jnp.where(q > 1e-12, q * lq, 0.0).sum()

    hand = float(mix_term + prior_term + cat_term + gauss_H + disc_H)
    np.testing.assert_allclose(engine.bfe(state), hand, atol=1e-9)


# --- (c) K=1 reduces to plain gaussian_linear ---------------------------------


def _linear_chain(mix: bool):
    """x: gaussian prior -- (mix K=1 | gaussian_linear) --> y: gaussian prior.
    Both variables fully connected; compare the two engines' marginals."""
    rng = np.random.default_rng(11)
    A = rng.normal(size=(1, 1))
    b = rng.normal(size=(1,))
    V = np.array([[0.4]])
    mx, Vx = np.array([0.2]), np.array([[0.9]])
    my, Vy = np.array([-0.5]), np.array([[0.6]])
    variables = {
        "x": VariableSpec("x", dim=1),
        "y": VariableSpec("y", dim=1),
    }
    factors = {
        "xprior": FactorSpec(
            "xprior", "gaussian", edges={"out": "x"},
            param_blobs={"mean": "mx", "cov": "Vx"},
        ),
        "yprior": FactorSpec(
            "yprior", "gaussian", edges={"out": "y"},
            param_blobs={"mean": "my", "cov": "Vy"},
        ),
    }
    blobs = _blobs("mx", "Vx", "my", "Vy", "A", "b", "V")
    arrays = {"mx": mx, "Vx": Vx, "my": my, "Vy": Vy}
    if mix:
        variables["s"] = VariableSpec("s", cardinality=1)
        factors["link"] = FactorSpec(
            "link", "gaussian_mixture_linear",
            edges={"out": "y", "in": "x", "selector": "s"},
            param_blobs={"matrix": "A", "offset": "b", "cov": "V"},
        )
        factors["sprior"] = FactorSpec(
            "sprior", "categorical", edges={"out": "s"},
            param_blobs={"statistic": "c"},
        )
        blobs.update(_blobs("c"))
        arrays.update({"A": A[None], "b": b[None], "V": V[None], "c": np.array([1.0])})
    else:
        factors["link"] = FactorSpec(
            "link", "gaussian_linear",
            edges={"out": "y", "in": "x"},
            param_blobs={"matrix": "A", "offset": "b", "cov": "V"},
        )
        arrays.update({"A": A, "b": b, "V": V})
    t = Template(name="chain", variables=variables, factors=factors, blobs=blobs)
    return compile_template(t, arrays=arrays)


@pytest.mark.slow
def test_k1_reduces_to_gaussian_linear():
    eng_m, st_m = _converge(_linear_chain(mix=True))
    eng_l, st_l = _converge(_linear_chain(mix=False))
    mm, ml = eng_m.gaussian_marginals(st_m), eng_l.gaussian_marginals(st_l)
    for v in ("x", "y"):
        np.testing.assert_allclose(mm[v][0], ml[v][0], atol=1e-9)
        np.testing.assert_allclose(mm[v][1], ml[v][1], atol=1e-9)
    np.testing.assert_allclose(eng_m.bfe(st_m), eng_l.bfe(st_l), atol=1e-9)


# --- (d) vmap / colony contract -----------------------------------------------


@pytest.mark.slow
def test_vmap_batch_equals_sequential():
    t, arrays = mixlin_template(K=3, do=2, di=1, seed=5)
    engine = Engine(compile_template(t, arrays=arrays))
    # Two instances that differ only in their (learned) parameter blobs.
    t2, arrays2 = mixlin_template(K=3, do=2, di=1, seed=9)
    engine2 = Engine(compile_template(t2, arrays=arrays2))
    states = [engine.init_state(), engine2.init_state()]
    batched = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *states)

    def one(st):
        msgs, g_eta, g_lam, ef_eta, _, _, *_ = engine._step(
            st.messages, st.g_eta, st.g_lam, st.g_obs, st.g_mask,
            st.ef_eta, st.ef_obs, st.ef_mask, st.params,
        )
        return _replace(st, messages=msgs, g_eta=g_eta, g_lam=g_lam, ef_eta=ef_eta)

    step_v = eqx.filter_vmap(one)
    for _ in range(60):
        batched = step_v(batched)
    solo0 = engine.run(states[0], 60).state
    solo1 = engine2.run(states[1], 60).state
    for b, solo in enumerate((solo0, solo1)):
        np.testing.assert_allclose(
            np.asarray(batched.g_eta[b]), np.asarray(solo.g_eta), atol=1e-10
        )
        np.testing.assert_allclose(
            np.asarray(batched.messages[b]), np.asarray(solo.messages), atol=1e-10
        )


# --- (e) viz ------------------------------------------------------------------


def test_hybrid_glyphs_and_diagram(viz_gallery):
    from cffg.viz import derive
    from cffg.viz.diagram import GLYPHS

    assert GLYPHS["gaussian_mixture"] == "𝒩M"
    assert GLYPHS["gaussian_mixture_linear"] == "𝒩MA"
    t, _ = mixlin_template(K=3, do=2, di=1)
    d = derive(t)
    assert d.nodes["mix"].glyph == "𝒩MA"
    viz_gallery(t, tag="gaussian_mixture_linear switching node")


def scaled_sensor(scale):
    t, arrays = mixlin_template(di=3, do=2)
    t.ports["yout"] = PortSpec("yout", "y", PortRole.DATA)
    arrays.update(mx=np.zeros(3), Vx=np.eye(3), b=np.zeros((2, 2)), V=np.tile(np.eye(2), (2, 1, 1)),
                  A=np.array([np.eye(2, 3), [[scale, 1., 0.], [scale, 0., 0.]]]))
    return t, arrays


@pytest.mark.parametrize("x64,scale", [(False, 1e6), (True, 1e16)])
def test_scaled_sensor_retains_predictive_noise(x64, scale):
    # In output coordinates the scaled covariance is s² 11ᵀ + diag(2,1).
    # Expand the determinant and quadratic before rounding those two sums.
    det = 3 * scale**2 + 2
    log_mass = -np.log(2 * np.pi) - .5 * np.array([
        np.log(4.) + 2.5, np.log(det) + (scale**2 + 9) / det,
    ])
    expected = np.exp(log_mass - np.logaddexp.reduce(log_mass))
    with jax.enable_x64(x64):
        t, arrays = scaled_sensor(scale)
        previous = None
        for order in ([0, 1], [1, 0]):
            model = dict(arrays, A=arrays["A"][order])
            engine = Engine(compile_template(t, arrays=model))
            initial = engine.bind_data(engine.init_state(), {"yout": [1., 2.]})
            state = engine.run(initial, 40, tol=1e-5).require_converged()
            stats = engine.gaussian_node_stats(state)["mix"]
            tol = 128 * np.finfo(state.g_eta.dtype).eps
            np.testing.assert_allclose(stats["log_evidence"], log_mass[order], atol=tol, rtol=tol)
            np.testing.assert_allclose(stats["responsibility"], expected[order], rtol=tol)
            np.testing.assert_allclose(engine.marginals(state)["s"], expected[order], rtol=tol)
            current = (*engine.gaussian_marginal(state, "x"), engine.bfe(state))
            if previous is not None:
                for actual, reference in zip(current, previous, strict=True):
                    np.testing.assert_allclose(actual, reference, rtol=tol, atol=tol)
            previous = current


@pytest.mark.slow
def test_scaled_sensor_permutations_in_one_flooding_batch():
    from cffg.agents.colony import Colony

    with jax.enable_x64(False):
        t, arrays = scaled_sensor(1e6)
        colony = Colony(schedule="flood")
        observations = {"yout": [1., 2.]}
        first = colony.spawn(t, arrays, observations=observations)
        second = colony.spawn(t, dict(arrays, A=arrays["A"][::-1]), observations=observations)
        results = colony.run(40, tol=1e-5)
        engine, = colony.engines.values()
        for member, scaled_index in ((first, 1), (second, 0)):
            state = results[member].require_converged()
            mean, _ = engine.gaussian_marginal(state, "x")
            np.testing.assert_allclose(mean, [.5, 1., 0.], atol=128 * np.finfo(np.float32).eps)
            np.testing.assert_allclose(engine.marginals(state)["s"][scaled_index],
                                       3.41157605e-6, rtol=128 * np.finfo(np.float32).eps)


@pytest.mark.slow
@pytest.mark.parametrize("x64,scale", [(False, 1e3), (True, 1e8)])
@pytest.mark.parametrize("schedule", ["auto", "flood"])
def test_rotated_range_preserves_the_shared_likelihood_only(x64, scale, schedule):
    from cffg import RunStatus

    t, arrays = mixlin_template(di=2, do=2)
    t.variables["reading"] = VariableSpec("reading", dim=1)
    t.ports = {"reading": PortSpec("reading", "reading", PortRole.DATA)}
    t.factors["sensor"] = FactorSpec(
        "sensor", "gaussian_linear", {"in": "y", "out": "reading"},
        param_blobs={"matrix": "C", "offset": "zero", "cov": "R"},
    )
    t.blobs.update(_blobs("C", "zero", "R"))
    u = np.array([scale, 1.])
    arrays.update(mx=np.zeros(2), Vx=np.eye(2), A=np.tile(np.eye(2), (2, 1, 1)),
                  b=np.zeros((2, 2)), V=np.tile(np.eye(2), (2, 1, 1)),
                  C=u[None], zero=np.zeros(1), R=np.ones((1, 1)))

    def run():
        engine = Engine(compile_template(t, arrays=arrays), schedule=schedule)
        state = engine.bind_data(engine.init_state(), {"reading": [1.]})
        return engine, engine.run(state, 40, tol=1e-5)

    with jax.enable_x64(x64):
        engine, result = run()
        mean, covariance = engine.gaussian_marginal(result.require_converged(), "x")
        # Identical transitions reduce to one Gaussian with observation
        # variance from the prior, independent process noise and sensor.
        variance = 1 + 2 * (u @ u)
        tol = 128 * np.finfo(result.state.g_eta.dtype).eps
        np.testing.assert_allclose(mean, u / variance, rtol=tol)
        np.testing.assert_allclose(covariance, np.eye(2) - np.outer(u, u) / variance, rtol=tol)
        expected = .5 * (np.log(2 * np.pi * variance) + 1 / variance)
        np.testing.assert_allclose(result.free_energies[-1], expected, atol=tol, rtol=tol)

        arrays["A"][1, 1, 1] = 2.
        _, incompatible = run()
        assert incompatible.status is RunStatus.UNSUPPORTED
        assert incompatible.failure.factor == "mix"
        assert incompatible.failure.reason == "dropped_information"


@pytest.mark.parametrize("x64,schedule", [(False, "auto"), pytest.param(True, "flood", marks=pytest.mark.slow)])
def test_bounded_mixture_chart_tracks_each_output_mask(x64, schedule):
    from cffg.core import MomentProjection, moment_matching

    t, arrays = _observed_mixture(True)
    t.variables.update(tap=VariableSpec("tap", dim=1), bounded=VariableSpec("bounded", dim=1))
    t.factors["mix"].edges["in"] = "tap"
    t.factors["fork"] = FactorSpec("fork", "equality", {"a": "x", "b": "tap", "c": "bounded"})
    t.factors["limit"] = FactorSpec("limit", "gaussian_interval", {"in": "bounded"},
                                    param_blobs={"bounds": "limits"}, interval_coordinate=0)
    t.constraints.append(moment_matching("limit", "in", MomentProjection.GAUSSIAN))
    t.blobs.update(_blobs("limits"))
    arrays["limits"] = np.array([-.5, .5])
    with jax.enable_x64(x64):
        engine = Engine(compile_template(t, arrays=arrays), schedule=schedule)
        states = [engine.bind_data(engine.init_state(), {"yout": y}) for y in ([.4], None, [-.4])]
        results = engine._run_outer_batch(states, 50, tol=1e-5, harden_last=0, compiled=False)
        for result in results:
            assert np.isfinite(engine.bfe(result.require_converged()))
        for index, sign in [(0, 1), (2, -1)]:
            m, c = engine.gaussian_marginal(results[index].state, "y")
            np.testing.assert_allclose(m, [sign * .4])
            np.testing.assert_array_equal(c, 0.)
        mean, cov = engine.gaussian_marginal(results[1].state, "y")
        assert abs(mean[0]) < 1e-5 and cov[0, 0] > 0


@pytest.mark.parametrize("x64,schedule", [
    (False, "auto"), pytest.param(True, "flood", marks=pytest.mark.slow),
])
def test_narrow_interval_keeps_whitened_trust_predictions_resolvable(x64, schedule):
    from scipy.special import ndtr
    from cffg.compiler import CapacitySpec
    from cffg.core import MomentProjection, moment_matching

    t = Template("narrow")
    t.variables = {"x": VariableSpec("x", dim=1), "s": VariableSpec("s", cardinality=2)}
    t.factors["prior"] = FactorSpec("prior", "gaussian_mixture", {"out": "x", "selector": "s"},
                                    param_blobs={"mean": "m", "cov": "P"})
    t.factors["mode"] = FactorSpec("mode", "categorical", {"out": "s"}, param_blobs={"statistic": "c"})
    t.factors["limit"] = FactorSpec("limit", "gaussian_interval", {"in": "x"},
                                    param_blobs={"bounds": "bounds"}, interval_coordinate=0)
    t.constraints.append(moment_matching("limit", "in", MomentProjection.GAUSSIAN))
    arrays = dict(m=np.array([[0.], [1.]]), P=np.ones((2, 1, 1)), c=np.array([.55, .45]),
                  bounds=np.array([.99, 1.01]))
    t.blobs = _blobs(*arrays)
    mass = np.diff(ndtr(arrays["bounds"] - arrays["m"]), axis=1).ravel() * arrays["c"]
    with jax.enable_x64(x64):
        tol = 1e-8 if x64 else 2e-5
        for reserve in (False, CapacitySpec(outer_coordinates=32)):
            e = Engine(compile_template(t, arrays=arrays, reserve=reserve), schedule=schedule)
            run = e.run(e.init_state(), 20, tol=tol)
            state = run.require_converged()
            assert run.outer_residual <= tol
            np.testing.assert_allclose(e.marginals(state)["s"], mass / mass.sum(), atol=tol)
            np.testing.assert_allclose(e.bfe(state), -np.log(mass.sum()), atol=max(tol, 1e-6))
