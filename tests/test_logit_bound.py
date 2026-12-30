"""Independent conditional evidence, stationarity and solver checks for D19."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import expit, softmax

from cffg import Colony, Engine, RunStatus, compile_template
from cffg.kernels import logit_tilt
from cffg.kernels.ef import NEG
from cffg.models.factored import _Graph
from test_compiled_iteration import host
from test_multiparent_discrete import enumerate_graph


def star(priors, bias, tables, label=1):
    graph = _Graph("independent causes")
    outputs = len(bias)
    edges = {"out": ("child", outputs)}
    unary = {"child": np.eye(outputs)[label]}
    for i, d in enumerate(priors):
        role = f"x{i}"
        edges[role] = (role, len(d))
        unary[role] = np.asarray(d)
    graph.factor("response", "additive_logit", edges, param_blobs={
        "bias": graph.blob("bias", bias), "weights": graph.blob("weights", np.hstack(tables)),
    })
    for name, row in unary.items():
        graph.factor(name + "_prior", "categorical", {"out": (name, len(row))},
                     param_blobs={"statistic": graph.blob(name, row)})
    t, _ = graph.materialize()
    spec = ({n: len(p) for n, p in unary.items()},
            [("child", list(edges)[1:], {"bias": bias, "weights": np.hstack(tables)})], unary)
    return t, graph.arrays, spec


def alarm_reference(priors, *, holder=False):
    # The test-only count distribution has 17 coefficients, no latent tuples.
    coefficients = np.array([1.])
    for row in priors:
        coefficients = np.convolve(coefficients, row)
    k = np.arange(len(coefficients))
    n = len(priors)
    p = (expit(-4)**(1-k/n)*expit(2*n-4)**(k/n) if holder else expit(2*k-4))
    evidence = coefficients @ p
    other_active = k - priors[0][1] if priors[0][1] in (0, 1) else k
    others = n-1 if priors[0][1] in (0, 1) else n
    return -np.log(evidence), ((coefficients*p) @ other_active) / (others*evidence)


def alarm(prior):
    d = np.array([.9, .1])
    return star([np.asarray(prior)] + [d]*15, np.array([0., -4.]),
                [np.array([[0., 0.], [0., 2.]])]*16)


@pytest.mark.parametrize("x64,schedule", [(False, "flood"), (True, "auto")])
def test_alarm_conditional_marginals_and_evidence_against_count_polynomial(x64, schedule):
    with jax.enable_x64(x64):
        population = Colony(schedule=schedule)
        cases = {}
        for index in [2, 0, 1]:
            prior = ([.9, .1], [0., 1.], [1., 0.])[index]
            t, data, (_, _, unary) = alarm(prior)
            priors = [unary[f"x{i}"] for i in range(16)]
            cases[population.spawn(t, data)] = index, priors
        results = population.run(40, tol=1.e-10)
        assert len(population.engines) == 1
        actual = np.empty(3)
        for i, (index, priors) in cases.items():
            exact, target = alarm_reference(priors)
            previous, flat = alarm_reference(priors, holder=True)
            result = results[i]
            assert result.status is result.inner_status is RunStatus.CONVERGED
            q = population.marginals(i)
            actual[index] = q["x1"][1]
            assert abs(actual[index] - target) < .004 < abs(flat - target)
            assert exact <= result.free_energies[-1] < previous
            np.testing.assert_allclose([q[f"x{j}"][1] for j in range(2, 16)],
                                       actual[index], atol=1.e-6)
            if index:
                np.testing.assert_array_equal(q["x0"], priors[0])
            print(index, "p", target, flat, actual[index], "FE", exact, previous, result.free_energies[-1])
        np.testing.assert_allclose(actual, [.1673557, .13991683, .17154394], atol=1.e-5)
        assert actual[1] < actual[0] < actual[2]


def asymmetric(first):
    priors = (first, [.69, .21, .1], [.48, .21, .19, .12])
    bias = np.array([0., -3., -.75])
    weights = [
        np.array([[0., .1], [0., 3.1], [0., -.4]]),
        np.array([[.1, .2, -.1], [0., 1.9, 2.5], [.05, .1, .9]]),
        np.array([[0., .1, -.1, .3], [0., 1.2, .8, -.2], [0., -.1, .8, .9]]),
    ]
    return star(priors, bias, weights)


def test_conditional_stationarity_from_joint_and_signed_energy():
    shifts = []
    for first in ([.85, .15], [0., 1.], [1., 0.]):
        template, data, spec = asymmetric(first)
        engine = Engine(compile_template(template, arrays=data))
        result = engine.run(engine.init_state(), 80, tol=1.e-10)
        state = result.require_converged()
        exact, q0 = enumerate_graph(spec)
        old, qs = enumerate_graph(spec, surrogate=True)
        q = engine.marginals(state)
        shifts.append(q["x1"][1])
        assert max(np.max(abs(q[n]-q0[n])) for n in q) < .02
        assert abs(q["x1"][1]-q0["x1"][1]) < abs(qs["x1"][1]-q0["x1"][1])
        assert exact <= result.free_energies[-1] < old
        assert engine.objective_contract["approximate"]
        assert engine.objective_contract["evidence_bound"] is None
        active = engine.node_beliefs(state)["response"][1]
        qx = np.einsum("i,j,k->ijk", *(q[f"x{i}"] for i in range(3)))
        np.testing.assert_allclose(active, qx, atol=1.e-10)

        # At a stationary shift, the tilted distribution r ∝ q²/(p d)
        # has the same one-parent marginals as q. Use physical logits only.
        d = np.einsum("i,j,k->ijk", *(data[f"x{i}"] for i in range(3)))
        w = data["weights"]
        p = softmax(data["bias"][:, None, None, None] + w[:, :2, None, None]
                    + w[:, None, 2:5, None] + w[:, None, None, 5:], axis=0)[1]
        r = np.divide(qx**2, d*p, where=d>0, out=np.zeros_like(d))
        assert engine.bfe(state) == pytest.approx(np.log(r.sum()), abs=1.e-9)
        r /= r.sum()
        for i in range(3):
            other = tuple(j for j in range(3) if i != j)
            np.testing.assert_allclose(r.sum(axis=other), q[f"x{i}"], atol=1.e-10)
    assert shifts[1] < shifts[0] < shifts[2]


@pytest.mark.parametrize("x64", [False, True])
def test_iterative_host_device_and_real_reserved_growth(x64):
    from test_capacity import copies

    t, data, _ = asymmetric([.85, .15])
    tol = 1.e-10 if x64 else 1.e-6
    with jax.enable_x64(x64):
        def solve(count, reserve):
            e = Engine.from_template(copies(t, count), arrays=data, reserve=reserve)
            r = e.run(e.init_state(), 32, tol=tol)
            assert r.status is RunStatus.CONVERGED
            return e, r, e.bfe(r.state)

        # Three of the four unary inputs share the width-four padded bank.
        # Grow 18 -> 21 rows within its capacity of 31.
        solve(6, True)
        with jax.no_tracing():
            grown, result, energy = solve(7, True)
        reference, expected, expected_energy = solve(7, False)
        assert energy == pytest.approx(expected_energy, rel=2.e-6)
        for name, p in grown.marginals(result.state).items():
            np.testing.assert_allclose(p, reference.marginals(expected.state)[name], atol=2*tol)
        replay = host(reference, reference.init_state(), 32, tol=tol)
        np.testing.assert_allclose(replay.free_energies, expected.free_energies, atol=4*tol)
        assert replay.status is expected.status


def test_inner_budget_residual_gauge_and_implicit_tangent():
    rng = np.random.default_rng(379)
    w = jnp.asarray(rng.normal(size=(4, 3, 5)))
    shifts = w - w[:, :, :1]
    offset = jnp.arange(5) / 7
    d = jnp.log(jnp.full((4, 3), 1/3))
    stopped = logit_tilt.conditional(d, shifts, offset, max_iters=0)
    assert stopped.status == 1 and stopped.residual > 0
    bad = logit_tilt.conditional(d, shifts.at[2, 2, 1].set(jnp.nan), offset)
    assert bad.status == 2

    def shifted(logits):
        return logit_tilt.conditional(jax.nn.log_softmax(logits, axis=-1), shifts, offset)
    fit = shifted(d)
    assert fit.status == 0
    gradient = jax.jit(jax.grad(lambda data: shifted(data).cost))(d)
    np.testing.assert_allclose(gradient, np.exp(d)-np.exp(d+fit.tilt), atol=2.e-10)
    direction = jnp.asarray(rng.normal(size=d.shape))
    _, tangent = jax.jvp(lambda data: shifted(data).tilt, (d,), (direction,))
    step = np.cbrt(np.finfo(float).eps)
    expected = (shifted(d + step*direction).tilt - shifted(d - step*direction).tilt)/(2*step)
    np.testing.assert_allclose(tangent, expected, atol=1.e-7)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_high_contrast_asymmetric_vacuous_and_sparse_rows(dtype):
    rng = np.random.default_rng(13)
    with jax.enable_x64(dtype is np.float64):
        for n, k, y, magnitude in [(2, 6, 5, 10.), (16, 3, 4, 2.), (160, 2, 2, 2.)]:
            weights = jnp.asarray(rng.normal(size=(3, y, n*k))*magnitude, dtype)
            incoming = jnp.zeros((3, n+1, max(k, y)), dtype)
            incoming = incoming.at[1, 1:, 0].set(NEG)
            params = {"weights": weights, "bias": jnp.zeros((3,y), dtype)}
            cards = (y,) + (k,)*n
            fit = jax.jit(lambda x, p: logit_tilt.update(x, p, cards, max(y, k), None))(incoming, params)
            np.testing.assert_array_equal(fit.status, 0)
            assert np.isfinite(fit.outgoing).all() and np.isfinite(fit.residual).all()
            np.testing.assert_allclose(np.exp(fit.outgoing).sum(-1), 1., atol=2.e-5)


def test_parent_column_gauges_cancel_before_score_accumulation():
    # A common large logit offset must not round the distinct bias away.
    with jax.enable_x64(False):
        t, data, _ = asymmetric([.4, .6])
        data["weights"].fill(np.finfo(np.float32).max/2)
        e = Engine.from_template(t, arrays=data)
        state = e.run(e.init_state(), 20, tol=1.e-6).require_converged()
        cost = -np.log(softmax(data["bias"])[1])
        assert e.bfe(state) == pytest.approx(cost, abs=1.e-5)
        score = e.score_assignment(state, dict(child=1, x0=0, x1=0, x2=1))
        assert score.factor_energies["response"] == pytest.approx(cost, abs=1.e-5)


@pytest.mark.parametrize("schedule", ["auto", "flood"])
def test_inner_budget_survives_transport_and_reports_the_responsible_node(schedule):
    from dataclasses import replace
    from functools import partial

    t, data, _ = asymmetric([.85, .15])
    arena = compile_template(t, arrays=data)
    groups = []
    for group in arena.groups:
        if group.mode == "variational":
            binding = group.kernel.binding
            rule = replace(binding.bp, message=partial(logit_tilt.update, max_iters=0))
            group = replace(group, kernel=replace(group.kernel, binding=replace(binding, bp=rule)))
        groups.append(group)
    e = Engine(replace(arena, groups=tuple(groups)), schedule=schedule)
    result = e.run(e.init_state(), 40, tol=1.e-8)
    assert result.status is result.inner_status is RunStatus.BUDGET_EXHAUSTED
    assert result.failure.factor == "response"


def test_information_readout_projects_the_same_conditional_belief():
    from cffg.core import PortRole, PortSpec
    from test_sensing_information import information

    t, data, _ = asymmetric([1., 0.])
    for name in ("child", "x2"):
        del t.factors[name + "_prior"]
        t.ports[name] = PortSpec(name, name, PortRole.DATA)
    e = Engine.from_template(t, arrays=data)
    state = e.bind_data(e.init_state(), {"child": None, "x2": None})
    state = e.run(state, 40, tol=1.e-9).require_converged()
    joint = e.node_beliefs(state)["response"]
    gains = e.eig(state, "x1", ["child", "x2"])
    assert gains["child"] == pytest.approx(information(joint.sum(axis=(1, 3))))
    assert gains["x2"] == pytest.approx(information(joint.sum(axis=(0, 1))))
    assert e.eig(state, "child", ["x2"])["x2"] == pytest.approx(information(joint.sum(axis=(1, 2))))
