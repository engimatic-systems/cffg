"""Block-Gaussian and independently integrated selector-effect authorities."""

from dataclasses import replace
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.stats import multivariate_normal, norm

from cffg import Engine, RunStatus, compile_template
from cffg.core.ir import BlobRef, FactorSpec, PortRole, PortSpec, Template, VariableSpec


def factor(t, a, name, kind, edges, **params):
    paths = {}
    for r, v in params.items():
        key = f"{name}/{r}"
        t.blobs[key] = BlobRef(key, key + ".npy")
        a[key] = np.asarray(v, dtype=float)
        paths[r] = key
    t.factors[name] = FactorSpec(name, kind, edges, param_blobs=paths)


def gaussian_tree():
    t, a = Template("affine tree"), {}
    dims = {"p": 2, "q": 1, "r": 2, "z": 2, "y": 2}
    t.variables.update({n: VariableSpec(n, dim=d) for n, d in dims.items()})
    for n in ["p", "q", "r"]:
        d = dims[n]
        factor(
            t,
            a,
            "prior_" + n,
            "gaussian",
            {"out": n},
            mean=np.arange(d) + 0.3,
            cov=0.8 * np.eye(d) + 0.1 * np.ones((d, d)),
        )
    factor(
        t,
        a,
        "z",
        "gaussian_affine",
        {"out": "z", "x0": "p", "x1": "q"},
        matrix=[[1, 0.2, 0.4], [0.1, 1.2, -0.3]],
        offset=[0.3, -0.2],
        cov=[[0.8, 0.15], [0.15, 0.6]],
    )
    factor(
        t,
        a,
        "y",
        "gaussian_affine",
        {"out": "y", "x0": "z", "x1": "r"},
        matrix=[[0.9, 0.2, -0.6, 0.4], [-0.3, 0.8, 0.2, 1.0]],
        offset=[-0.2, 0.5],
        cov=[[0.6, -0.1], [-0.1, 0.7]],
    )
    t.ports["data"] = PortSpec("data", "y", PortRole.DATA)
    return t, a


def joint_prior(a):
    mean = np.concatenate([a["prior_" + n + "/mean"] for n in "pqr"])
    cov = block_diag(*(a["prior_" + n + "/cov"] for n in "pqr"))
    for node, inputs in (("z", [0, 1, 2]), ("y", [5, 6, 3, 4])):
        matrix = np.zeros((2, len(mean)))
        matrix[:, inputs] = a[node + "/matrix"]
        mean = np.r_[mean, matrix @ mean + a[node + "/offset"]]
        cross = matrix @ cov
        cov = np.block([[cov, cross.T], [cross, matrix @ cross.T + a[node + "/cov"]]])
    return mean, cov


@pytest.mark.parametrize("x64", [True, False])
@pytest.mark.parametrize("schedule", ["auto", "flood"])
def test_multilayer_posterior_and_ledger(x64, schedule):
    t, a = gaussian_tree()
    mean, cov = joint_prior(a)
    y = np.array([0.3, 0.7])
    gain = np.linalg.solve(cov[-2:, -2:], cov[-2:, :-2]).T
    post = mean[:-2] + gain @ (y - mean[-2:])
    conditional = cov[:-2, :-2] - gain @ cov[-2:, :-2]
    with jax.enable_x64(x64):
        engine = Engine(compile_template(t, arrays=a), schedule=schedule)
        tol = 256 * np.finfo(np.float64 if x64 else np.float32).eps
        state = engine.bind_data(engine.init_state(), {"data": y})
        result = engine.run(state, 80, tol=tol)
        assert result.status is RunStatus.CONVERGED
        assert engine.bfe(result.state) == pytest.approx(
            -multivariate_normal.logpdf(y, mean[-2:], cov[-2:, -2:]), abs=tol
        )
        marginals = engine.gaussian_marginals(result.state)
        for n, sl in zip("pqrz", [slice(0, 2), slice(2, 3), slice(3, 5), slice(5, 7)], strict=True):
            m, v = marginals[n]
            np.testing.assert_allclose(m, post[sl], atol=tol, rtol=0)
            np.testing.assert_allclose(v, conditional[sl, sl], atol=tol, rtol=0)
        missing = engine.run(engine.bind_data(state, {"data": None}), 80, tol=tol)
        assert missing.status is RunStatus.CONVERGED and abs(engine.bfe(missing.state)) < tol


@pytest.mark.parametrize("x64", [True, False])
def test_vacuous_parent_only_erases_its_image(x64):
    from cffg.kernels.multiparent_gaussian import messages

    with jax.enable_x64(x64):
        p = dict(A=jnp.eye(2)[None], b=jnp.zeros((1, 2)), W=jnp.eye(2)[None])
        e = jnp.zeros((1, 3, 2)).at[0, 2, 0].set(4)
        l = jnp.zeros((1, 3, 2, 2)).at[0, 2, 0, 0].set(2)
        args = (p, (2, 1, 1), 0, jnp.array([[1.0, 3.0]]), jnp.array([True]))
        out = messages(e, l, *args)
        np.testing.assert_allclose(out[0][0][0], [0, 4 / 3], atol=1e-6)
        np.testing.assert_allclose(out[0][1][0], np.diag([0, 2 / 3]), atol=1e-6)
        np.testing.assert_allclose(out[2][0][0], [3.0], atol=1e-6)
        tilted = messages(e.at[0, 1, 0].set(0.3), l, *args)
        np.testing.assert_allclose(tilted[0][0][0], [0.3, 4 / 3], atol=1e-6)

        rotation = jnp.array([[0.8, -0.6], [0.6, 0.8]])
        rotated = messages(e, l, {**p, "A": rotation[None]}, *args[1:])
        expected = rotation @ jnp.diag(jnp.array([0.0, 2 / 3])) @ rotation.T
        np.testing.assert_allclose(rotated[0][1][0], expected, atol=2e-6)


def hybrid_case():
    t, a = Template("selector offsets"), {}
    t.variables["y"] = VariableSpec("y", dim=1)
    factor(t, a, "goal", "gaussian", {"out": "y"}, mean=[1.5], cov=[[0.8]])
    params = dict(matrix=[[1.0, 0.8]], offset=[0.15], cov=[[0.2]])
    edges = {"out": "y"}
    for i, (m, w) in enumerate((([-1.0, 2.0], [0.4, 0.6]), ([0.0, 0.5, 1.0], [0.25, 0, 0.75]))):
        name = f"s{i}"
        t.variables[name] = VariableSpec(name, len(m))
        edges[name] = name
        factor(t, a, "prior" + name, "categorical", {"out": name}, statistic=w)
        params[f"component_mean{i}"] = np.array(m)[:, None]
        params[f"component_cov{i}"] = np.full((len(m), 1, 1), 0.3)
    factor(t, a, "h", "gaussian_affine_mixture", edges, **params)
    return t, a


def hybrid_oracle(a):
    weights = [a[f"priors{i}/statistic"] for i in range(2)]
    means = [a[f"h/component_mean{i}"][:, 0] for i in range(2)]
    variances = [a[f"h/component_cov{i}"][:, 0, 0] for i in range(2)]
    b, noise = a["h/offset"].item(), a["h/cov"].item()
    goal, vgoal = a["goal/mean"].item(), a["goal/cov"].item()
    transform = a["h/matrix"][0]
    m = np.array([w @ mu for w, mu in zip(weights, means, strict=True)])
    v = np.array(
        [
            w @ (s + (mu - center) ** 2)
            for w, s, mu, center in zip(weights, variances, means, m, strict=True)
        ]
    )
    pred = b + transform @ m
    var = noise + (transform**2) @ v
    cross = np.r_[transform * v, var]
    posterior = np.r_[m, pred] + cross * (goal - pred) / (var + vgoal)
    cov = np.block(
        [[np.diag(v), (transform * v)[:, None]], [(transform * v)[None, :], np.array([[var]])]]
    )
    cov -= np.outer(cross, cross) / (var + vgoal)
    entropy = lambda var: 0.5 * np.log(2 * np.pi * np.e * var)

    def kl(x, s, u, r):
        return 0.5 * (np.log(r / s) + (s + (x - u) ** 2) / r - 1)

    h = np.r_[-transform, 1.0]
    residual = (h @ posterior - b) ** 2 + h @ cov @ h
    energy = 0.5 * (np.log(2 * np.pi * noise) + residual / noise) - 0.5 * (
        3 * np.log(2 * np.pi * np.e) + np.linalg.slogdet(cov)[1]
    )
    energy += kl(posterior[-1], cov[-1, -1], goal, vgoal) + entropy(cov[-1, -1])
    selector = []
    for i in range(2):
        other = 1 - i
        location = (goal - b - transform[other] * m[other]) / transform[i]
        variance = (noise + vgoal + transform[other] ** 2 * v[other]) / transform[i] ** 2
        rho = weights[i] * norm.pdf(location, means[i], np.sqrt(variance + variances[i]))
        rho /= rho.sum()
        selector.append(rho)
        live = rho > 0
        cm = (means[i] * variance + location * variances[i]) / (variance + variances[i])
        cv = variance * variances[i] / (variance + variances[i])
        energy += np.sum(
            rho[live]
            * (
                np.log(rho[live] / weights[i][live])
                + kl(cm[live], cv[live], means[i][live], variances[i][live])
            )
        )
        energy += entropy(cov[i, i])
    physical = sum(
        weights[0][i]
        * weights[1][j]
        * norm.pdf(
            goal,
            b + transform @ [means[0][i], means[1][j]],
            np.sqrt(noise + vgoal + (transform**2) @ [variances[0][i], variances[1][j]]),
        )
        for i, j in product(range(len(means[0])), range(len(means[1])))
    )
    return posterior, cov, selector, energy, -np.log(physical)


@pytest.mark.parametrize("x64", [False, True])
def test_hybrid_messages_and_energy_match_factored_projection(x64):
    t, a = hybrid_case()
    m, v, selector, energy, physical = hybrid_oracle(a)
    with jax.enable_x64(x64):
        engine = Engine(compile_template(t, arrays=a))
        tol = 256 * np.finfo(np.float64 if x64 else np.float32).eps
        root = engine.run(engine.init_state(), 100, tol=tol)
        assert root.status is RunStatus.CONVERGED
        np.testing.assert_allclose(engine.bfe(root.state), energy, atol=tol, rtol=0)
        for i, n in enumerate(("h/effect0", "h/effect1", "y")):
            got = engine.gaussian_marginals(root.state)[n]
            np.testing.assert_allclose(got[0], [m[i]], atol=tol, rtol=0)
            np.testing.assert_allclose(got[1], [[v[i, i]]], atol=tol, rtol=0)
        for i, label in enumerate(selector):
            np.testing.assert_allclose(engine.marginals(root.state)[f"s{i}"], label, atol=tol, rtol=0)
        print(f"hybrid projected FE={energy:.9f}, exact mixture FE={physical:.9f}")


@pytest.mark.parametrize("hybrid", [False, True])
def test_schema_bundles_replicas_and_colony(hybrid, tmp_path):
    from cffg.vm.bundle import load_bundle, save_bundle
    from cffg.agents.colony import Colony
    from cffg.core.ir import Expose, PlateSpec
    from cffg.core.serialize import from_json, to_json

    t, a = hybrid_case() if hybrid else gaussian_tree()
    a = {k: v.copy() for k, v in a.items()}
    plate = Template("copies", plates={"copy": PlateSpec(from_json(to_json(t)), (2,), (Expose(),))})
    path = tmp_path / "multi.cffgz"
    save_bundle(path, plate, a)
    loaded = load_bundle(path)
    assert all(ref.path for ref in loaded.template.plates["copy"].fragment.blobs.values())
    engine = Engine(compile_template(loaded.template, arrays=loaded.arrays))
    state = engine.init_state()
    if not hybrid:
        state = engine.bind_data(state, {p: np.array([0.2, 0.7]) for p in engine.arena.gauss_data})
    result = engine.run(state, 100, tol=1e-8)
    assert result.status is RunStatus.CONVERGED
    colony = Colony(schedule="flood")
    ids = []
    for shift in (0.0, 0.3):
        values = a.copy()
        changed = "goal/mean" if hybrid else "prior_p/mean"
        values[changed] = a[changed] + shift
        ids.append(
            colony.spawn(t, values, observations=None if hybrid else {"data": np.array([0.2, 0.7])})
        )
    references = {}
    for i in ids:
        instance = colony.instances[i]
        one = colony.engines[instance.key]
        sr = one.run(instance.state, 100, tol=1e-8)
        references[i] = one.bfe(sr.state)
    batch = colony.run(100, tol=1e-8)
    for i, sr in batch.items():
        assert sr.status is RunStatus.CONVERGED
        assert colony.engines[colony.instances[i].key].bfe(sr.state) == pytest.approx(references[i])
    assert engine.bfe(result.state) == pytest.approx(2 * references[ids[0]])


def test_improper_joint_and_empty_selector_support_are_loud():
    t, a = Template("unanchored translations"), {}
    for name in ("x", "z", "a", "b"):
        t.variables[name] = VariableSpec(name, dim=1)
    for name in ("a", "b"):
        factor(t, a, "prior_" + name, "gaussian", {"out": name}, mean=[0], cov=[[1.0]])
    for dest, src, offset in (("x", "z", "a"), ("z", "x", "b")):
        factor(
            t,
            a,
            "sum_" + dest,
            "gaussian_affine",
            dict(out=dest, x0=src, x1=offset),
            matrix=[[1.0, 1.0]],
            offset=[0],
            cov=[[1.0]],
        )
    engine = Engine(compile_template(t, arrays=a))
    bad = engine.run(engine.init_state(), 30, tol=1e-8)
    assert bad.status is not RunStatus.CONVERGED and engine.bfe(bad.state) == np.inf

    from cffg.compiler.compiled import NEG

    t, a = hybrid_case()
    engine = Engine(compile_template(t, arrays=a))
    state = engine.init_state()
    group = next(g for g in engine.arena.groups if "priors0" in g.members)
    key = dict(group.parameter_paths)["logf"]
    changed = dict(state.params)
    changed[key] = changed[key].at[group.members.index("priors0")].set(NEG)
    result = engine.run(replace(state, params=changed), 30, tol=1e-8)
    assert result.status is RunStatus.INFEASIBLE


@pytest.mark.slow
def test_sixteen_64_dimensional_parents():
    t, a = Template("wide affine"), {}
    n, d = 16, 64
    t.variables["y"] = VariableSpec("y", dim=d)
    edges = {"out": "y"}
    for i in range(n):
        parent = f"x{i}"
        edges[parent] = parent
        t.variables[parent] = VariableSpec(parent, dim=d)
        factor(
            t, a, "prior" + parent, "gaussian", {"out": parent}, mean=np.full(d, i / n), cov=np.eye(d)
        )
    factor(
        t,
        a,
        "sum",
        "gaussian_affine",
        edges,
        matrix=np.tile(np.eye(d), (1, n)),
        offset=np.full(d, 0.5),
        cov=2 * np.eye(d),
    )
    t.ports["Y"] = PortSpec("Y", "y", PortRole.DATA)
    y = np.arange(d) * 0.01
    engine = Engine(compile_template(t, arrays=a))
    result = engine.run(engine.bind_data(engine.init_state(), {"Y": y}), 80, tol=1e-8)
    expected = -norm.logpdf(y, 0.5 + (n - 1) / 2, np.sqrt(n + 2)).sum()
    assert result.status is RunStatus.CONVERGED
    assert engine.bfe(result.state) == pytest.approx(expected, rel=1e-11)


def test_continuous_and_selector_parents_share_one_conditional():
    t, a = hybrid_case()
    t.variables["background"] = VariableSpec("background", dim=1)
    factor(t, a, "background_prior", "gaussian", {"out": "background"}, mean=[0.25], cov=[[0.4]])
    affine = t.factors["h"]
    t.factors["h"] = replace(affine, edges={**affine.edges, "x0": "background"})
    effective = {**a, "h/offset": a["h/offset"] + 0.65 * 0.25, "h/cov": a["h/cov"] + 0.65**2 * 0.4}
    m, v, selectors, energy, _ = hybrid_oracle(effective)
    a["h/matrix"] = np.column_stack(([0.65], a["h/matrix"]))
    engine = Engine(compile_template(t, arrays=a))
    result = engine.run(engine.init_state(), 100, tol=1e-8)
    assert result.status is RunStatus.CONVERGED
    assert engine.bfe(result.state) == pytest.approx(energy, abs=1e-8)
    mu, covariance = engine.gaussian_marginals(result.state)["y"]
    np.testing.assert_allclose(mu, [m[-1]], atol=1e-8)
    np.testing.assert_allclose(covariance, [[v[-1, -1]]], atol=1e-8)
    for i, probabilities in enumerate(selectors):
        np.testing.assert_allclose(engine.marginals(result.state)[f"s{i}"], probabilities, atol=1e-8)


@pytest.mark.slow
def test_many_selectors_keep_only_the_sum_of_component_counts():
    n = 16
    t, a = Template("independent effects"), {}
    t.variables["out"] = VariableSpec("out", dim=1)
    t.ports["reading"] = PortSpec("reading", "out", PortRole.DATA)
    edges = {"out": "out"}
    params = {"matrix": np.ones((1, n)), "offset": [0.0], "cov": [[1.0]]}
    for i in range(n):
        name = f"s{i}"
        edges[name] = name
        t.variables[name] = VariableSpec(name, 2)
        factor(t, a, "prior" + name, "categorical", {"out": name}, statistic=[0.5, 0.5])
        params[f"component_mean{i}"] = [[0.0], [1.0]]
        params[f"component_cov{i}"] = [[[0.5]], [[0.5]]]
    factor(t, a, "combined", "gaussian_affine_mixture", edges, **params)
    e = Engine(compile_template(t, arrays=a))
    assert sum(len(g.members) * g.k_sel for g in e.arena.mix_groups) == 2 * n
    r = e.run(e.init_state(), 100, tol=1e-8)
    assert r.status is RunStatus.CONVERGED
    mean, cov = e.gaussian_marginals(r.state)["out"]
    np.testing.assert_allclose(mean, [0.5 * n])
    np.testing.assert_allclose(cov, [[1.0 + 0.75 * n]])


def test_float32_resolves_nearly_parallel_free_directions():
    from cffg.kernels.multiparent_gaussian import energy, messages

    with jax.enable_x64(False):
        delta = 1e-4
        matrix = jnp.array([[1.0, 1.0], [0.0, delta]])
        params = dict(A=matrix[None], b=jnp.zeros((1, 2)), W=jnp.eye(2)[None])
        e = jnp.zeros((1, 3, 2))
        l = jnp.zeros((1, 3, 2, 2))
        args = (e, l, params, (2, 1, 1), 0, jnp.zeros((1, 2)), jnp.array([True]))
        outgoing = messages(*args)
        np.testing.assert_array_equal(outgoing[0][1], np.zeros((1, 2, 2)))
        np.testing.assert_allclose(energy(*args), [np.log(delta)], atol=1e-4, rtol=0)


def test_annihilated_null_direction_cannot_normalize_the_joint():
    from cffg.kernels.multiparent_gaussian import energy, messages

    with jax.enable_x64(True):
        h = jnp.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
        # The first parent's one flat axis is (-1, 1, -1). It cannot change y.
        params = dict(
            A=jnp.column_stack((h, jnp.zeros(2)))[None], b=jnp.zeros((1, 2)), W=jnp.eye(2)[None]
        )
        e = jnp.zeros((1, 3, 3))
        l = jnp.zeros((1, 3, 3, 3)).at[0, 1].set(h.T @ h).at[0, 2, 0, 0].set(1)
        args = (e, l, params, (2, 3, 1), 0, jnp.zeros((1, 2)), jnp.array([True]))
        np.testing.assert_allclose(messages(*args)[0][1][0], 0.5 * np.eye(2), atol=1e-12)
        assert np.isinf(energy(*args)[0])


@pytest.mark.parametrize("x64", [True, False])
def test_rank_one_goal_and_flat_linear_tilt_are_differentiable(x64):
    from cffg.kernels.multiparent_gaussian import messages, energy

    with jax.enable_x64(x64):
        # Repeated targets in one direction leave the perpendicular fully flat.
        direction = jnp.array([1., .8])
        flat = jnp.array([-.8, 1.])
        b = jnp.array([.45, .9])
        params = dict(A=jnp.column_stack((jnp.eye(2), b))[None], b=jnp.zeros((1, 2)),
                      W=5 * jnp.eye(2)[None])
        precision = jnp.array([[np.zeros((2, 2)), np.eye(2), np.diag([2., 0.])]])
        p = precision.at[0, 0].set(4 * jnp.outer(direction, direction))

        def solve(z):
            h = jnp.zeros((1, 3, 2)).at[0, 0].set(z * direction + .3 * flat)
            args = (h, p, params, (2, 2, 1), None, None, None)
            pair = messages(*args)[1]
            return pair[0][0], pair[1][0], energy(*args)[0]

        value, tangent = jax.jit(lambda z: jax.jvp(solve, (z,), (jnp.ones_like(z),)))(jnp.array(80.))
        c = .2 * np.eye(2) + .5 * np.outer(b, b)
        v = np.asarray(direction)
        gain = np.eye(2) - 4 * np.outer(v, v @ c) / (1 + 4 * v @ c @ v)
        tol = 256 * np.finfo(v.dtype).eps
        np.testing.assert_allclose(value[0], gain @ (80 * v + .3 * flat), rtol=tol)
        np.testing.assert_allclose(value[1], gain @ p[0, 0], rtol=tol)
        np.testing.assert_allclose(tangent[0], gain @ v, rtol=tol)
        assert np.isfinite(value[2]) and np.isfinite(tangent[2])


def test_multiple_point_rows_keep_unequal_widths_and_missing_input_volume():
    t, a = Template("affine measurements"), {}
    for name, d in (("y", 1), ("x", 2), ("u", 1)):
        t.variables[name] = VariableSpec(name, dim=d)
        t.ports[name] = PortSpec(name, name, PortRole.DATA)
    factor(t, a, "step", "gaussian_affine", {"x1": "u", "out": "y", "x0": "x"},
           matrix=[[1., 2., 3.]], offset=[.5], cov=[[.25]])
    engine = Engine.from_template(t, arrays=a)
    for command, target in (([1.], -norm.logpdf(.5, scale=.5)), (None, np.log(3.))):
        data = {"y": [5.], "x": [-1., 1.], "u": command}
        initial = engine.bind_data(engine.init_state(), data)
        state = engine.run(initial, 16, tol=1e-9).require_converged()
        assert engine.bfe(state) == pytest.approx(target, abs=1e-9)
        stats = engine.gaussian_node_stats(state, centered=True)["step"]
        np.testing.assert_allclose(stats["mean"], [5., -1., 1., 1. if command else 3.5/3])
        np.testing.assert_allclose(stats["cov_xx"], np.diag([0., 0., 0. if command else .25/9]))
