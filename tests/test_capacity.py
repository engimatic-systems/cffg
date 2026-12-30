"""Capacity-sized executables must solve the newly active graph."""

from dataclasses import replace

import jax
import numpy as np
import pytest

from cffg.compiler import CapacitySpec
from cffg import Engine
from cffg.core.ir import Template


def copies(template, count):
    variables, factors, ports, constraints = {}, {}, {}, []
    for i in range(count):
        prefix = f"{i}/"
        for name, variable in template.variables.items():
            variables[prefix + name] = replace(variable, name=prefix + name)
        for name, factor in template.factors.items():
            factors[prefix + name] = replace(
                factor,
                name=prefix + name,
                edges={role: prefix + edge for role, edge in factor.edges.items()},
                param_edges={
                    role: prefix + edge for role, edge in factor.param_edges.items()
                },
            )
        for name, port in template.ports.items():
            ports[prefix + name] = replace(
                port, name=prefix + name, variable=prefix + port.variable
            )
        constraints.extend(
            replace(c, target=prefix + c.target) for c in template.constraints
        )
    return Template(
        template.name,
        variables=variables,
        factors=factors,
        ports=ports,
        constraints=constraints,
        blobs=template.blobs,
    )


@pytest.mark.parametrize(
    "family",
    [
        "noisy_max",
        "additive_logit",
        "gaussian_affine",
        "gaussian_affine_mixture",
        "gamma_poisson",
    ],
)
@pytest.mark.parametrize("schedule", ["auto", "flood"])
def test_reserved_growth(family, schedule):
    from test_multiparent_discrete import model
    from test_multiparent_gaussian import gaussian_tree, hybrid_case

    if family == "gaussian_affine":
        template, data = gaussian_tree()
    elif family == "gamma_poisson":
        from test_ef_engine import gamma_poisson

        template, data = gamma_poisson(1)
    elif family == "gaussian_affine_mixture":
        template, data = hybrid_case()
    else:
        template, data, _ = model(family)
    from cffg import compile_template

    expanded = copies(template, 2)
    arena = compile_template(expanded, arrays=data)
    spec = CapacitySpec(
        domain_buckets=False,
        message_slots=arena.n_slots,
        message_values=arena.n_message_values,
        gaussian_slots=arena.n_gslots,
        gaussian_eta_values=arena.n_g_eta_values,
        gaussian_precision_values=arena.n_g_lam_values,
        ef_slots=arena.n_efslots,
        ef_observations=arena.n_ef_obs,
        observation_rows=arena.n_obs_rows,
        observation_values=arena.n_g_obs_values,
        group_rows={
            g.name: len(g.members) + 1
            for g in (*arena.groups, *arena.gauss_groups, *arena.mix_groups)
        },
        entropy_pairs=16,
        stages=64,
    )

    def solve(n, reserve):
        graph = copies(template, n)
        engine = Engine.from_template(
            graph, arrays=data, reserve=reserve, schedule=schedule
        )
        state = engine.init_state()
        if family == "gaussian_affine":
            state = engine.bind_data(
                state,
                {name: [1.0, -0.3] for name in graph.ports if name.endswith("/data")},
            )
        if family == "gamma_poisson":
            state = engine.bind_data(state, {name: 3 for name in graph.ports})
        result = engine.run(state, 40, tol=1e-5)
        return result, engine.bfe(result.state)

    solve(1, spec)
    with jax.no_tracing():
        grown, actual = solve(2, spec)
    reference, energy = solve(2, False)
    assert np.isfinite(actual)
    np.testing.assert_allclose(actual, energy, rtol=1e-5, atol=1e-5)
    assert grown.status == reference.status
    assert grown.iterations == reference.iterations


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_gfe_padding_excludes_latent_coordinates_from_primal_and_derivative(dtype):
    import jax.numpy as jnp

    from cffg.compiler.compiled import NEG
    from cffg.kernels.rules import gfe_energy_stats, gfe_stationary_stats

    a = np.array([[1.0, 1.0], [0.0, 0.0]], dtype)
    goal = jnp.array([[np.log(np.finfo(dtype).tiny), 0]], dtype)
    cavity = jnp.log(jnp.full((1, 2), 0.5, dtype))

    def evaluate(channel, incoming, widths):
        h = jnp.zeros_like(incoming)
        args = (incoming, jnp.asarray(channel)[None], h)
        solution, residual, status = gfe_stationary_stats(*args, goal, widths=widths)
        energy, derivative = jax.value_and_grad(
            lambda g: gfe_energy_stats(*args, g, widths=widths).sum()
        )(goal)
        return solution, residual, status, energy, derivative

    exact = evaluate(a, cavity, None)
    padded = evaluate(
        np.pad(a, ((0, 0), (0, 2))),
        jnp.pad(cavity, ((0, 0), (0, 2)), constant_values=NEG),
        jnp.array([2], jnp.int32),
    )
    np.testing.assert_array_equal(padded[0][:, 2:], 0.0)
    for live, expected in zip((padded[0][:, :2], *padded[1:]), exact, strict=True):
        np.testing.assert_allclose(
            live, expected, rtol=16 * np.finfo(dtype).eps, atol=16 * np.finfo(dtype).eps
        )


def test_learning_bundle_and_carried_belief_survive_reserved_growth(tmp_path):
    from test_learning_schema import _categorical

    from cffg.vm.bundle import load_bundle, save_bundle
    from cffg.core.ir import BlobRef, FactorSpec, LearnableSpec
    from cffg.vm.learn import Learnables
    from cffg.vm.runtime_types import _replace

    unit, data = _categorical()
    data["boundary"] = np.array([0.6, 0.4])

    def graph(count):
        t = copies(unit, count)
        t.blobs = {**t.blobs, "boundary": BlobRef("boundary", "boundary.npy")}
        t.learnables = {"q": LearnableSpec("q", "dirichlet", ("p",), ("0/f",))}
        t.ports.pop("0/output")
        t.factors["boundary"] = FactorSpec(
            "boundary",
            "categorical",
            {"out": "0/x"},
            param_blobs={"statistic": "boundary"},
        )
        return t

    t = graph(9)
    tight = Engine.from_template(t, arrays=data)
    start = tight.run(tight.init_state(), 20)
    learner = Learnables(tight, priors={"q": np.ones(2)})
    learner.accumulate(tight, start)
    posterior = learner.state_dict()
    carried = tight.marginals(start.require_converged(), edges=["0/x"])["0/x"]
    save_bundle(
        tmp_path / "grown.cffgz", t, {**data, "boundary": carried}, learnables=learner
    )
    restored = load_bundle(tmp_path / "grown.cffgz", reserve=True)

    def solve(t, reserve):
        engine = Engine.from_template(t, arrays=restored.arrays, reserve=reserve)
        state = engine.init_state()
        state = _replace(state, params=restored.learnables.write(engine, state.params))
        result = engine.run(state, 20)
        return engine, result, engine.bfe(result.state)

    solve(restored.template, True)
    for count in (10, 11):
        expanded = graph(count)
        with jax.no_tracing():
            elastic, result, energy = solve(expanded, True)
        compact, reference, comparison = solve(expanded, False)
        assert result.status == reference.status
        np.testing.assert_allclose(energy, comparison)
        for edge, value in compact.marginals(reference.state).items():
            np.testing.assert_allclose(
                elastic.marginals(result.state, edges=[edge])[edge], value
            )
    for key, value in posterior.items():
        np.testing.assert_array_equal(restored.learnables.state_dict()[key], value)


def test_colony_batches_after_adding_factors_and_variables():
    from test_learning_schema import _categorical

    from cffg.agents.colony import Colony

    template, data = _categorical()

    def solve(count):
        colony = Colony(schedule="flood", reserve=True)
        for weights in ([0.2, 0.8], [0.7, 0.3]):
            colony.spawn(copies(template, count), {**data, "p": np.array(weights)})
        return colony.run(4)

    solve(5)
    with jax.no_tracing():
        grown = solve(6)
    for result in grown.values():
        assert np.isfinite(result.free_energies).all()


def test_planning_coordinates_grow_without_compilation():
    from cffg.core.ir import (
        BlobRef,
        ConstraintKind,
        ConstraintSpec,
        FactorSpec,
        VariableSpec,
    )
    from cffg.vm.outer_chart import OuterArrays, build_outer_chart

    variables = {"x": VariableSpec("x", 3), "z": VariableSpec("z", 3)}
    arrays = {
        "p": np.array([0.35, 0.55, 0.1]),
        "a": 0.7 * np.eye(3) + 0.1,
        "c": np.array([0.2, 0.3, 0.5]),
    }
    t = Template(
        "plan",
        variables=variables,
        blobs={k: BlobRef(k, k) for k in arrays},
        factors={
            "p": FactorSpec(
                "p", "categorical", {"out": "z"}, param_blobs={"statistic": "p"}
            ),
            "a": FactorSpec(
                "a", "matrix_cat", {"in": "z", "out": "x"}, param_blobs={"matrix": "a"}
            ),
            "c": FactorSpec(
                "c", "categorical", {"out": "x"}, param_blobs={"statistic": "c"}
            ),
        },
        constraints=[
            ConstraintSpec(
                ConstraintKind.P_SUBSTITUTION, "a", (("substituted_role", "out"),)
            )
        ],
    )

    def solve(n, reserve):
        engine = Engine.from_template(copies(t, n), arrays=arrays, reserve=reserve)
        state = engine.init_state()
        result = engine.run(
            state, 50, tol=1e-6, outer_solver="trust_region", compute_root_gradient=True
        )
        chart = build_outer_chart(
            engine.arena,
            OuterArrays(state.messages, state.g_eta, state.g_lam, state.ef_eta),
        )
        return result, engine.bfe(result.state), chart

    before, _, first_chart = solve(5, True)
    with jax.no_tracing():
        after, value, next_chart = solve(6, True)
    reference, expected, _ = solve(6, False)
    assert next_chart.size == first_chart.size
    assert after.status == reference.status == before.status
    np.testing.assert_allclose(value, expected, atol=1e-6)


@pytest.mark.parametrize("x64,count", [(False, 64), (True, 5)])
def test_sparse_support_and_failure_ranks_across_capacity_buckets(x64, count):
    from cffg import FailureDiagnostic, RunStatus
    from cffg.compiler.compiled import NEG
    from test_learning_schema import _categorical

    template, arrays = _categorical()
    arrays["p"] = np.array([1.0, 0.0])
    with jax.enable_x64(x64):
        engines = [
            Engine.from_template(
                copies(template, count), arrays=arrays, reserve=r, schedule="flood"
            )
            for r in (False, True)
        ]
        energies = []
        for engine in engines:
            state = engine.init_state()
            result = engine.run(state, 8, tol=1e-6)
            assert result.status == RunStatus.CONVERGED
            energies.append(engine.bfe(result.state))
            for belief in engine.marginals(result.state).values():
                np.testing.assert_array_equal(belief, [1.0, 0.0])
            edge = engine.arena.edges["0/x"]
            slots = engine.arena.message_indices(edge.slot1, 2)
            bad = replace(state, messages=state.messages.at[slots].set(NEG))
            rejected = engine.run(bad, 8)
            assert rejected.failure == FailureDiagnostic(
                "empty_support", None, "initialization", 0
            )
        np.testing.assert_allclose(
            *energies, atol=16 * np.finfo(np.float64 if x64 else np.float32).eps
        )
