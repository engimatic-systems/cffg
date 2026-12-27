"""Executable reuse must preserve the addresses and parameters of the second graph."""

import jax
import numpy as np
import pytest

from cffg import Engine, compile_template
from cffg.core.ir import BlobRef, FactorSpec, Template, VariableSpec


def chain(links, prior):
    variables = {str(i): VariableSpec(str(i), 2) for i in range(5)}
    factors = {}
    arrays = {"left": np.array(prior), "right": np.array([0.55, 0.45])}
    for name, edge in (("left", "0"), ("right", "4")):
        factors[name] = FactorSpec(
            name, "categorical", {"out": edge}, param_blobs={"statistic": name}
        )
    for i, (source, target) in enumerate(links):
        name = f"matrix{i}"
        factors[name] = FactorSpec(
            name,
            "matrix_cat",
            {"in": str(source), "out": str(target)},
            param_blobs={"matrix": name},
        )
        arrays[name] = np.array([[0.85 - 0.15 * i, 0.15], [0.15 + 0.15 * i, 0.85]])
    template = Template(
        "rewired",
        variables=variables,
        factors=factors,
        blobs={k: BlobRef(k, k) for k in arrays},
    )
    return compile_template(template, arrays=arrays)


def relabel_wires(template):
    from dataclasses import replace

    # Reverse the lexical order of the variable names (and hence physical
    # slots), preserving domains, factor dispatch and the schedule pattern.
    names = {
        old: f"wire_{i:02}"
        for i, old in enumerate(sorted(template.variables, reverse=True))
    }
    return replace(
        template,
        variables={
            names[k]: replace(v, name=names[k]) for k, v in template.variables.items()
        },
        factors={
            k: replace(f, edges={r: names[e] for r, e in f.edges.items()})
            for k, f in template.factors.items()
        },
        ports={
            k: replace(p, variable=names[p.variable]) for k, p in template.ports.items()
        },
    )


_PATH = ((0, 1), (1, 2), (2, 3), (3, 4))
_REORDERED = ((2, 3), (0, 1), (3, 4), (1, 2))
_CYCLE = ((0, 4), (1, 2), (2, 3), (3, 1))


@pytest.mark.parametrize("schedule,links", [("auto", _REORDERED), ("flood", _CYCLE)])
def test_rewire_reuses_run_and_energy(schedule, links):
    def model(wiring, prior):
        engine = Engine(chain(wiring, prior), schedule=schedule)
        return engine, engine.init_state()

    first, state = model(_PATH, [0.55, 0.45])
    warm = first.run(state, 8)
    first.bfe(warm.state)
    with jax.no_tracing():
        second, other = model(links, [0.2, 0.8])
        result = second.run(other, 8)
        energy = second.bfe(result.state)
    assert np.isfinite(energy)
    assert not np.allclose(warm.state.messages, result.state.messages)
    reference = Engine(second.arena, schedule="flood")
    ref = reference.run(other, 64)
    np.testing.assert_allclose(energy, reference.bfe(ref.state), rtol=1e-6, atol=1e-6)


def test_bfe_reuses_tree_executable_on_cycle():
    tree = Engine(chain(_PATH, [0.6, 0.4]))
    cyclic = Engine(chain(_CYCLE, [0.3, 0.7]))
    assert (tree.schedule.kind, cyclic.schedule.kind) == ("two_pass", "colored")
    initial = tree.init_state()
    tree.bfe(initial)
    tree.run(initial, 8, schedule="flood")
    state = cyclic.init_state()
    with jax.no_tracing():
        assert np.isfinite(cyclic.bfe(state))
        result = cyclic.run(state, 8, schedule="flood")
        assert np.isfinite(cyclic.bfe(result.state))


@pytest.mark.parametrize(
    "family",
    [
        "noisy_max",
        "additive_logit",
        "gaussian_affine",
        "gaussian_affine_mixture",
        "hybrid_gfe",
        "gamma_poisson",
    ],
)
def test_registered_kernels_reuse_dynamic_addresses(family):
    from test_hybrid_gfe import _prior_template
    from test_multiparent_discrete import model
    from test_multiparent_gaussian import gaussian_tree, hybrid_case

    if family == "gaussian_affine":
        template, arrays = gaussian_tree()
    elif family == "gaussian_affine_mixture":
        template, arrays = hybrid_case()
    elif family == "gamma_poisson":
        from test_ef_engine import gamma_poisson

        template, arrays = gamma_poisson()
    elif family == "hybrid_gfe":
        template, arrays = _prior_template()
    else:
        template, arrays, _ = model(family)

    def solve(t, data):
        engine = Engine(compile_template(t, arrays=data))
        state = engine.init_state()
        if family == "gaussian_affine":
            state = engine.bind_data(state, {"data": [1.0, -0.3]})
        if family == "gamma_poisson":
            state = engine.bind_data(state, {k: i + 1 for i, k in enumerate(t.ports)})
        result = engine.run(state, 100, tol=1e-6)
        return result, engine.bfe(result.state)

    warm, energy = solve(template, arrays)
    other = relabel_wires(template)
    with jax.no_tracing():
        result, changed = solve(other, arrays)
    assert result.status == warm.status
    assert result.iterations == warm.iterations
    np.testing.assert_allclose(changed, energy, rtol=2e-5, atol=2e-5)


def test_colony_rewire_batches_only_state():
    from test_multiparent_discrete import model

    from cffg.agents.colony import Colony

    def solve(template, params):
        colony = Colony(schedule="flood")
        for contrast in (0.25, 0.75):
            learned = {
                **params,
                "prior_a/statistic": np.array([contrast, 1 - contrast]),
            }
            colony.spawn(template, learned)
        return colony.run(5)

    original, params, _ = model("additive_logit", loopy=True)
    warm = solve(original, params)
    with jax.no_tracing():
        result = solve(relabel_wires(original), params)
    for i in warm:
        np.testing.assert_allclose(warm[i].free_energies, result[i].free_energies)
    assert not np.allclose(result[0].free_energies, result[1].free_energies)


def test_hmm_scan_reuses_executable_after_equality_roles_change():
    from dataclasses import replace

    from test_hmm_scan import fixture

    def solve(t):
        engine = Engine.from_template(t, arrays=arrays)
        state = engine.init_state()
        result = engine.run(state, 1)
        return engine.bfe(result.require_converged())

    template, arrays = fixture(5, 2)
    expected = solve(template)
    for names in (("eq3",), tuple(n for n in template.factors if n.startswith("eq"))):
        factors = dict(template.factors)
        for name in names:
            g = factors[name]
            factors[name] = replace(
                g, edges={**g.edges, "b": g.edges["c"], "c": g.edges["b"]}
            )
        with jax.no_tracing():
            np.testing.assert_allclose(
                solve(replace(template, factors=factors)), expected, atol=1e-11
            )
