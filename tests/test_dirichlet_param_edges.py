"""In-graph Dirichlet parameter edges (cff-fr5c / DERIVATIONS D6a)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.special import gammaln

from cffg.vm.bundle import load_bundle, save_bundle
from cffg.compiler import CompileError, compile_template
from cffg.core import (
    BlobRef,
    ConstraintKind,
    ConstraintSpec,
    FactorSpec,
    PortRole,
    PortSpec,
    Template,
    VariableSpec,
)
from cffg.core.serialize import from_json, structure_hash, to_json
from cffg.vm.engine import Engine, RunStatus, _disc_both
from cffg.vm.learn import Dirichlet
from cffg.kernels.rules import dirichlet_vmp_energy_parts


FAMILY = Dirichlet()


def _parameter_role(ftype):
    return {
        "categorical": "statistic",
        "matrix_cat": "matrix",
        "transition_mixture": "matrices",
    }[ftype]


def _shape(ftype, cards):
    if ftype == "categorical":
        return (cards[0],)
    if ftype == "matrix_cat":
        return cards
    ko, ki, ku = cards
    return (ku, ko, ki)


def _make_template(ftype, cards, *, latent_parents=False, constrained=True):
    roles = {
        "categorical": ("out",),
        "matrix_cat": ("out", "in"),
        "transition_mixture": ("out", "in", "selector"),
    }[ftype]
    variables = {
        role: VariableSpec(role, card) for role, card in zip(roles, cards)
    }
    shape = _shape(ftype, cards)
    variables["theta"] = VariableSpec("theta", int(np.prod(shape)))

    factors = {
        "theta_prior": FactorSpec(
            "theta_prior",
            "dirichlet",
            edges={"out": "theta"},
            param_blobs={"counts": "alpha0"},
        ),
        "lik": FactorSpec(
            "lik",
            ftype,
            edges={role: role for role in roles},
            param_edges={_parameter_role(ftype): "theta"},
        ),
    }
    ports = {}
    blobs = {"alpha0": BlobRef("alpha0", "alpha0.npy")}
    if latent_parents:
        # The output remains observed. Every other role gets a fixed
        # categorical prior, making its mean-field marginal nontrivial.
        ports["out"] = PortSpec("out", "out", PortRole.DATA)
        for role, card in zip(roles[1:], cards[1:]):
            blob = f"d_{role}"
            factor = f"prior_{role}"
            factors[factor] = FactorSpec(
                factor,
                "categorical",
                edges={"out": role},
                param_blobs={"statistic": blob},
            )
            blobs[blob] = BlobRef(blob, f"{blob}.npy")
    else:
        ports = {
            role: PortSpec(role, role, PortRole.DATA) for role in roles
        }
    constraints = (
        [ConstraintSpec(ConstraintKind.MEAN_FIELD, "lik")]
        if constrained
        else []
    )
    return Template(
        f"dir-{ftype}",
        variables=variables,
        factors=factors,
        constraints=constraints,
        ports=ports,
        blobs=blobs,
    )


def _log_beta(alpha, axis):
    alpha = jnp.asarray(alpha)
    return jnp.sum(gammaln(alpha), axis=axis) - gammaln(
        jnp.sum(alpha, axis=axis)
    )


def test_categorical_parameter_edge_observation_is_exact_conjugacy():
    alpha0 = np.array([0.3, 1.2, 2.5])
    template = _make_template("categorical", (3,))
    engine = Engine(compile_template(template, arrays={"alpha0": alpha0}))
    state = engine.bind_data(engine.init_state(), {"out": 1})
    result = engine.run(state, 20, tol=1e-12)
    assert result.status is RunStatus.CONVERGED

    posterior = engine.dirichlet_marginals(result.state)["theta"]
    np.testing.assert_array_equal(posterior.alpha, alpha0 + [0.0, 1.0, 0.0])
    assert posterior.proper
    np.testing.assert_allclose(
        engine.bfe(result.state),
        _log_beta(alpha0, 0) - _log_beta(posterior.alpha, 0),
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("ftype", "cards", "observed", "parent_priors"),
    [
        (
            "matrix_cat",
            (3, 2),
            2,
            {"d_in": np.array([0.65, 0.35])},
        ),
        (
            "transition_mixture",
            (3, 2, 2),
            1,
            {
                "d_in": np.array([0.7, 0.3]),
                "d_selector": np.array([0.25, 0.75]),
            },
        ),
    ],
)
def test_in_graph_posterior_matches_learnables_fold_and_direct_vfe(
    ftype, cards, observed, parent_priors
):
    shape = _shape(ftype, cards)
    alpha0 = np.linspace(0.25, 1.75, np.prod(shape)).reshape(shape)
    arrays = {"alpha0": alpha0, **parent_priors}
    template = _make_template(ftype, cards, latent_parents=True)
    engine = Engine(compile_template(template, arrays=arrays))
    state = engine.bind_data(engine.init_state(), {"out": observed})
    result = engine.run(state, 200, tol=1e-11, damp=0.25)
    assert result.status is RunStatus.CONVERGED, (
        result.status,
        result.residual,
    )
    state = result.state

    node_belief = engine.node_beliefs(state)["lik"]
    stats = FAMILY.stats(ftype, node_belief)
    folded = FAMILY.fold({"alpha": alpha0}, stats)["alpha"]
    posterior = engine.dirichlet_marginals(state)["theta"]
    np.testing.assert_allclose(posterior.alpha, folded, atol=2e-10)

    structural = engine.marginals(state)
    direct = _log_beta(alpha0, 1 if ftype == "transition_mixture" else 0)
    direct = jnp.sum(
        direct
        - _log_beta(
            posterior.alpha, 1 if ftype == "transition_mixture" else 0
        )
    )
    for role, prior in parent_priors.items():
        variable = role.removeprefix("d_")
        q = jnp.asarray(structural[variable])
        direct = direct + jnp.sum(
            jnp.where(q > 0, q * (jnp.log(q) - jnp.log(prior)), 0.0)
        )
    np.testing.assert_allclose(engine.bfe(state), direct, atol=2e-9)

    # Literal node terms plus the parameter-edge correction equal the stable
    # combined ledger used by Engine.bfe.
    group = engine.arena.dirichlet_groups[0]
    inc2 = _disc_both(engine.arena, state.messages, group.gather_both, group.cards)
    parts = dirichlet_vmp_energy_parts(
        ftype,
        inc2,
        jnp.asarray(posterior.alpha)[None, ...],
        jnp.asarray(alpha0)[None, ...],
        cards,
    )
    local_from_parts = sum(float(jnp.sum(part)) for part in parts)
    local_direct = float(
        sum(
            jnp.sum(jnp.where(q > 0, q * jnp.log(q), 0.0))
            for role in ("out", *tuple(r.removeprefix("d_") for r in parent_priors))
            for q in [jnp.asarray(structural[role])]
        )
        + jnp.sum(
            _log_beta(alpha0, 1 if ftype == "transition_mixture" else 0)
            - _log_beta(
                posterior.alpha,
                1 if ftype == "transition_mixture" else 0,
            )
        )
    )
    assert local_from_parts == pytest.approx(local_direct, abs=2e-9)


def test_unconstrained_nonclosed_use_and_bad_priors_fail_loudly():
    alpha0 = np.ones((3, 2))
    unconstrained = _make_template("matrix_cat", (3, 2), constrained=False)
    with pytest.raises(CompileError, match="not Dirichlet-closed"):
        compile_template(unconstrained, arrays={"alpha0": alpha0})

    wrong_facing = _make_template("matrix_cat", (3, 2))
    wrong_facing.factors["theta_prior"] = FactorSpec(
        "theta_prior",
        "categorical",
        edges={"out": "theta"},
        param_blobs={"statistic": "alpha0"},
    )
    with pytest.raises(CompileError, match="must face a dirichlet prior"):
        compile_template(wrong_facing, arrays={"alpha0": np.ones(6) / 6})

    template = _make_template("matrix_cat", (3, 2))
    for bad in (
        np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 1.0]]),
        np.array([[np.nan, 1.0], [1.0, 1.0], [1.0, 1.0]]),
    ):
        with pytest.raises(CompileError, match="finite and > 0"):
            compile_template(template, arrays={"alpha0": bad})
    with pytest.raises(CompileError, match="concentration shape"):
        compile_template(template, arrays={"alpha0": np.ones(6)})


def test_parameter_edges_and_constraints_round_trip_json_and_bundle(tmp_path):
    template = _make_template("matrix_cat", (3, 2), latent_parents=True)
    arrays = {
        "alpha0": np.arange(1, 7, dtype=float).reshape(3, 2),
        "d_in": np.array([0.4, 0.6]),
    }
    restored = from_json(to_json(template))
    assert restored.factors["lik"].param_edges == {"matrix": "theta"}
    assert restored.constraints == template.constraints
    assert structure_hash(restored) == structure_hash(template)

    path = tmp_path / "dirichlet.cffgz"
    save_bundle(path, template, arrays)
    bundled, bundled_arrays, manifest = load_bundle(path)
    assert bundled.factors["lik"].param_edges == {"matrix": "theta"}
    assert bundled.constraints == template.constraints
    assert manifest["structure_hash"] == structure_hash(bundled)

    before = Engine(compile_template(template, arrays=arrays))
    after = Engine(compile_template(bundled, arrays=bundled_arrays))
    for engine in (before, after):
        state = engine.bind_data(engine.init_state(), {"out": 2})
        state = engine.run(state, 100, tol=1e-11).require_converged()
        np.testing.assert_allclose(
            engine.dirichlet_marginals(state)["theta"].alpha,
            before.dirichlet_marginals(
                before.run(
                    before.bind_data(before.init_state(), {"out": 2}),
                    100,
                    tol=1e-11,
                ).require_converged()
            )["theta"].alpha,
            atol=1e-10,
        )


def test_float32_sparse_zero_support_and_uncomfortable_scale():
    cards = (64, 48, 20)
    shape = _shape("transition_mixture", cards)
    template = _make_template("transition_mixture", cards)
    alpha0 = np.full(shape, 1e-3, dtype=np.float32)
    alpha0[:, 0, :] = 2.0

    with jax.enable_x64(False):
        engine = Engine(
            compile_template(template, arrays={"alpha0": alpha0}),
            schedule="flood",
        )
        state = engine.bind_data(
            engine.init_state(), {"out": 17, "in": 31, "selector": 7}
        )
        result = engine.run(state, 20, tol=1e-5)
        assert result.status is RunStatus.CONVERGED, (
            result.status,
            result.residual,
        )
        posterior = engine.dirichlet_marginals(result.state)["theta"]
        assert posterior.alpha.dtype == np.float32
        assert posterior.expected_log.dtype == np.float32
        assert np.all(np.isfinite(posterior.expected_log))
        expected = alpha0.copy()
        expected[7, 17, 31] += 1.0
        np.testing.assert_array_equal(posterior.alpha, expected)
        # Every impossible structural assignment contributes exact zero.
        np.testing.assert_array_equal(
            posterior.alpha - alpha0,
            np.eye(1, np.prod(shape), 7 * 64 * 48 + 17 * 48 + 31)
            .reshape(shape)
            .astype(np.float32),
        )
        assert np.isfinite(engine.bfe(result.state))


def _tie(model, readers, shape):
    from dataclasses import replace
    from cffg.core.equality_tree import plan_equality_tree

    model.blobs["alpha0"] = BlobRef("alpha0", "alpha0.npy")
    model.factors["theta_prior"] = FactorSpec(
        "theta_prior", "dirichlet", edges={"out": "theta"}, param_blobs={"counts": "alpha0"}
    )
    carrier = VariableSpec("theta", int(np.prod(shape)))
    model.variables["theta"] = carrier
    leaves = [f"leaf{i}" for i in range(len(readers))]
    tree = plan_equality_tree("theta", leaves, "tie")
    tree.install(model.variables, model.factors, carrier)
    for name, var in zip(readers, leaves, strict=True):
        factor = model.factors[name]
        model.variables[var] = replace(carrier, name=var)
        model.factors[name] = replace(
            factor, param_blobs={}, param_edges={_parameter_role(factor.type): var}
        )
        model.constraints.append(ConstraintSpec(ConstraintKind.MEAN_FIELD, name))
    return model


def _tied_categorical(n, card):
    template = Template("replicates")
    for i in range(n):
        key = f"x{i}"
        template.variables[key] = VariableSpec(key, card)
        template.ports[key] = PortSpec(key, key, PortRole.DATA)
        template.factors[key] = FactorSpec(key, "categorical", edges={"out": key})
    return _tie(template, list(template.factors), (card,))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_shared_parameter_many_readers_and_colony(dtype):
    from cffg.agents.colony import Colony

    with jax.enable_x64(dtype is np.float64):
        template = _tied_categorical(32, 30)
        colony = Colony()
        expected = []
        for lane in range(2):
            alpha0 = np.full(30, 1e-10, dtype=dtype)
            alpha0[0] = 1 + lane
            observations = {f"x{i}": (i + lane) % 7 for i in range(32)}
            colony.spawn(template, {"alpha0": alpha0}, observations=observations)
            expected.append(alpha0 + np.bincount(list(observations.values()), minlength=30).astype(dtype))
        engine, = colony.engines.values()
        group, = engine.arena.dirichlet_groups
        assert engine.arena.log_params[group.name + ":alpha0"].shape == (1, 30)
        runs = colony.run(20, tol=64 * np.finfo(dtype).eps)
        for run, counts in zip(runs.values(), expected, strict=True):
            state = run.require_converged()
            marginals = engine.dirichlet_marginals(state)
            assert len(marginals) == 63
            for posterior in marginals.values():
                np.testing.assert_array_equal(posterior.alpha, counts)
            assert np.isfinite(engine.bfe(state))


def _tied_sequence(kind):
    from cffg.core.compose import compose, unroll
    from cffg.models.rollout import build_rollout
    from conftest import make_hmm_slice
    from test_compose import make_state_prior
    from test_engine_hmm import B, D

    if kind == "matrix_cat":
        rolled = unroll(make_hmm_slice(), 4, {"tail": "head"})
        model = compose(make_state_prior(), rolled, {"attach": "t0/head"},
                        name="hmm", scope_a="prior", scope_b="chain")
        readers = [f"chain/t{i}/obs" for i in range(4)]
        arrays = {"prior/d": D, **{f"chain/t{i}/B": B for i in range(4)}}
        data = {f"chain/t{i}/sense": i % 2 for i in range(4)}
        shape = (2, 3)
    else:
        model, arrays = build_rollout(
            "controlled", steps=4, past=4, d=D, A=np.array([[.2, .5, .8], [.8, .5, .2]]),
            c=np.array([.5, .5]), e=np.array([.4, .6]), Bs=np.stack([B, B]), gfe=False,
        )
        readers = [f"tm{i}" for i in range(1, 5)]
        data = {f"{key}{i}": i % 2 for i in range(1, 5) for key in ("obs", "act")}
        shape = (2, 3, 3)
    arrays["alpha0"] = np.linspace(2, 4, np.prod(shape)).reshape(shape)
    return _tie(model, readers, shape), arrays, data


def _check_literal_tree_ledger(engine, state, alpha0):
    from scipy.special import digamma, gammaln, xlogy

    # Evaluate every node and internal edge separately, without the reduced formula.
    group, = engine.arena.dirichlet_groups
    pool, = engine.arena.dirichlet_ties
    marginals = engine.dirichlet_marginals(state)
    alpha = marginals["theta"].alpha
    for edge in pool.parameter_edges:
        np.testing.assert_array_equal(marginals[edge].alpha, alpha)
    axis = group.output_axis
    elog = digamma(alpha) - digamma(alpha.sum(axis=axis, keepdims=True))

    def log_density(concentration):
        log_b = gammaln(concentration).sum() - gammaln(concentration.sum(axis=axis)).sum()
        return ((concentration - 1) * elog).sum() - log_b

    neg_entropy = log_density(alpha)
    expected = neg_entropy - log_density(alpha0)
    nodes = engine.node_beliefs(state)
    folded = {"alpha": alpha0}
    for name in group.members:
        q = nodes[name]
        stats = FAMILY.stats(group.type, q)
        folded = FAMILY.fold(folded, stats)
        expected += neg_entropy + xlogy(q, q).sum() - (stats["n"] * elog).sum()
    expected += (len(group.members) - 1) * neg_entropy
    expected -= len(pool.parameter_edges) * neg_entropy
    report = engine.fe_breakdown(state)
    region = sum(e.total for e in report.entries if e.owner_kind == "dirichlet_region")
    np.testing.assert_allclose(region, expected, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(engine.bfe(state), report.total, rtol=1e-12)
    return alpha, folded["alpha"]


@pytest.mark.parametrize("kind", ["matrix_cat", "transition_mixture"])
@pytest.mark.parametrize("schedule", ["flood", "auto"])
def test_shared_hmm_and_rollout_counts_and_off_coordinate_ledger(kind, schedule):
    from cffg.vm.outer import OuterArrays, build_outer_chart
    from cffg.vm.outer_structure import OuterStructure
    from cffg.vm.runtime_types import _replace
    from cffg.viz.overlay import derive_schedule_overlay

    model, arrays, data = _tied_sequence(kind)
    engine = Engine(compile_template(model, arrays=arrays), schedule=schedule)
    state = engine.bind_data(engine.init_state(), data)
    step = engine.step(state, damp=.5)
    alpha, folded = _check_literal_tree_ledger(engine, step, arrays["alpha0"])
    assert not np.allclose(alpha, folded)
    base = OuterArrays(step.messages, step.g_eta, step.g_lam, step.ef_eta)
    chart = build_outer_chart(engine.arena, base)
    narrow = build_outer_chart(OuterStructure.from_arena(engine.arena), base)
    assert len(chart.vectors) == len(narrow.vectors) == 1
    coordinates = chart.pack(base) + .01
    trial = jax.jit(chart.unpack)(coordinates)
    np.testing.assert_allclose(chart.pack(trial), coordinates)
    np.testing.assert_allclose(narrow.unpack(coordinates).messages, trial.messages)
    _check_literal_tree_ledger(engine, _replace(step, messages=trial.messages), arrays["alpha0"])
    final = engine.run(state, 250, tol=1e-10, damp=.25).require_converged()
    posterior, folded = _check_literal_tree_ledger(engine, final, arrays["alpha0"])
    np.testing.assert_allclose(posterior, folded, rtol=1e-9, atol=1e-9)
    assert derive_schedule_overlay(model, engine).events


def test_trees_sharing_a_blob_stay_independent_through_plates_and_bundle(tmp_path):
    from cffg.core import Expose, PlateSpec, expand_plates

    model = Template("plates", plates={"p": PlateSpec(_tied_categorical(3, 4), (2,), (Expose(),))})
    alpha0 = np.array([.3, .2, 1., 2.])
    path = tmp_path / "tied.cffgz"
    save_bundle(path, model, {"alpha0": alpha0})
    restored, arrays, _ = load_bundle(path)
    data = {f"p/{i}/x{j}": i for i in range(2) for j in range(3)}
    for template, reserve in ((restored, True), (expand_plates(restored), False)):
        engine = Engine(compile_template(template, arrays=arrays, reserve=reserve))
        assert len(engine.arena.dirichlet_ties) == 2
        initial = engine.bind_data(engine.init_state(), data)
        state = engine.run(initial, 30, tol=1e-10).require_converged()
        actual = engine.dirichlet_marginals(state)
        for i in range(2):
            expected = alpha0 + 3 * np.eye(4)[i]
            np.testing.assert_array_equal(actual[f"p/{i}/theta"].alpha, expected)
        np.testing.assert_allclose(engine.bfe(state), engine.fe_breakdown(state).total)


def test_shared_tree_rejects_invalid_owners_and_unclosed_readers():
    from dataclasses import replace

    arrays = {"alpha0": np.ones(6)}
    model = _tied_categorical(2, 6)
    model.constraints.pop()
    with pytest.raises(CompileError, match="mean_field"):
        compile_template(model, arrays=arrays)

    del model.ports["x1"], model.variables["x1"]
    model.factors["x1"] = replace(model.factors["theta_prior"], name="x1", edges={"out": "leaf1"})
    with pytest.raises(CompileError, match="multiple Dirichlet priors"):
        compile_template(model, arrays=arrays)

    model.variables["loop"] = VariableSpec("loop", 6)
    model.factors["tie/eq0"] = FactorSpec(
        "tie/eq0", "equality", {"a": "theta", "b": "loop", "c": "leaf1"}
    )
    model.factors["x1"] = FactorSpec(
        "x1", "equality", {"a": "loop", "b": "leaf0", "c": "leaf1"}
    )
    with pytest.raises(CompileError, match="cycle"):
        compile_template(model, arrays=arrays)

    model = _tied_categorical(2, 6)
    model.variables["x1"] = VariableSpec("x1", 3)
    model.variables["parent"] = VariableSpec("parent", 2)
    model.ports["parent"] = PortSpec("parent", "parent", PortRole.DATA)
    model.factors["x1"] = FactorSpec(
        "x1", "matrix_cat", {"out": "x1", "in": "parent"}, param_edges={"matrix": "leaf1"}
    )
    with pytest.raises(CompileError, match="incompatible table"):
        compile_template(model, arrays=arrays)
    for invalid in (0., -1., np.inf, np.nan):
        with pytest.raises(CompileError, match="concentrations must be"):
            compile_template(_tied_categorical(4, 2), arrays={"alpha0": np.array([.2, invalid])})


def test_expanded_broadcast_bonds_one_prior_across_all_copies():
    from cffg.core import Broadcast, Expose, PlateSpec, expand_plates
    from cffg.core.compose import bond

    fragment = _make_template("categorical", (3,))
    del fragment.factors["theta_prior"], fragment.blobs["alpha0"]
    fragment.ports["parameter"] = PortSpec("parameter", "theta", PortRole.GLUE)
    model = Template(
        "replicated",
        variables={"p": VariableSpec("p", 3)},
        factors={"root": FactorSpec("root", "dirichlet", {"out": "p"}, param_blobs={"counts": "a"})},
        blobs={"a": BlobRef("a", "a.npy")},
        ports={"prior": PortSpec("prior", "p", PortRole.GLUE)},
        plates={"items": PlateSpec(fragment, (4,), (Broadcast("parameter", "hub"), Expose()))},
    )
    tied = bond(expand_plates(model), "prior", "items/hub")
    engine = Engine(compile_template(tied, arrays={"a": np.ones(3)}))
    state = engine.bind_data(engine.init_state(), {f"items/{i}/out": i % 3 for i in range(4)})
    result = engine.run(state, 10, tol=1e-10).require_converged()
    pool, = engine.arena.dirichlet_ties
    assert len(pool.parameter_edges) == 7
    for posterior in engine.dirichlet_marginals(result).values():
        np.testing.assert_array_equal(posterior.alpha, [3, 2, 2])


def test_pooling_uses_raw_rows_across_execution_groups():
    from dataclasses import replace
    from cffg.vm.execution.composites import dirichlet_statistics

    model = _tied_categorical(4, 3)
    engine = Engine(compile_template(model, arrays={"alpha0": np.ones(3)}))
    state = engine.bind_data(engine.init_state(), {f"x{i}": i % 3 for i in range(4)})
    arena = engine.arena
    group, = arena.dirichlet_groups
    pool, = arena.dirichlet_ties
    # Repartition compatible readers. Shape grouping normally puts all four together.
    groups = []
    for name, rows in (("even", [0, 2]), ("odd", [1, 3])):
        groups.append(replace(
            group, name=name, members=tuple(group.members[i] for i in rows),
            priors=group.priors[:2], prior_rows=group.prior_rows[rows],
            gather_both=group.gather_both[rows], scatter=group.scatter[rows],
            prior_scatter=group.prior_scatter[rows], count_scatter=group.count_scatter[rows],
        ))
    split = replace(pool, group_rows=(("odd", (0, 1)), ("even", (1, 0))))
    view = replace(arena, dirichlet_groups=tuple(groups), dirichlet_ties=(split,))
    owners = 0
    for _, _, counts, _, owner in dirichlet_statistics(view, state.messages):
        np.testing.assert_array_equal(counts, [[2., 1., 1.], [2., 1., 1.]])
        owners += int(owner.sum())
    assert owners == 1
