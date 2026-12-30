"""Independent Cartesian evidence and posterior oracles for compact conditionals."""

from dataclasses import replace
from itertools import product
import jax
import numpy as np
import pytest
from scipy.special import softmax

from cffg import Engine, RunStatus, compile_template
from cffg.models.factored import _Graph


def model(family, *, loopy=False, large=False, parent_count=17):
    rng = np.random.default_rng(285)
    graph = _Graph(family)
    rows = []
    if large:
        names = [f"p{i}" for i in range(parent_count)]
        specs = [("y", names, 64)]
    elif loopy:
        names = ["a", "b", "c", "d"]
        specs = [("y", names[:3], 3), ("z", ["a", "b", "d"], 3)]
    else:
        names = ["a", "b", "c", "d", "e", "f", "g"]
        specs = [("y", names[:3], 3), ("z", ["y", *names[3:]], 3)]
    cards = {n: 2 for n in names}

    def node(name, kind, edges, **params):
        graph.factor(name, kind, {role: (n, cards[n]) for role, n in edges.items()},
                     param_blobs={r: graph.blob(name + "/" + r, v) for r, v in params.items()})

    def prob(shape):
        a = rng.uniform(.4, 1., size=shape)
        return a / a.sum(axis=0)

    unary = {}
    for n in names:
        unary[n] = prob(2)
        node("prior_" + n, "categorical", {"out": n}, statistic=unary[n])
    for n, parents, c in specs:
        cards[n] = c
        edges = {"out": n, **{f"x{i}": p for i, p in enumerate(parents)}}
        k = sum(cards[p] for p in parents)
        params = (dict(leak=prob(c), causes=prob((c, k))) if family == "noisy_max"
                  else dict(bias=rng.normal(0, .35, c), weights=rng.normal(0, .6, (c, k))))
        if loopy and family == "noisy_max":
            params["leak"] = np.array([.97, .025, .005])
            quiet, active = [.98, .015, .005], [.05, .32, .63]
            params["causes"] = np.array([quiet, active, quiet, active, quiet, [.75, .15, .1]]).T
        node(n + "_factor", family, edges, **params)
        rows.append((n, parents, params))
    targets = ["y", "z"] if loopy else [specs[-1][0]]
    for n in targets:
        unary[n] = (np.array([.02, .2, .78]) if loopy and family == "noisy_max" else prob(cards[n]))
        node("evidence_" + n, "categorical", {"out": n}, statistic=unary[n])
    template, _ = graph.materialize()
    return template, graph.arrays, (cards, rows, unary)


def enumerate_graph(spec, *, surrogate=False):
    cards, rows, unary = spec
    potentials = []
    for n, parents, p in rows:
        sizes = tuple(cards[name] for name in parents)
        offsets = np.r_[0, np.cumsum(sizes)[:-1]]
        table = np.zeros((cards[n], *sizes))
        for indices in np.ndindex(*sizes):
            select = offsets + indices
            if "leak" in p:
                cdf = np.cumsum(p["leak"]) * np.cumsum(p["causes"][:, select], axis=0).prod(axis=1)
                mass = np.diff(np.r_[0., cdf])
            elif surrogate:
                terms = softmax(p["bias"][:, None] + len(parents) * p["weights"][:, select], axis=0)
                mass = terms.prod(axis=1) ** (1. / len(parents))
            else:
                mass = softmax(p["bias"] + p["weights"][:, select].sum(axis=1))
            table[(slice(None), *indices)] = mass
        potentials.append((n, parents, table))
    marginal = {n: np.zeros(c) for n, c in cards.items()}
    evidence = 0.
    for values in product(*(range(c) for c in cards.values())):
        assignment = dict(zip(cards, values, strict=True))
        weight = np.prod([d[assignment[n]] for n, d in unary.items()])
        for n, parents, table in potentials:
            weight *= table[(assignment[n], *(assignment[p] for p in parents))]
        evidence += weight
        for n, i in assignment.items():
            marginal[n][i] += weight
    return -np.log(evidence), {n: v / evidence for n, v in marginal.items()}


@pytest.mark.parametrize("family", ["noisy_max", "additive_logit"])
@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize("loopy", [False, True])
def test_tree_and_loopy_evidence(family, x64, loopy):
    t, a, spec = model(family, loopy=loopy)
    physical_fe, physical_q = enumerate_graph(spec)
    approx_fe, approx_q = enumerate_graph(spec, surrogate=True)
    with jax.enable_x64(x64):
        e = Engine(compile_template(t, arrays=a))
        tol = 128 * np.finfo(np.float64 if x64 else np.float32).eps
        root = e.run(e.init_state(), 240, tol=tol)
        assert root.status is RunStatus.CONVERGED
        energy = e.bfe(root.state)
        q = e.marginals(root.state)
        qerr = max(np.max(abs(q[name] - physical_q[name.split("/")[0]])) for name in q)
        if loopy:
            assert np.isfinite(energy) and qerr < .35
        elif family == "additive_logit":
            assert e.schedule.kind == "mixed"
            old_err = max(np.max(abs(approx_q[n] - v)) for n, v in physical_q.items())
            assert qerr < .01 < old_err and physical_fe <= energy < approx_fe
            ledger = e.fe_breakdown(root.state)
            assert sum(r.total for r in ledger.entries) == pytest.approx(energy, abs=10*tol)
            assert {r.owner_name for r in ledger.entries if r.bound_direction} == {"y_factor", "z_factor"}
            for name, joint in e.node_beliefs(root.state).items():
                for axis, variable in enumerate(t.factors[name].edges.values()):
                    other = tuple(i for i in range(joint.ndim) if i != axis)
                    np.testing.assert_allclose(joint.sum(axis=other), q[variable], atol=10*tol, rtol=0)
        else:
            assert energy == pytest.approx(approx_fe, abs=10 * tol)
            for n, v in q.items():
                np.testing.assert_allclose(v, approx_q[n], atol=10*tol, rtol=0)
            assert energy + 10 * tol >= physical_fe
        print(f"{family} loopy={loopy} FE={energy:.8f} physical={physical_fe:.8f} max_error={qerr:.8f}")


@pytest.mark.parametrize("family", ["noisy_max", "additive_logit"])
@pytest.mark.parametrize("x64", [False, True])
def test_assignment_matches_joint_readout_with_live_parent_columns(family, x64):
    from cffg.kernels.runtime import discrete_potential, parameters
    from cffg.vm.params import set_params

    with jax.enable_x64(x64):
        for loopy in (False, True):
            t, arrays, _ = model(family, loopy=loopy)
            engine = Engine(compile_template(t, arrays=arrays))
            state = engine.init_state()
            role = "causes" if family == "noisy_max" else "weights"
            update = {"y_factor": {role: arrays["y_factor/" + role][::-1].copy()}}
            updated = replace(state, params=set_params(engine, state.params, update))
            groups = [g for g in engine.arena.groups if g.type == family]

            @jax.jit
            def joint_tables(params):
                return [discrete_potential(g, parameters(g, params)) for g in groups]

            labels = {edge: int(edge in ("c", "e", "g")) for edge in t.variables}
            for current in (state, updated):
                tables = jax.device_get(joint_tables(current.params))
                for y in range(3):
                    labels.update(y=y, z=2-y)
                    score = engine.score_assignment(current, labels)
                    for group, table in zip(groups, tables, strict=True):
                        for i, name in enumerate(group.members):
                            values = tuple(labels[t.factors[name].edges[r]] for r in group.roles)
                            assert score.factor_energies[name] == pytest.approx(-table[(i, *values)], rel=2e-6)


@pytest.mark.parametrize("family,n", [("noisy_max", 17), ("additive_logit", 33)])
def test_wide_assignment_never_requests_joint_table(family, n):
    from scipy.special import log_softmax

    def forbidden(*args):
        pytest.fail("one assignment must not request a joint table")

    with jax.enable_x64(False):
        t, arrays, (_, rows, _) = model(family, large=True, parent_count=n)
        arena = compile_template(t, arrays=arrays)
        groups = []
        for group in arena.groups:
            if group.type == family:
                binding = replace(group.kernel.binding, potential=forbidden)
                group = replace(group, kernel=replace(group.kernel, binding=binding))
            groups.append(group)
        engine = Engine(replace(arena, groups=tuple(groups)))
        labels = {f"p{i}": i % 2 for i in range(n)}
        labels["y"] = 47
        params = rows[0][2]
        columns = 2 * np.arange(n) + np.arange(n) % 2
        if family == "noisy_max":
            cdf = params["leak"].cumsum() * params["causes"][:, columns].cumsum(axis=0).prod(axis=1)
            expected = -np.log(cdf[47] - cdf[46])
        else:
            logits = params["bias"] + params["weights"][:, columns].sum(axis=1)
            expected = -log_softmax(logits)[47]
        score = engine.score_assignment(engine.init_state(), labels)
        assert score.factor_energies["y_factor"] == pytest.approx(expected, rel=2e-6)
        assert np.isfinite(score.energy)


@pytest.mark.parametrize("family", ["noisy_max", "additive_logit"])
@pytest.mark.slow
def test_seventeen_binary_parents_and_sixty_four_output_values(family):
    t, a, _ = model(family, large=True)
    with jax.enable_x64(False):
        engine = Engine(compile_template(t, arrays=a))
        result = engine.run(engine.init_state(), 50, tol=1e-5)
        assert result.status is RunStatus.CONVERGED
        assert np.isfinite(engine.bfe(result.state))
        assert np.max([v.size for v in result.state.params.values()]) <= 64 * 34
        np.testing.assert_allclose(engine.marginals(result.state)["y"].sum(), 1., atol=1e-5)


@pytest.mark.parametrize("schedule", ["auto", "flood"])
def test_zero_causes_and_leak_preserve_impossible_outcomes(schedule):
    t, a, _ = model("noisy_max")
    for k, value in a.items():
        if k.endswith(("/causes", "/leak")):
            value.fill(0)
            value[0] = 1
        elif k.startswith("prior_"):
            value.fill(1 / len(value))
    state_engine = Engine(compile_template(t, arrays=a), schedule=schedule)
    result = state_engine.run(state_engine.init_state(), 80, tol=1e-8)
    assert result.status is RunStatus.CONVERGED
    np.testing.assert_array_equal(state_engine.marginals(result.state)["z"], [1, 0, 0])
    np.testing.assert_allclose(state_engine.marginals(result.state)["a"], [.5, .5])

    labels = dict.fromkeys(t.variables, 0)
    assert np.isfinite(state_engine.score_assignment(result.state, labels).energy)
    labels["z"] = 2
    score = state_engine.score_assignment(result.state, labels)
    assert score.energy == np.inf and score.rejected_factors == ("z_factor",)

    a["evidence_z/statistic"][:] = [0, 0, 1]
    engine = Engine(compile_template(t, arrays=a), schedule=schedule)
    impossible = engine.run(engine.init_state(), 80, tol=1e-8)
    assert impossible.status is RunStatus.INFEASIBLE


@pytest.mark.parametrize("family", ["noisy_max", "additive_logit"])
def test_runtime_nonfinite_parameters_diverge(family):
    from dataclasses import replace
    t, a, _ = model(family)
    engine = Engine(compile_template(t, arrays=a))
    state = engine.init_state()
    group = next(g for g in engine.arena.groups if g.type == family)
    key = dict(group.parameter_paths)["leak" if family == "noisy_max" else "bias"]
    params = dict(state.params)
    params[key] = params[key].at[0, 0].set(float("nan"))
    assert engine.run(replace(state, params=params), 80, tol=1e-8).status is RunStatus.DIVERGED


@pytest.mark.parametrize("family", ["noisy_max", "additive_logit"])
def test_parent_edit_bundle_and_plate(family, tmp_path):
    from dataclasses import replace
    from cffg.vm.bundle import save_bundle, load_bundle
    from cffg.core.ir import FactorSpec, VariableSpec, Template, PlateSpec
    from cffg.core.edits import AddVariable, AddFactor, ReplaceFactor, action_to_dict, apply_edits
    from cffg.core.serialize import from_json, to_json
    from cffg.studio.editing import apply_commands
    from cffg.studio.models import Document
    t, a, _ = model(family)
    source = from_json(to_json(t))
    f = t.factors["y_factor"]
    addition = [
        AddVariable(VariableSpec("another", 2)),
        AddFactor(FactorSpec("new_prior", "categorical", {"out": "another"},
                             param_blobs={"statistic": "prior_a/statistic"})),
        ReplaceFactor(replace(f, edges={**f.edges, "x3": "another"})),
    ]
    edited = apply_edits(source, addition)
    blob = f.param_blobs["causes" if family == "noisy_max" else "weights"]
    columns = np.concatenate((a[blob], a[blob][:, :2]), axis=-1)
    document = Document(t, a.copy())
    commands = [action_to_dict(item) for item in addition]
    commands.append(dict(action="set_array", name=blob, values=columns.tolist()))
    apply_commands(document, commands, "test", "base")
    assert to_json(document.template) == to_json(edited)
    np.testing.assert_array_equal(document.arrays[blob], columns)
    copies = Template("replicas", plates={"agent": PlateSpec(edited, (2,))})
    path = tmp_path / "parents.cffgz"
    save_bundle(path, copies, document.arrays)
    loaded = load_bundle(path)
    singleton = Engine(compile_template(edited, arrays=document.arrays))
    repeated = Engine(compile_template(loaded.template, arrays=loaded.arrays))
    one = singleton.run(singleton.init_state(), 80, tol=1e-8)
    two = repeated.run(repeated.init_state(), 80, tol=1e-8)
    assert one.status is two.status is RunStatus.CONVERGED
    assert repeated.bfe(two.state) == pytest.approx(2 * singleton.bfe(one.state))


@pytest.mark.parametrize("family", ["noisy_max", "additive_logit"])
def test_batched_loopy_updates_match_member_specific_priors(family):
    from cffg.agents.colony import Colony
    t, a, _ = model(family, loopy=True)
    colony = Colony(schedule="flood")
    expected = {}
    for prior in ([.9, .1], [.18, .82]):
        values = {**a, "prior_a/statistic": np.array(prior)}
        member = colony.spawn(t, values)
        engine = colony.engines[colony.instances[member].key]
        expected[member] = engine.run(colony.instances[member].state, 80, tol=1e-8)
    batched = colony.run(80, tol=1e-8)
    for member, result in batched.items():
        assert result.status is expected[member].status is RunStatus.CONVERGED
        np.testing.assert_allclose(result.state.messages, expected[member].state.messages,
                                   atol=1e-8, rtol=0)
