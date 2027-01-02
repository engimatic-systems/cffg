"""Exact discrete calibration, supported local Gaussian rows and lazy joint moments."""

from itertools import product
from math import fsum

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import norm

from cffg import Engine, RunStatus
from cffg.core import PortRole, PortSpec, Template, VariableSpec
from cffg.core.equality_tree import plan_equality_tree
from cffg.vm import csp, separator
from cffg.vm.runtime_types import _replace
from test_multiparent_gaussian import factor


def sensors(n, *, bridge=0, discrete=False, order=None):
    t, a = Template("common cause and leaves"), {}
    t.variables["s"] = VariableSpec("s", 2)
    factor(t, a, "prior", "categorical", {"out": "s"}, statistic=[.5, .5])
    copies = [f"{v}{i}" for i in range(n) for v in ("a", "b")]
    t.variables.update({v: VariableSpec(v, 2) for v in copies})
    plan_equality_tree("s", copies, "fan").install(t.variables, t.factors, t.variables["s"])
    for i in (range(n) if order is None else order):
        z, x, local = f"z{i}", f"x{i}", f"l{i}"
        t.variables.update({z: VariableSpec(z, dim=1), x: VariableSpec(x, dim=1),
                            local: VariableSpec(local, 2)})
        factor(t, a, f"gate{i}", "matrix_cat", {"out": local, "in": f"a{i}"},
               matrix=[[.85, .15], [.15, .85]])
        if discrete and i in (1, 2):
            fork, extra = f"use{i}", f"extra{i}"
            t.variables.update({v: VariableSpec(v, 2) for v in (fork, extra)})
            factor(t, a, f"split{i}", "equality", {"a": local, "b": fork, "c": extra})
            local = fork
        factor(t, a, f"base{i}", "gaussian_mixture", {"out": z, "selector": f"b{i}"},
               mean=[[0.], [2.]], cov=[[[.5]], [[.5]]])
        factor(t, a, f"shift{i}", "gaussian_mixture_linear",
               {"out": x, "in": z, "selector": local}, matrix=[[[1.]], [[1.]]],
               offset=[[0.], [1.]], cov=[[[.5]], [[.5]]])
        if i < n - bridge:
            t.ports[x] = PortSpec(x, x, PortRole.DATA)
    if bridge:
        t.variables["sum"] = VariableSpec("sum", dim=1)
        parents = {f"x{j}": f"x{i}" for j, i in enumerate(range(n-bridge, n))}
        factor(t, a, "bridge", "gaussian_affine", {"out": "sum", **parents},
               matrix=np.ones((1, bridge)), offset=[0.], cov=[[1.]])
        t.ports["sum"] = PortSpec("sum", "sum", PortRole.DATA)
    if discrete:
        factor(t, a, "link", "table", {"x0": "extra1", "x1": "extra2"},
               table=[[0, 0], [1, 0], [1, 1]])
        a["link/table"] = a["link/table"].astype(np.int32)
    return t, a


def _engine(n, *, reserve=False, **kwargs):
    t, a = sensors(n, **kwargs)
    return Engine.from_template(t, arrays=a, reserve=reserve)


def _data(engine, **data):
    return engine.bind_data(engine.init_state(), {p: data.get(p) for p in engine.arena.ports})


def _twin(n=2, *, bridge=False, discrete=False):
    rows = np.array(list(product(range(2), repeat=n + 1)))
    s, local = rows[:, 0], rows[:, 1:]
    prior = .5 * np.prod(np.where(local == s[:, None], .85, .15), axis=1)
    means = 2*s[:, None] + local
    if discrete:
        prior *= local[:, 2] <= local[:, 1]
    likelihood = norm.pdf(3., means[:, 0])
    if bridge:
        likelihood *= norm.pdf(1., means[:, -2:].sum(axis=1), np.sqrt(3.))
    z = prior @ likelihood
    return rows, prior * likelihood / z, -np.log(z)


def _account(result, expected, tol):
    assert result.status is RunStatus.CONVERGED, result.reason
    assert result.ledger.total == pytest.approx(expected, abs=tol)
    assert fsum(entry.total for entry in result.ledger.entries) == pytest.approx(expected, abs=tol)


@pytest.mark.parametrize("x64", [True, False])
def test_small_exhaustive_twin_signed_ledger_and_lazy_covariance(x64):
    with jax.enable_x64(x64):
        engine = _engine(2, reserve=True, order=[1, 0] if x64 else [0, 1])
        state = _data(engine, x0=[3.])
        result = engine.condition_discrete(state, budget=8)
        tol = 2e-10 if x64 else 3e-5
        rows, weights, energy = _twin()
        _account(result, energy, tol)
        assert result.cost.max_clique == 2 and result.cost.peak_cells == 4
        assert result.cost.local_solves == result.cost.flat_assignments == 8
        assert len(result.conditional_stats) == 2
        expected = weights.reshape(2, 2, 2).transpose(2, 0, 1)
        query = result.joint_query(("l1", "s", "l0"), budget=8)
        np.testing.assert_allclose(query.probabilities, expected, atol=tol)
        assert query.cost.max_clique == 3 and query.cost.local_solves == 0
        owners = [e.owner_name for e in result.ledger.entries if e.owner_kind == "factor"]
        for g in (*engine.arena.groups, *engine.arena.mix_groups):
            assert all(owners.count(f) == 1 for f in g.members)
        signs = {e.owner_kind for e in result.ledger.entries}
        assert {"negative_entropy", "separator_entropy", "factor", "edge_entropy"} <= signs
        entropy = fsum(e.total for e in result.ledger.entries
                       if e.owner_kind in {"negative_entropy", "separator_entropy"})
        assert entropy == pytest.approx(weights @ np.log(weights), abs=tol)
        # x1 and z1 share their first independent noise. The final point x0
        # is fixed in every conditional. Verify both within and between terms.
        means = np.c_[2*rows[:, 0]+rows[:, 2], 2*rows[:, 0], np.full(len(rows), 3.)]
        centered = means - weights @ means
        cov = centered.T @ (weights[:, None] * centered) + [[1., .5, 0.], [.5, .5, 0.], [0., 0., 0.]]
        joint = result.joint_query(("x1", "z1", "x0"), budget=8)
        np.testing.assert_allclose(joint.mean, weights @ means, atol=tol)
        np.testing.assert_allclose(joint.covariance, cov, atol=tol)
        np.testing.assert_array_equal(joint.covariance[-1], 0.)
        given = result.joint_query(("s", "x1", "b1"), budget=4)
        np.testing.assert_allclose(np.diag(given.probabilities), result.discrete_marginals["s"], atol=tol)
        np.testing.assert_allclose(given.mean[[0, 1], [0, 1], 0], [.15, 2.85], atol=tol)
        assert np.isnan(given.mean[1, 0, 0]) and given.log_weights[1, 0] == -np.inf


def _trace_batches(monkeypatch):
    actual, batches = separator._Batch.solve, []

    def trace(batch, state, count, assignments, tables):
        parts = set(batch.owner.values())
        batches.extend([count] * len(parts))
        assert all(len(assignments[p]) == count for p in parts)
        return actual(batch, state, count, assignments, tables)

    monkeypatch.setattr(separator._Batch, "solve", trace)
    return batches


def test_forty_local_sensors_share_one_cause_without_a_cartesian_table(monkeypatch):
    engine = _engine(40)
    cost = engine.separator_cost()
    assert cost.flat_assignments == 2**41
    assert (cost.local_solves, cost.peak_cells, cost.max_clique) == (160, 4, 2)
    assert cost.peak_bytes < 2**20
    assert cost.table_work < 20_000
    batches = _trace_batches(monkeypatch)
    state = _data(engine, x0=[3.])
    for limit in (159, separator.SeparatorBudget(160, cost.table_work, cost.peak_bytes-1),
                  separator.SeparatorBudget(160, cost.table_work-1, cost.peak_bytes)):
        bad = engine.condition_discrete(state, budget=limit)
        assert bad.status is RunStatus.BUDGET_EXHAUSTED and not batches
    result = engine.condition_discrete(state, budget=160)
    rows, weights, energy = _twin()
    _account(result, energy, 2e-10)
    assert batches == [4] * 40
    assert sum(len(t.rows) for t in result.conditional_stats) == 160
    p, remote = weights @ rows[:, [0, 2]]
    np.testing.assert_allclose([p, remote], [.969360, .828552], atol=1e-7)
    np.testing.assert_allclose(result.discrete_marginals["s"], [1-p, p], atol=1e-10)
    for i in range(1, 40):
        assert result.discrete_marginals[f"l{i}"][1] == pytest.approx(remote, abs=1e-10)
    joint = result.joint_query(("x1", "x39"), budget=8)
    between = 2.7**2 * p * (1-p)
    np.testing.assert_allclose(joint.covariance, between + np.eye(2) * 1.1275, atol=1e-10)
    assert joint.cost.peak_cells == 8
    for names, limit in ((("x1", "x39"), 7), (tuple(f"l{i}" for i in range(40)), 160)):
        refused = result.joint_query(names, budget=limit)
        assert refused.status is RunStatus.BUDGET_EXHAUSTED
        assert refused.covariance is refused.probabilities is None
    assert batches == [4] * 40
    blank = engine.condition_discrete(_data(engine), budget=160)
    np.testing.assert_allclose(blank.discrete_marginals["l39"], [.5, .5], atol=1e-10)


def test_continuous_bridge_changes_only_the_incident_scopes(monkeypatch):
    batches = _trace_batches(monkeypatch)
    wide = _engine(40, bridge=40)
    result = wide.condition_discrete(_data(wide), budget=160)
    assert result.status is RunStatus.BUDGET_EXHAUSTED and not batches
    assert "bridge" in result.reason and result.cost.local_solves == 2**41
    engine = _engine(40, bridge=2)
    state = _data(engine, x0=[3.], sum=[1.])
    result = engine.condition_discrete(state, budget=160)
    rows, weights, energy = _twin(n=3, bridge=True)
    _account(result, energy, 2e-10)
    assert (result.cost.local_solves, result.cost.max_clique) == (160, 3)
    assert sorted(batches) == [4] * 38 + [8]
    # The measured noisy sum induces a negative conditional covariance.
    means = 2 * rows[:, :1] + rows[:, 2:]
    means = means + (1 - means.sum(1, keepdims=True))/3
    centered = means - weights @ means
    expected = centered.T @ (weights[:, None] * centered) + np.eye(2) - 1/3
    joint = result.joint_query(("x38", "x39"), budget=8)
    np.testing.assert_allclose(joint.covariance, expected, atol=1e-10)


def test_discrete_bridge_replans_without_an_extra_gaussian_solve():
    engine = _engine(3, discrete=True)
    result = engine.condition_discrete(_data(engine, x0=[3.]), budget=12)
    rows, weights, energy = _twin(n=3, discrete=True)
    _account(result, energy, 2e-10)
    assert result.cost.max_clique == 3 and result.cost.local_solves == 12
    query = result.joint_query(("s", "l1", "l2"), budget=8)
    np.testing.assert_allclose(query.probabilities, weights.reshape((2,)*4).sum(axis=1), atol=1e-10)
    assert np.all(query.log_weights[:, 0, 1] == -np.inf)


@pytest.mark.parametrize("x64", [False, True])
def test_remote_observation_excludes_an_improper_branch_but_underflow_cannot(x64, monkeypatch):
    from test_hybrid_engine import _observed_mixture

    t, a = _observed_mixture(True)
    del t.factors["xprior"]
    t.ports["free"] = PortSpec("free", "x", PortRole.GLUE)
    a["A"][:, 0, 0] = [1., 0.]
    t.variables.update({v: VariableSpec(v, 2) for v in ["gate", "copy", "link", "seen"]})
    t.factors["mix"].edges["selector"] = "gate"
    factor(t, a, "split", "equality", {"a": "s", "b": "gate", "c": "copy"})
    factor(t, a, "transmit", "matrix_cat", {"in": "copy", "out": "link"}, matrix=np.eye(2))
    factor(t, a, "invert", "exactly_k", {"x0": "link", "x1": "seen"}, k=1)
    a["invert/k"] = np.array(1)
    t.ports["observed"] = PortSpec("observed", "seen", PortRole.DATA)
    batches = _trace_batches(monkeypatch)
    with jax.enable_x64(x64):
        engine = Engine.from_template(t, arrays=a)
        initial = engine.init_state()
        data = engine.bind_data(initial, {"observed": 1, "yout": [.75]})
        conflict = csp.clamp_edge(engine, data, "s", 1)
        empty = engine.condition_discrete(conflict, budget=4)
        assert empty.status is RunStatus.INFEASIBLE and empty.free_energy == np.inf and not batches
        result = engine.condition_discrete(data, budget=4)
        _account(result, np.log(2.), 2e-6)
        np.testing.assert_array_equal(result.discrete_marginals["gate"], [1., 0.])
        assert batches == [1]
        # An excluded label 1 becomes possible when the distant reading is missing.
        # Its exact positive mass exp(-1000) would be zero even in float64.
        key = next(g.name for g in engine.arena.groups if g.type == "categorical")
        all_live = engine.bind_data(initial, {"observed": None, "yout": [.75]})
        params = {**all_live.params, key: jnp.array([[0., -1000.]])}
        bad = engine.condition_discrete(_replace(all_live, params=params), budget=4)
        assert batches == [1, 2] and bad.status is RunStatus.DIVERGED
        assert not bad.conditional_stats and bad.ledger is None


def test_discrete_only_parity_and_impossible_support_never_invoke_gaussian_code(monkeypatch):
    t, a = Template("parity"), {}
    t.variables = {v: VariableSpec(v, 2) for v in ("a", "b", "c")}
    for n in "ab":
        factor(t, a, f"prior_{n}", "categorical", {"out": n}, statistic=[.5, .5])
    factor(t, a, "parity", "table", {"x0": "a", "x1": "b", "x2": "c"},
           table=[[i, j, i ^ j] for i, j in product(range(2), repeat=2)])
    a["parity/table"] = a["parity/table"].astype(np.int32)
    t.ports["out"] = PortSpec("out", "c", PortRole.DATA)
    e = Engine.from_template(t, arrays=a)
    batches = _trace_batches(monkeypatch)
    state = e.init_state()
    cost = e.separator_cost()
    assert cost.local_solves == 0 and cost.max_clique == 3 and cost.peak_cells == 8
    assert e.condition_discrete(state, budget=7).status is RunStatus.BUDGET_EXHAUSTED
    result = e.condition_discrete(state, budget=8)
    _account(result, 0., 1e-12)
    assert not result.conditional_stats and not result.gaussian_marginals
    for pair in (("a", "b"), ("a", "c"), ("b", "c")):
        np.testing.assert_allclose(result.joint_query(pair, budget=8).probabilities, .25)
    query = result.joint_query(("b", "c", "a"), budget=8)
    for b, c, a in np.ndindex(2, 2, 2):
        assert query.probabilities[b, c, a] == pytest.approx(.25 if a == b ^ c else 0.)
    observed = e.bind_data(state, {"out": 0})
    fixed = csp.clamp_edge(e, observed, "b", 1)
    solved = e.condition_discrete(fixed, budget=8)
    _account(solved, np.log(4), 1e-12)
    np.testing.assert_array_equal(solved.discrete_marginals["a"], [0., 1.])
    bad = e.condition_discrete(csp.clamp_edge(e, fixed, "a", 0), budget=8)
    assert bad.status is RunStatus.INFEASIBLE and not batches


def test_recurrence_is_not_a_conditional_gaussian_forest():
    from test_recurrence_link import _template

    t, a = _template(weights=np.ones((2, 1, 1)), offsets=np.zeros((2, 1)))
    e = Engine.from_template(t, arrays=a)
    result = e.condition_discrete(e.init_state(), budget=64)
    assert result.status is RunStatus.UNSUPPORTED and "recurrence" in result.reason
    assert result.ledger is None and not result.discrete_marginals


def test_calibrate_a_loopy_discrete_graph_and_its_hard_contradiction():
    # Three binary inequality constraints around an odd cycle have support at
    # every individual node. Only global calibration proves infeasibility.
    t, a = Template("cycle"), {}
    for i in range(3):
        t.variables.update({f"{p}{i}": VariableSpec(f"{p}{i}", 2) for p in "ab"})
        factor(t, a, f"copy{i}", "matrix_cat", {"out": f"a{i}", "in": f"b{i}"}, matrix=np.eye(2))
        factor(t, a, f"different{i}", "alldifferent", {"x0": f"a{i}", "x1": f"b{(i+1)%3}"})
    e = Engine.from_template(t, arrays=a)
    result = e.condition_discrete(e.init_state(), budget=8)
    assert result.status is RunStatus.INFEASIBLE
    a["copy0/matrix"] = np.fliplr(np.eye(2)).copy()
    e = Engine.from_template(t, arrays=a)
    result = e.condition_discrete(e.init_state(), budget=8)
    _account(result, -np.log(2.), 1e-12)
    np.testing.assert_allclose(result.joint_query(("a0", "b0"), budget=8).probabilities,
                               [[0., .5], [.5, 0.]])


def test_padded_colony_members_have_independent_observations_and_equal_cost():
    from cffg.agents.colony import Colony

    t, a = sensors(2)
    bank = Colony(reserve=True, schedule="flood")
    ids = [bank.spawn(t, a, observations={"x0": [v], "x1": None}) for v in (3., 0.)]
    first, other = (bank.instances[i] for i in ids)
    e = bank.engines[first.key]
    left, right = (e.condition_discrete(m.state, budget=8) for m in (first, other))
    assert left.status is right.status is RunStatus.CONVERGED
    assert left.cost == right.cost == e.separator_cost()
    assert left.cost.local_solves == 8
    np.testing.assert_allclose(left.discrete_marginals["s"], right.discrete_marginals["s"][::-1])
    assert left.discrete_marginals["s"][1] == pytest.approx(.96936, abs=1e-7)


def test_gaussian_forest_with_no_selectors_has_one_empty_label_per_component():
    t, a = Template("independent"), {}
    for i in range(2):
        edge = f"v{i}"
        t.variables[edge] = VariableSpec(edge, dim=1)
        t.ports[edge] = PortSpec(edge, edge, PortRole.GLUE)
        factor(t, a, f"p{i}", "gaussian", {"out": edge}, mean=[i], cov=[[2.]])
    e = Engine.from_template(t, arrays=a)
    r = e.condition_discrete(e.init_state(), budget=2)
    _account(r, 0., 1e-12)
    assert len(r.conditional_stats) == 2 and all(tuple(t.rows) == ((),) for t in r.conditional_stats)
    assert r.cost.max_clique == 0 and r.cost.local_solves == 2
    q = r.joint_query(("v1", "v0"), budget=1)
    np.testing.assert_allclose(q.mean, [1., 0.])
    np.testing.assert_allclose(q.covariance, 2 * np.eye(2))
