"""Independent assignment checks, with exact zeros and unoccupied labels."""

from fractions import Fraction
from itertools import permutations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.special import logsumexp

from cffg import Colony, Engine, RunStatus, load_bundle, save_bundle, set_params
from cffg.compiler import NEG
from cffg.vm import csp
from cffg.vm.runtime_types import InferenceError, _replace
from test_csp import _alldiff, priors_plus_constraints
from test_iteration_checks import _constraint_engine

from cffg.vm.matching import conditional_assignments, has_injection


def test_augmenting_paths_and_conditional_ties():
    rng = np.random.default_rng(611)
    n, k = 4, 6
    masks = rng.random((48, n, k)) < .44
    integer_costs = rng.integers(-2, 3, size=masks.shape)
    expected = []
    for mask, values in zip(masks, integer_costs, strict=True):
        terms = [{int(j): Fraction(int(row[j]), 8) for j in np.flatnonzero(allowed)}
                 for allowed, row in zip(mask, values, strict=True)]
        # A strict improvement below a float64 ulp still beats an earlier tuple.
        if 4 in terms[2]:
            terms[2][4] -= Fraction(1, 2**70)
        targets = {}
        for p in permutations(range(k), n):
            if all(x in t for t, x in zip(terms, p, strict=True)):
                cost = sum(t[x] for t, x in zip(terms, p, strict=True))
                targets[p[1]] = min(targets.get(p[1], (cost, p)), (cost, p))
        assert conditional_assignments(terms, 1) == targets
        assert conditional_assignments(terms, None) == ({None: min(targets.values())} if targets else {})
        expected.append(bool(targets))
    np.testing.assert_array_equal(jax.jit(jax.vmap(has_injection))(masks), expected)

    wide = np.ones((48, 52), bool)
    hall = wide.copy()
    hall[:40, 39:] = False
    np.testing.assert_array_equal(jax.vmap(has_injection)(jnp.stack((hall, wide))), [False, True])
    assert conditional_assignments([dict.fromkeys(range(52), 0) for _ in range(48)],
                                   None)[None][1] == tuple(range(48))


def _reference(weights):
    n, k = weights.shape
    sums = np.zeros_like(weights)
    maxima = np.zeros_like(weights)
    for labels in permutations(range(k), n):
        indices = (np.arange(n), labels)
        chosen = weights[indices]
        # Delete a row directly. No division by a possibly absent arc.
        others = np.array([np.prod(np.delete(chosen, j)) for j in range(n)])
        sums[indices] += others
        maxima[indices] = np.maximum(maxima[indices], others)
    return sums, maxima


@pytest.mark.parametrize("shape", [(4, 4), (4, 6)])
def test_thirty_sparse_rectangular_and_square_path_sums(shape):
    rng = np.random.default_rng(183)
    n, k = shape
    weights = rng.random((15, n, k))
    weights[weights < .53] = 0.
    weights[0] = 1.  # vacuous
    weights[1, 0] = 0.  # a missing row can have nonempty cofactors
    weights[2, :, 0] = 0.
    sums, maxima = np.array([_reference(matrix) for matrix in weights]).transpose(1, 0, 2, 3)
    logs = jnp.asarray(np.log(weights, where=weights>0, out=np.full_like(weights, NEG)))
    for op, expected in ((logsumexp, sums), (jnp.max, maxima)):
        raw = jax.jit(jax.vmap(lambda row: csp._alldiff_raw(row, k, op)))(logs)
        np.testing.assert_allclose(np.exp(raw), expected, atol=0., rtol=5.e-13)
        messages = jax.vmap(lambda row: csp.alldifferent_messages(row, (k,)*n, k+3, op))(logs)
        np.testing.assert_array_equal(messages[:, :, :k] == NEG, expected == 0)
        np.testing.assert_array_equal(messages[:, :, k:], NEG)


def _band(n):
    rows, cols = np.indices((n, n))
    return (abs(rows - cols) <= 1).astype(float)


def _star(weights):
    n, k = weights.shape
    return priors_plus_constraints(n, k, weights / weights.sum(axis=1, keepdims=True), _alldiff(n))


@pytest.mark.parametrize("n,x64,schedule", [(24, True, "auto"), (48, False, "flood")])
def test_every_band_minor_and_signed_evidence(n, x64, schedule):
    with jax.enable_x64(x64):
        weights = _band(n)
        dtype = jnp.float64 if x64 else jnp.float32
        tol = 1.e-10 if x64 else 3.e-4
        fib = [0, 1]
        for _ in range(n):
            fib.append(sum(fib[-2:]))
        if n == 24:
            assert fib[-1] == 75025
        rows, cols = np.indices((n, n)) + 1
        exact = np.array(fib)[np.minimum(rows, cols)] * np.array(fib)[n + 1 - np.maximum(rows, cols)]
        logs = jnp.asarray(np.where(weights, 0., NEG), dtype)
        raw = csp._alldiff_raw(logs, n, logsumexp)
        np.testing.assert_allclose(np.exp(raw), exact, rtol=tol)
        assert weights[0, -1] == 0 and raw[0, -1] == 0.
        np.testing.assert_array_equal(csp._alldiff_raw(logs, n, jnp.max), 0.)
        template, arrays = _star(weights)
        for op in ("sum", "max"):
            engine = Engine.from_template(template, arrays=arrays, schedule=schedule, semiring=op)
            r = engine.run(engine.init_state(), 6, tol=tol)
            state = r.require_converged()
            if op == "max":
                assert r.map_certificate.optimal and r.map_certificate.gap == 0
                assert [r.map_certificate.assignment[f"x{i}"] for i in range(n)] == list(range(n))
                continue
            target = np.log(weights.sum(axis=1)).sum() - np.log(fib[-1])
            assert engine.bfe(state) == pytest.approx(target, abs=tol)
            ledger = engine.fe_breakdown(state)
            node, = (x for x in ledger.entries if x.owner_name == "c")
            assert node.total == pytest.approx(-np.log(fib[-1]), abs=tol)
            assert ledger.total == pytest.approx(target, abs=tol)
            marginals = engine.marginals(state)
            q = np.stack([marginals[f"x{i}"] for i in range(n)])
            np.testing.assert_allclose(q, weights*exact/fib[-1], atol=tol)
            group, = engine.arena.constraint_groups
            outgoing = np.asarray(state.messages)[engine.arena.message_indices(group.scatter, n)]
            np.testing.assert_allclose(np.exp(outgoing), exact/exact.sum(1, keepdims=True), rtol=tol)


def _assert_width(result, name="c"):
    assert result.status is RunStatus.UNSUPPORTED
    assert result.failure.reason == "assignment_width" and result.failure.factor == name
    with pytest.raises(InferenceError, match="bethe_permanent.*cff-cupz"):
        result.require_converged()


def test_rebinding_changes_frontier_and_rechecks_hall():
    n = 15
    engine = _constraint_engine("alldifferent", (n,)*n, None)
    fixed = {f"x{i}": i for i in range(n)}
    start = engine.init_state()
    _assert_width(engine.run(start, 5), "constraint")
    state = engine.bind_data(start, fixed)
    first = engine.run(state, 5, tol=1.e-8).require_converged()
    one = engine.bind_data(first, {"x3": None})
    assert engine.run(one, 5, tol=1.e-8).status is RunStatus.CONVERGED
    unbound = engine.bind_data(first, dict.fromkeys(fixed))
    _assert_width(engine.run(unbound, 5), "constraint")
    for read in (engine.step, engine.bfe, engine.fe_breakdown):
        with pytest.raises(ValueError, match="frontier too wide"):
            read(unbound)
    failed = engine.run(engine.bind_data(unbound, dict(fixed, x3=2)), 5)
    assert failed.status is RunStatus.INFEASIBLE
    assert failed.failure.factor == "constraint"
    assert engine.run(engine.bind_data(unbound, fixed), 5, tol=1.e-8).status is RunStatus.CONVERGED


@pytest.mark.parametrize("reserve", [False, True])
def test_mixed_support_reservation_and_restore(tmp_path, reserve):
    from test_bundle import _write_zip, _zip_contents
    from cffg.vm.bundle import BundleError
    import json

    n = 16
    narrow, dense = _band(n), np.ones((n, n))
    impossible = narrow.copy()
    impossible[:4, 3:] = 0.
    colony = Colony(reserve=reserve)
    good, bad, large = [colony.spawn(*_star(x)) for x in (narrow, impossible, dense)]
    assert len(colony.engines) == 1
    results = colony.run(6, tol=1.e-8)
    assert results[bad].status is RunStatus.INFEASIBLE and results[bad].failure.factor == "c"
    _assert_width(results[large])
    results[good].require_converged()
    q = colony.marginals(good)["x0"]
    assert q[0] == pytest.approx(987 / 1597)
    colony.kill(good)
    fresh = colony.spawn(*_star(narrow[:, ::-1]))
    again = colony.run(6, tol=1.e-8)
    _assert_width(again[large])
    assert again[fresh].status is RunStatus.CONVERGED
    np.testing.assert_allclose(colony.marginals(fresh)["x0"], q[::-1])

    path = tmp_path / "assignment.cffgz"
    for weights, status in ((narrow, RunStatus.CONVERGED), (dense, RunStatus.UNSUPPORTED)):
        save_bundle(path, *_star(weights))
        bundle = load_bundle(path, reserve=reserve)
        engine = Engine.from_template(bundle.template, arrays=bundle.arrays, reserve=reserve)
        assert engine.run(engine.init_state(), 6, tol=1.e-8).status is status
    # Schema one lacks the current validated numeric inventory.
    contents = _zip_contents(path)
    manifest = json.loads(contents["manifest.json"])
    manifest["schema_version"] = "1"
    for key in ("blob_arrays", "learning", "blob_paths"):
        del manifest[key]
    contents["manifest.json"] = json.dumps(manifest).encode()
    _write_zip(path, contents)
    with pytest.raises(BundleError, match="unsupported bundle schema"):
        load_bundle(path, reserve=reserve)


def test_replaced_prior_support_controls_the_next_solve():
    n = 16
    template, arrays = _star(_band(n))
    e = Engine.from_template(template, arrays=arrays)
    state = e.run(e.init_state(), 6, tol=1.e-8).require_converged()

    def update(state, weights):
        changes = {f"p{i}": {"statistic": row / row.sum()} for i, row in enumerate(weights)}
        return _replace(state, params=set_params(e, state.params, changes))

    wide = update(state, np.ones((n, n)))
    _assert_width(e.run(wide, 6, tol=1.e-8))
    with pytest.raises(ValueError, match="frontier too wide"):
        e.step(wide)
    reverse = update(state, np.eye(n)[::-1])
    restored = e.run(reverse, 6, tol=1.e-8).require_converged()
    np.testing.assert_array_equal(e.marginals(restored)["x0"], np.eye(n)[-1])


def test_empty_and_high_dynamic_range():
    n = 16
    logs = jnp.asarray(np.where(np.eye(n), -2.e30, NEG), dtype=jnp.float32)
    messages = csp.alldifferent_messages(logs, (n,)*n, n, logsumexp)
    np.testing.assert_array_equal(messages, jnp.where(jnp.eye(n), 0., NEG).astype(logs.dtype))
    assert csp.alldifferent_energy(logs, (n,)*n) == 0.
    empty = logs.at[1].set(-jnp.inf)
    assert jnp.isposinf(csp.alldifferent_energy(empty, (n,)*n))
    assert jnp.isfinite(csp.alldifferent_messages(empty, (n,)*n, n, logsumexp)).all()


def test_vacuous_row_across_the_width_cap_and_a_private_label_tail():
    # Twelve labels span the cut. The first row also has 108 private choices.
    weights = np.ones((2, 120))
    weights[1, 12:] = 0.
    logs = jnp.asarray(np.where(weights, 0., NEG))
    expected = weights[::-1].sum(1, keepdims=True) - weights[::-1]
    raw = csp._alldiff_raw(logs, 120, logsumexp)
    np.testing.assert_allclose(np.exp(raw), expected)
    assert csp.alldifferent_energy(logs, (120, 120)) == pytest.approx(-np.log(119 * 12))

    # Three arbitrary rows with varied weights exercise a changing set of live slots.
    rng = np.random.default_rng(248)
    small = rng.random((3, 13))
    small[small < .46] = 0.
    sums, maxima = _reference(small)
    data = jnp.asarray(np.log(small, where=small > 0, out=np.full_like(small, NEG)))
    for expected, op in ((sums, logsumexp), (maxima, jnp.max)):
        single = csp._alldiff_raw(data, 13, op)
        mapped = jax.jit(jax.vmap(lambda row: csp._alldiff_raw(row, 13, op)))(
            jnp.stack((data, data[:, ::-1])))
        np.testing.assert_allclose(np.exp(single), expected)
        np.testing.assert_allclose(mapped, np.stack((single, single[:, ::-1])))


def test_signed_node_derivative_on_a_fixed_sparse_face():
    logs = np.array([[1.1, NEG, -.2], [.4, .7, -.5], [NEG, -.5, .6]])
    assignments = [p for p in permutations(range(3)) if np.all(logs[np.arange(3), p] != NEG)]
    flags = np.eye(3)[assignments]
    energy = (flags * logs).sum((1, 2))
    q = np.exp(energy) / np.exp(energy).sum()
    # Derivative of negative entropy equals Cov(indicator, log weight).
    reference = np.einsum("p,pij->ij", q * (energy - q @ energy), flags)
    actual = jax.grad(lambda x: csp.alldifferent_energy(x, (3,)*3))(jnp.asarray(logs))
    np.testing.assert_allclose(actual, reference, atol=2.e-13)


@pytest.mark.parametrize("n,semiring", [(3, "sum"), (15, "max")])
def test_data_swap_forgets_only_derived_cofactors(n, semiring):
    e = _constraint_engine("alldifferent", (n,)*n, None, semiring=semiring)
    first = {f"x{i}": i for i in range(n)}
    state = e.run(e.bind_data(e.init_state(), first), 6, tol=1.e-8).require_converged()
    swapped = e.bind_data(state, {"x0": 1, "x1": 0})
    assert e.run(swapped, 6, tol=1.e-8).status is RunStatus.CONVERGED
    assert e.run(e.bind_data(state, {"x0": 1}), 6).status is RunStatus.INFEASIBLE
    np.testing.assert_array_equal(e.bind_data(state, first).messages, state.messages)
    assert e.run(state, 6, tol=1.e-8).status is RunStatus.CONVERGED


def test_data_swap_in_one_member_keeps_neighbors():
    from cffg.core import PortRole, PortSpec

    n = 15
    t, _ = _star(_band(n))
    t.factors = {"c": t.factors["c"]}
    t.blobs.clear()
    t.ports = {v: PortSpec(v, v, PortRole.DATA) for v in t.variables}
    identity = {f"x{i}": i for i in range(n)}
    colony = Colony()
    a, b = (colony.spawn(t, {}, observations=identity) for _ in range(2))
    assert all(r.status is RunStatus.CONVERGED for r in colony.run(6, tol=1.e-7).values())
    colony.bind(a, {"x0": 1, "x1": 0})
    assert all(r.status is RunStatus.CONVERGED for r in colony.run(6, tol=1.e-7).values())
    assert colony.marginals(a)["x0"][1] == colony.marginals(b)["x0"][0] == 1.
