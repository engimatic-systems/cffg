"""Fixed messages and learned coefficients on explicit source/gate owners."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cffg.kernels import conj, recurrence, structured_recurrence as rule
from cffg.compiler import compile_template
from cffg.core.edits import ReplaceFactor, action_from_dict, action_to_dict
from cffg.core.recurrence_tree import RecurrenceOwners, RecurrenceTree
from cffg.core.serialize import from_dict, structure_hash, to_dict
from cffg.vm.engine import Engine
from cffg.vm.execution.parameters import recurrence_parameters
from cffg.vm.learn import Learnables
from test_hybrid_learnables import _recurrence_template


def model(k, d, dtype, tree, owners):
    t, arrays, factors = _recurrence_template(k, d, dtype=dtype)
    for name in factors:
        t.factors[name] = replace(
            t.factors[name], recurrence_tree=tree, recurrence_owners=owners
        )
    shape = owners.coefficient_shape
    arrays["weights"] = np.linspace(
        -0.32, 0.42, int(np.prod(shape)) * d, dtype=dtype
    ).reshape(*shape, d)
    arrays["offsets"] = np.linspace(
        -0.5, 1.0, int(np.prod(shape)), dtype=dtype
    ).reshape(shape)
    return t, arrays, factors


def test_owner_identity_validation_edit_codec_and_legacy():
    tied = RecurrenceOwners.source_tied(3)
    a = RecurrenceOwners(((0, 1), (0, 2), (1, 2)))
    b = RecurrenceOwners(((1, 0), (0, 2), (1, 2)))
    t, arrays, (f, g) = model(3, 1, np.float64, RecurrenceTree.balanced(3), a)
    document = to_dict(t)
    assert from_dict(document).factors[f].recurrence_owners == a
    alternate = replace(t.factors[f], recurrence_owners=b)
    edit = ReplaceFactor(alternate)
    assert action_from_dict(action_to_dict(edit)) == edit
    other = replace(t, factors={**t.factors, f: alternate})
    assert structure_hash(other) != structure_hash(t)
    # The two readers gather different uses of the same declared owner rows.
    arena = compile_template(other, arrays=arrays)
    one, two = arena.recurrence_groups
    assert one.parameter_keys == two.parameter_keys
    assert arena.log_params[one.parameter_keys[0]].shape == (1, 3, 1)
    # Per-factor rows are accumulated by owner, even across distinct maps.
    e = Engine(arena)
    result = e.run(e.init_state(), 100, tol=1e-8)
    result.require_converged()
    stats = e.recurrence_weight_stats(result.state)
    learned = Learnables(
        e, priors={"neutral_recurrence": conj.vague_pg_weights(3, 1, owners=a)}
    )
    learned.accumulate(e, result)
    np.testing.assert_allclose(
        learned.params["neutral_recurrence"]["eta"],
        stats[f]["linear"] + stats[g]["linear"],
    )

    with pytest.raises(ValueError, match="shape"):
        compile_template(t, arrays={**arrays, "weights": np.zeros((2, 1))})
    with pytest.raises(ValueError, match="recurrence owners"):
        from_dict({**document, "schema_version": "1.2"})
    for bad in (
        (),
        ((0, 1), (1, 2)),
        ((0, 2), (2, 0), (2, 0)),
        ((0, 7), (0, 1), (0, 1)),
        ((0, -1), (0, 1), (0, 1)),
        ((0, True), (0, 1), (0, 1)),
        ((0.0, 1), (0, 1), (0, 1)),
    ):
        with pytest.raises(ValueError):
            RecurrenceOwners(bad)
    with pytest.raises(ValueError, match="shape"):
        conj.PGWeights(np.zeros((3, 2)), np.tile(np.eye(2), (3, 1, 1)), owners=tied)


def test_two_factors_can_share_slopes_with_independent_offsets():
    owners = RecurrenceOwners.source_tied(3)
    t, arrays, (first, second) = model(3, 1, np.float32, RecurrenceTree.balanced(3), owners)
    t.learnables.clear()
    t.blobs["other_offset"] = replace(t.blobs["offsets"], name="other_offset",
                                      path="other_offset.npy")
    arrays["other_offset"] = arrays["offsets"] + 2
    t.factors[second] = replace(t.factors[second], param_blobs={
        "weights": "weights", "offsets": "other_offset",
    })
    arena = compile_template(t, arrays=arrays)
    group, = arena.recurrence_groups
    assert arena.log_params[group.parameter_keys[0]].shape == (1, 2, 1)
    assert arena.log_params[group.parameter_keys[1]].shape == (2, 2)
    weights, offsets = recurrence_parameters(group, Engine(arena).init_state().params)
    indices = np.asarray(owners.indices)
    for name, offset_key in ((first, "offsets"), (second, "other_offset")):
        row = group.members.index(name)
        np.testing.assert_array_equal(weights[row], arrays["weights"][indices])
        np.testing.assert_array_equal(offsets[row], arrays[offset_key][indices])


@pytest.mark.parametrize(
    "tree", [RecurrenceTree.decision_list(3), RecurrenceTree.balanced(3)]
)
def test_partial_owners_equal_dense_messages_and_pool_exactly_once(tree):
    owners = RecurrenceOwners(((0, 1), (0, 2), (1, 2)))
    template, compact, factors = model(3, 1, np.float64, tree, owners)
    full = RecurrenceOwners.source_specific(3)
    expanded, arrays, _ = model(3, 1, np.float64, tree, full)
    indices = np.array(owners.indices)
    for key in ("weights", "offsets"):
        arrays[key] = compact[key][indices]
    engine = Engine(compile_template(template, arrays=compact))
    separate = Engine(compile_template(expanded, arrays=arrays))
    a = engine.run(engine.init_state(), 100, tol=1e-8)
    b = separate.run(separate.init_state(), 100, tol=1e-8)
    a.require_converged()
    b.require_converged()
    np.testing.assert_allclose(engine.bfe(a.state), separate.bfe(b.state), atol=1e-12)
    pa, pb = (
        engine.recurrence_pair_beliefs(a.state),
        separate.recurrence_pair_beliefs(b.state),
    )
    for f in factors:
        for key in (
            "pair_probability",
            "drive_mean",
            "drive_covariance",
            "signed_success",
            "exposure",
        ):
            np.testing.assert_allclose(pa[f][key], pb[f][key], atol=1e-12)
    prior = conj.vague_pg_weights(3, 1, owners=owners)
    learned = Learnables(engine, priors={"neutral_recurrence": prior})
    learned.accumulate(engine, a)
    rows = separate.recurrence_weight_stats(b.state)
    eta, precision = prior.eta.copy(), prior.precision.copy()
    for f in factors:
        for (i, g), owner in np.ndenumerate(indices):
            eta[owner] += rows[f]["linear"][i, g]
            precision[owner] += rows[f]["quadratic"][i, g]
    actual = learned.params["neutral_recurrence"]
    np.testing.assert_allclose(actual["eta"], eta, atol=1e-12)
    np.testing.assert_allclose(actual["precision"], precision, atol=1e-12)
    (r,) = engine.arena.recurrence_groups
    points = learned.write(engine, dict(a.state.params))
    mean = np.linalg.solve(precision, eta[..., None])[..., 0]
    np.testing.assert_allclose(
        points[r.name + ":weights"], mean[None, :, :1], atol=1e-12
    )
    np.testing.assert_allclose(
        points[r.name + ":offsets"], mean[None, :, 1], atol=1e-12
    )
    # Same number of rows, different indices. No transfer by shape or values.
    swapped = RecurrenceOwners(((1, 0), (0, 2), (1, 2)))
    t2, p2, _ = model(3, 1, np.float64, tree, swapped)
    other = Engine(compile_template(t2, arrays=p2))
    with pytest.raises(ValueError, match="incompatible recurrence"):
        learned.write(other, dict(other.init_state().params))
    with pytest.raises(ValueError, match="incompatible recurrence"):
        Learnables(other, priors={"neutral_recurrence": prior})


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_source_free_decision_list_coefficient_and_drive_conditionals(dtype):
    # Four independent observed transitions. Upstream conditional inputs are
    # the same expected PG auxiliaries. The scalar source-free reference is
    # also evaluated directly, independent of both gate assignment routines.
    x = np.array([-1.0, 0.5, 2.0, -0.25], dtype=dtype)
    source, dest = [0, 1, 2, 0], np.array([2, 0, 1, 2])
    theta = np.array([[0.7, -0.3], [-0.4, 0.2]], dtype=dtype)
    n = len(x)
    cov = np.zeros((n, 1, 1), dtype)
    w = np.broadcast_to(theta[:, :1], (n, 3, 2, 1))
    offsets = np.broadcast_to(theta[:, 1], (n, 3, 2))
    pairs = np.zeros((n, 3, 3), dtype)
    pairs[np.arange(n), source, dest] = 1
    owners = RecurrenceOwners.source_tied(3)
    kwargs = dict(owner_indices=np.asarray(owners.indices), owner_count=2)
    feat = np.column_stack((x, np.ones_like(x))).astype(float)
    logit = feat @ theta.astype(float).T
    exposure = np.column_stack((np.ones(n), dest != 0))
    kappa = (dest[:, None] == [0, 1]) - exposure * 0.5
    pg_mean = np.full_like(logit, 0.25)
    np.divide(np.tanh(logit / 2), 2 * logit, out=pg_mean, where=logit != 0)
    omega = exposure * pg_mean
    J0 = np.diag([2.0, 1.5])
    prior = conj.PGWeights(
        np.tile(J0 @ [0.2, -0.1], (2, 1)), np.tile(J0, (2, 1, 1)), owners
    )
    expected_J = J0 + np.einsum("tg,ti,tj->gij", omega, feat, feat)
    expected_h = prior.eta + kappa.T @ feat
    with jax.enable_x64(dtype == np.float64):

        def stats(p, m, c, a, b):
            return recurrence.weight_stats(p, m, c, a, b, **kwargs)

        for compute in (stats, jax.jit(stats)):
            result = compute(pairs, x[:, None], cov, w, offsets)
            assert result.linear.dtype == dtype and np.all(result.proper)
            posterior = prior.update(result.linear, result.quadratic)
            np.testing.assert_allclose(
                posterior.precision, expected_J, atol=8 * np.finfo(dtype).eps, rtol=0
            )
            np.testing.assert_allclose(
                posterior.eta, expected_h, atol=8 * np.finfo(dtype).eps, rtol=0
            )
        bound = jax.vmap(rule.structured_pair_potential)(x[:, None], cov, w, offsets)
        gauss = jax.vmap(rule.structured_gaussian_message)(
            pairs, bound.omega, w, offsets
        )
        direct_h = np.sum((kappa - omega * theta[:, 1]) * theta[:, 0], axis=1)
        direct_J = np.sum(omega * theta[:, 0] ** 2, axis=1)
        np.testing.assert_allclose(
            gauss.eta[:, 0], direct_h, atol=8 * np.finfo(dtype).eps, rtol=0
        )
        np.testing.assert_allclose(
            gauss.precision[:, 0, 0], direct_J, atol=8 * np.finfo(dtype).eps, rtol=0
        )
        # Captured from the authors' fixed-coefficient InputOnlyHMMTransitions
        # resampler at common supplied PG means (pypolyagamma 0003d1be).
        np.testing.assert_allclose(
            posterior.precision,
            [
                [
                    [3.218920006632998, 0.2875829681680774],
                    [0.2875829681680774, 2.453918862632168],
                ],
                [
                    [3.2293114095507245, 0.18072507969994328],
                    [0.18072507969994328, 2.2336627434581815],
                ],
            ],
            rtol=0,
            atol=8 * np.finfo(dtype).eps,
        )
        np.testing.assert_allclose(
            posterior.eta, [[0.275, -1.15], [2.025, -0.65]], atol=2e-15, rtol=0
        )


def test_sparse_soft_shared_updates_and_large_plan_storage():
    k, d = 32, 16
    owners = RecurrenceOwners.source_tied(k)
    t, arrays, _ = model(k, d, np.float32, RecurrenceTree.balanced(k), owners)
    arrays["weights"].fill(0)
    with jax.enable_x64(False):
        e = Engine(compile_template(t, arrays=arrays))
        (g,) = e.arena.recurrence_groups
        assert e.init_state().params[g.name + ":weights"].shape == (1, k - 1, d)
        prior = conj.vague_pg_weights(k, d, owners=owners)
        assert prior.precision.shape == (k - 1, d + 1, d + 1)
        result = e.run(e.init_state(), 100, tol=32 * np.finfo(np.float32).eps)
        result.require_converged()
        learning = Learnables(e, priors={"neutral_recurrence": prior})
        learning.accumulate(e, result)
        assert (
            learning.params["neutral_recurrence"]["precision"].shape
            == prior.precision.shape
        )
        w = jnp.zeros((1, 3, 2, 1))
        b = jnp.zeros((1, 3, 2))
        pair = jnp.outer(jnp.array([0.4, 0, 0.6]), jnp.array([0.2, 0.4, 0.4]))[None]
        args = (pair, jnp.array([[2.0]]), jnp.zeros((1, 1, 1)), w, b)
        tied = RecurrenceOwners.source_tied(3)
        stats = recurrence.weight_stats(
            *args, owner_indices=np.asarray(tied.indices), owner_count=2
        )
        assert bool(stats.proper[0])
        np.testing.assert_allclose(stats.linear[0], [[-0.6, -0.3], [0, 0]], atol=2e-7)
        np.testing.assert_allclose(
            stats.quadratic[0],
            [[[1, 0.5], [0.5, 0.25]], [[0.8, 0.4], [0.4, 0.2]]],
            atol=2e-7,
        )
        sparse = args[0].at[:].set(0).at[0, 0, 0].set(1)
        only_root = recurrence.weight_stats(
            sparse, *args[1:], owner_indices=np.array(tied.indices), owner_count=2
        )
        np.testing.assert_array_equal(only_root.linear[0, 1], 0.0)
        np.testing.assert_array_equal(only_root.quadratic[0, 1], 0.0)
        bad_map = np.array(tied.indices)
        bad_map[0, 0] = -1
        invalid = recurrence.weight_stats(*args, owner_indices=bad_map, owner_count=2)
        assert not invalid.proper[0] and not invalid.parameter_ok[0]
        with pytest.raises(ValueError, match="finite"):
            conj.vague_pg_weights(3, 1, owners=tied).update(
                invalid.linear, invalid.quadratic
            )
