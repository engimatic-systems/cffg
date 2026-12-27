"""Native fixed-weight tree coordinates, external branch conventions and scale."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cffg.kernels import structured_recurrence as rule
from cffg.compiler import NEG, CompileError, compile_template
from cffg.core.ir import ConstraintKind, ConstraintSpec
from cffg.core.recurrence_tree import Gate, RecurrenceTree
from cffg.vm.engine import Engine, RunStatus, _replace
from test_recurrence_link import _template
from tree_recurrence_oracle import categorical_messages, jj_bound, leaf_paths, pair_energy, statistics


def model(tree, weights, offsets):
    template, arrays = _template(weights=weights, offsets=offsets)
    template.factors["recurrence"] = replace(template.factors["recurrence"], recurrence_tree=tree)
    return template, {k: v.astype(weights.dtype) for k, v in arrays.items()}


def test_permuted_tree_coordinates_match_independent_path_sums():
    tree = RecurrenceTree((Gate("root", "left", "right"), Gate("left", 2, 0), Gate("right", 3, 1)))
    paths = leaf_paths(((2, 0), (3, 1)))
    for dtype in (np.float32, np.float64):
        w = np.linspace(-1.12, 0.81, 24, dtype=dtype).reshape(4, 3, 2)
        b = np.linspace(0.53, -0.7, 12, dtype=dtype).reshape(4, 3)
        mean = np.array([0.2, -0.45], dtype=dtype)
        cov = np.array([[1.1, .32], [.32, .53]], dtype=dtype)
        source = np.array([0., .35, .4, .25], dtype=dtype)
        destination = np.array([.6, 0., .4, 0.], dtype=dtype)
        bound = jj_bound(paths, w, b, mean, cov)
        expected = categorical_messages(bound.log_potential, source, destination)
        stats = statistics(paths, expected.pair, w, b, mean, cov)
        template, arrays = model(tree, w, b)
        atol = 32 * np.finfo(dtype).eps
        with jax.enable_x64(dtype == np.float64):
            arena = compile_template(template, arrays=arrays)
            children = jnp.asarray(arena.recurrence_groups[0].children)
            with np.errstate(divide="ignore"):
                args = [np.log(destination), np.log(source)]
            precision = np.linalg.inv(cov)
            args.extend([precision @ mean, precision, w, b])
            args = tuple(jnp.asarray(x)[None] for x in args)
            for update in (rule.structured_recurrence_update, jax.jit(rule.structured_recurrence_update)):
                result = update(*args, children=children)
                assert int(result.status[0]) == 0
                for actual, ref in (
                    (np.exp(result.to_out[0]), expected.to_destination),
                    (np.exp(result.to_in[0]), expected.to_source),
                    (result.pair_probability[0], expected.pair),
                    (result.drive_eta[0], stats.drive_eta),
                    (result.drive_precision[0], stats.drive_precision),
                ):
                    assert actual.dtype == dtype
                    np.testing.assert_allclose(actual, ref, rtol=atol, atol=atol)
                np.testing.assert_array_equal(result.pair_probability[0][expected.pair == 0], 0.)
            native_bound = rule.structured_pair_potential(mean, cov, w, b, children=children)
            np.testing.assert_allclose(native_bound.log_potential, bound.log_potential, rtol=atol, atol=atol)
            drive = rule.structured_gaussian_message(expected.pair, bound.omega, w, b, children=children)
            np.testing.assert_array_equal(drive.exposure[:, 2], 0.)  # entire reject subtree impossible
            np.testing.assert_allclose(drive.exposure, stats.exposure, atol=atol)
            np.testing.assert_allclose(drive.signed_success, stats.signed, atol=atol)
            energy = rule.structured_recurrence_energy(*args, children=children)[0]
            entropy = .5 * (len(mean) * np.log(2 * np.pi * np.e) + np.linalg.slogdet(cov)[1])
            np.testing.assert_allclose(energy, pair_energy(expected.pair, bound.log_potential) - entropy, atol=atol)


@pytest.mark.parametrize("k", [4, 5])
def test_pypolyagamma_balanced_probabilities(k):
    # Direct .pi output of pypolyagamma 1.2.2, commit 0003d1be, A=0.
    probabilities = np.array([.8, .3, .6, .2])[:k-1]
    logits = np.log(probabilities / (1 - probabilities))
    if k == 4:
        reference = [.24, .56, .12, .08]
    else:
        # Its smaller odd half is on the left. Mirroring swaps branch signs,
        # maps gate rows, and reverses destination labels in the CFFG tree.
        logits = -logits[[0, 2, 3, 1]]
        reference = [.064, .016, .12, .56, .24]
    w = np.zeros((k, k-1, 1))
    b = np.tile(logits, (k, 1))
    template, arrays = model(RecurrenceTree.balanced(k), w, b)
    group, = compile_template(template, arrays=arrays).recurrence_groups
    actual = rule.structured_pair_potential(np.zeros(1), np.zeros((1, 1)), w, b, children=group.children)
    np.testing.assert_allclose(np.exp(actual.log_potential), np.tile(reference, (k, 1)), atol=1e-15, rtol=1e-15)


def test_unavailable_objectives_and_failure_statuses():
    t, arrays = model(RecurrenceTree.balanced(4), np.ones((4, 3, 1)), np.zeros((4, 3)))
    with pytest.raises(CompileError, match="Gaussian/hybrid"):
        compile_template(t, arrays=arrays, semiring="max")
    psub = ConstraintSpec(ConstraintKind.P_SUBSTITUTION, "recurrence", (("substituted_role", "out"),))
    with pytest.raises(CompileError, match="P-substitution on recurrence_link"):
        compile_template(replace(t, constraints=[psub]), arrays=arrays)
    engine = Engine(compile_template(t, arrays=arrays))
    group, = engine.arena.recurrence_groups
    s = engine.init_state()
    assert engine.run(s, 1, tol=1e-12).status is RunStatus.BUDGET_EXHAUSTED
    slot = group.d_gather_both[0, 1, 1]
    msgs = s.messages.at[engine.arena.message_indices(slot, 4)].set(NEG)
    assert engine.run(_replace(s, messages=msgs), 4).status is RunStatus.INFEASIBLE
    key = group.name + ":weights"
    params = {**s.params, key: s.params[key].at[0, 1, 0, 0].set(jnp.nan)}
    assert engine.run(_replace(s, params=params), 4).status is RunStatus.DIVERGED


def test_balanced_k32_d16_plan_storage_and_gate_mass():
    k, d = 32, 16
    rng = np.random.default_rng(791)
    weights = rng.normal(0, 0.015, (k, k-1, d)).astype(np.float32)
    template, arrays = model(RecurrenceTree.balanced(k), weights, np.zeros((k, k-1), np.float32))
    with jax.enable_x64(False):
        engine = Engine(compile_template(template, arrays=arrays))
        group, = engine.arena.recurrence_groups
        assert group.children.shape == (k-1, 2)
        assert group.children.nbytes == 2 * (k-1) * np.dtype(np.int32).itemsize
        result = engine.run(engine.init_state(), 100, tol=1e-5)
        assert result.status is RunStatus.CONVERGED
        assert np.isfinite(engine.bfe(result.state))
        pair = engine.recurrence_pair_beliefs(result.state)["recurrence"]
        assert pair["proper"] and pair["drive_covariance"].dtype == np.float32
        # Every root-to-leaf path in this power-of-two tree visits five gates.
        np.testing.assert_allclose(pair["exposure"].sum(), 5., atol=32 * np.finfo(np.float32).eps)
        np.testing.assert_allclose(pair["exposure"][:, 0], pair["source_probability"], atol=1e-6)
        stats = engine.recurrence_weight_stats(result.state)["recurrence"]
        assert stats["proper"]
        np.testing.assert_array_equal(stats["exposure"], pair["exposure"])
