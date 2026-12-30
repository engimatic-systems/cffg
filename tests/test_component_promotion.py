"""Promote mixed discoveries to ordinary graph learners without donating a prior."""

from dataclasses import replace

import jax
import numpy as np
import pytest

from cffg import Engine, Learnables, compile_template
from cffg.agents.structure_migration import promote_components
from cffg.core import BlobRef, FactorSpec, LearnableSpec, PortRole, PortSpec, VariableSpec
from cffg.kernels import conj
from cffg.kernels.component_bank import ComponentBank, SlotStatus
from cffg.kernels.mixed_learning import MixedBatch
from cffg.kernels.mixed_state import MixedCarry
from test_component_bank import assert_same, prior
from test_hybrid_readouts import _prior_mixture_template


HEADS = dict(selector="mix", gaussian="numeric", categories=("first", "second"))


def destination():
    t, a = _prior_mixture_template(regimes=2, dimension=2)
    t.factors["mixture"] = replace(t.factors["mixture"], edges={"out": "y", "selector": "tap"})
    t.learnables["mix"] = LearnableSpec("mix", "dirichlet", ("probability",))
    t.learnables["numeric"] = LearnableSpec("numeric", "component_niw", ("mean", "covariance"))
    for edge in ("tap", "fork", "left", "right"):
        t.variables[edge] = VariableSpec(edge, 2)
    for name, edges in (("a", ("selector", "tap", "fork")), ("b", ("fork", "left", "right"))):
        t.factors[name] = FactorSpec(name, "equality", dict(zip("abc", edges, strict=True)))
    for name, edge, card in (("first", "left", 2), ("second", "right", 3)):
        t.variables[name] = VariableSpec(name, card)
        t.factors[name] = FactorSpec(name, "matrix_cat", {"in": edge, "out": name},
                                     param_blobs={"matrix": name})
        t.blobs[name] = BlobRef(name, name)
        a[name] = np.full((card, 2), 1./card)
        t.ports[name] = PortSpec(name, name, PortRole.GLUE)
        t.learnables[name] = LearnableSpec(name, "dirichlet", (name,))
    p = conj.NIW(np.array([4095., -5.]), 4., np.eye(2), 6.)
    engine = Engine(compile_template(t, arrays=a))
    learner = Learnables(engine, {"mix": np.ones(2), "numeric": (p, p),
                                  "first": np.ones((2, 2))*2, "second": np.ones((3, 2))*3})
    return (t, a), engine, learner, p


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_promoted_counts_follow_each_observed_head_and_merge_resets_only_the_donor(dtype):
    with jax.enable_x64(dtype == np.float64):
        reset = prior(dtype)
        reset.alpha[1] = 13
        reset.mu[1] += [5, 1]
        reset.kappa[1] = 7
        reset.categories[0][1] = [6, 7]
        means = np.array([[4097, -6], [4094, -7], [0, 0], [0, 0]], dtype)
        cov = np.array([[[.5, -.25], [-.25, 1]], [[1, .5], [.5, 2]], np.eye(2), np.eye(2)], dtype)
        batch = MixedBatch(means, cov, np.array([True, True, False, False]),
                           (np.array([0, 1, -1, -1]), np.array([-1, 2, 1, -1])))
        responsibilities = np.array([[.25, .75, 0], [0, 1, 0], [1, 0, 0], [.5, .5, 0]], dtype)
        applied = ComponentBank(reset).update(batch, responsibilities)
        assert applied.status is SlotStatus.OK
        bank = applied.bank
        left, right = bank.reference(0), bank.reference(1)
        model, engine, learner, p = destination()
        initial = learner.state_dict()
        source = bank.state_dict(exact=True)
        result = promote_components(model, learner, bank, [right, left], **HEADS)
        params = result.params
        np.testing.assert_allclose(params["mix"]["alpha"], [2.75, 2.25])
        np.testing.assert_allclose(params["first"]["alpha"], [[2.75, 2.25], [3., 2.]])
        np.testing.assert_allclose(params["second"]["alpha"], [[3., 3.], [3., 4.], [4., 3.]])
        for j in (0, 1):
            replay = p.update_centered(means[:2], cov[:2], responsibilities[:2, 1-j])
            for name, values in params["numeric"].items():
                np.testing.assert_allclose(values[j], getattr(replay, name), rtol=3e-5 if dtype == np.float32 else 1e-10)
        state = engine.init_state()
        from cffg.vm.runtime_types import _replace
        solved = engine.run(_replace(state, params=result.write(engine, state.params)), 80, tol=1e-5)
        solved.require_converged()
        result.copy().accumulate(engine, solved)
        merged = bank.propose_merge(left, right).bank
        with pytest.raises(ValueError, match="stale"):
            promote_components(model, learner, merged, [left, right], **HEADS)
        with pytest.raises(ValueError, match="multiple"):
            promote_components(model, learner, bank, [right, right], **HEADS)
        with pytest.raises(ValueError, match="already"):
            promote_components(model, result, bank, [right, left], **HEADS)
        born = merged.birth().bank
        assert born.reference(1) != right
        combined = promote_components(model, learner, born, [left, born.reference(1)], **HEADS)
        np.testing.assert_allclose(combined.params["mix"]["alpha"], [4., 1.])
        np.testing.assert_allclose(combined.params["numeric"]["kappa"], [6., 4.])
        np.testing.assert_allclose(combined.params["first"]["alpha"], [[3., 2.], [3., 2.]])
        assert_same(initial, learner.state_dict())
        assert_same(source, bank.state_dict(exact=True))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_promotion_counts_the_low_word_before_subtracting_a_large_reset(dtype):
    with jax.enable_x64(dtype == np.float64):
        p = prior(dtype)
        large = dtype(2**np.finfo(dtype).nmant)
        p.kappa[:] = p.nu[:] = p.alpha[:] = large
        p.psi[:] = np.eye(2) * large
        for head in p.categories:
            head[:] = large
        carry = MixedCarry(np.zeros_like(p.mu), np.full_like(p.kappa, .125),
                           np.zeros_like(p.psi) + np.eye(2, dtype=dtype)*.125,
                           np.full_like(p.nu, .125), np.full_like(p.alpha, .125),
                           tuple(np.full_like(head, .125) for head in p.categories))
        base = ComponentBank(p._replace(carry=carry))
        batch = MixedBatch(np.array([[4097, -7]], dtype), np.eye(2, dtype=dtype)[None],
                           np.array([True]), (np.array([0]), np.array([2])))
        applied = base.update(batch, np.array([[.25, .75, 0]], dtype))
        assert applied.status is SlotStatus.OK
        bank = applied.bank
        model, _, learner, _ = destination()
        rows = [bank.reference(0), bank.reference(1)]
        result = promote_components(model, learner, bank, rows, **HEADS)
        np.testing.assert_array_equal(result.params["mix"]["alpha"], [1.25, 1.75])
        np.testing.assert_array_equal(result.params["numeric"]["kappa"], [4.25, 4.75])
        np.testing.assert_array_equal(result.params["second"]["alpha"][2], [3.25, 3.75])
