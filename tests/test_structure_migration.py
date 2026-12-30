"""Compare migrated parameter owners with independent replay, including lossy allocations."""

from dataclasses import replace

import jax
import numpy as np
import pytest

from cffg import Colony, Engine, Learnables, compile_template, load_bundle, save_bundle
from cffg.agents.structure_migration import LearnedEdit, propose_learned
from cffg.agents.structure_operators import (
    AddRegime, MergeStates, PruneGaussianInput, PruneState, RejectedEdit, SplitState, propose_operator,
)
from cffg.agents.structure_scoring import compare_predictions
from cffg.core import LearnableSpec
from cffg.kernels import conj
from cffg.kernels.families import FAMILIES
from cffg.kernels.neural_artifacts import array_digest
from test_experience import fitted, regression
from test_goal_rolling import _windows
from test_hybrid_learnables import _mixture_template
from test_hybrid_readouts import _prior_mixture_template
from test_multiparent_gaussian import gaussian_tree
from test_prequential import BIT, CONTROL, sequence


def stage(model, learner, op, priors, *, reserve=False):
    result = propose_learned("p", {"p": model}, op, learner, priors=priors, reserve=reserve)
    assert isinstance(result, LearnedEdit), result
    return result


def check_moments(params, expected, tol):
    assert params.keys() == expected.keys()
    for k, v in params.items():
        np.testing.assert_allclose(v, expected[k], rtol=tol, atol=tol)


def learned(model, priors, posterior=None):
    t, a = model
    engine = Engine(compile_template(t, arrays=a))
    original = Learnables(engine, priors)
    if posterior is None:
        return original
    packed = {name: FAMILIES[original.plans[name].family].as_params(params)
              for name, params in posterior.items()}
    return Learnables.from_persistent_state(engine, original.initial_params, packed)


@pytest.mark.parametrize("x64", [True, False])
def test_tied_rows_and_columns_preserve_earned_mass_and_isolate_scoring(tmp_path, x64):
    with jax.enable_x64(x64):
        dtype = np.float64 if x64 else np.float32
        t, a = _windows(1, learn=("A", "B"), dtype=dtype)(past=1, steps=1)
        model = t, a
        models = {"p": model}
        priors = {k: 8*a[k] for k in ("A", "B")}
        original = learned(model, priors)
        engine = Engine(compile_template(t, arrays=a))
        for i in range(20):
            state = engine.bind_data(engine.init_state(), {"actual0": i % 2, "applied": i % 2})
            result = engine.run(state, 80, tol=1e-5)
            result.require_converged()
            original.accumulate(engine, result)
        before = array_digest(original.state_dict())
        op = SplitState("z", 1, .25, ([.1, .9], [.5, .5]))
        assert propose_operator("p", models, op).code == "learnable_parameter"
        new = {"A": np.ones((2, 3))*3, "B": np.ones((2, 3, 3))*4}
        edit = stage(model, original, op, new, reserve=True)
        assert any("approximate split" in v for v in edit.proposal.approximation)
        transfer = np.array([[1., 0.], [0., .25], [0., .75]])
        for name, values in new.items():
            excess = original.params[name]["alpha"] - priors[name]
            if name == "B":
                expected = transfer @ excess @ transfer.T
            else:
                joint = np.array(op.emissions).T * [.25, .75]
                left = joint[:, 0] / joint.sum(axis=1)
                expected = np.column_stack((excess[:, 0], left*excess[:, 1], (1-left)*excess[:, 1]))
            got = edit.learner.params[name]["alpha"] - values
            np.testing.assert_allclose(got, expected, atol=1e-13)
            assert got.sum() == pytest.approx(20., abs=2e-5)
        c = edit.replay(models, original, measurements={"actual0": BIT})
        destination = c.template, c.arrays
        undo = stage(destination, edit.learner, MergeStates("z", 1, 2), priors)
        for k in new:
            check_moments(undo.learner.params[k], original.params[k], 1e-13)
        save_bundle(tmp_path/"trial", *destination, learnables=edit.learner)
        restored = load_bundle(tmp_path/"trial")
        assert array_digest(restored.learnables.state_dict()) == array_digest(edit.learner.state_dict())
        tape = list(sequence([0, 1, None, 1], commands=[1, 1, 0, 0]))
        peer = replace(c, candidate_id="peer")
        scores = compare_predictions([c, peer], tape, clock=CONTROL, adapt=True, tol=1e-5)
        assert scores["peer"].status == "converged"
        assert scores["peer"].terms == scores[c.candidate_id].terms
        assert array_digest(original.state_dict()) == before
        assert array_digest(edit.learner.state_dict()) == array_digest(c.posterior)
        original.accumulate(engine, result)
        with pytest.raises(ValueError, match="stale"):
            edit.replay(models, original)


def test_split_is_a_warm_start_with_measurable_error_against_assigned_replay():
    model = _prior_mixture_template(regimes=1, dimension=1)
    t, a = model
    t.learnables["heads"] = LearnableSpec("heads", "component_niw", ("mean", "covariance"))
    prior = conj.NIW(np.zeros(1), 1., np.eye(1), 3.)
    both = fitted(prior, np.array([[-2.], [2.]]))
    learner = learned(model, {"heads": [prior]}, {"heads": [both]})
    split = stage(model, learner, SplitState("selector", 0), {"heads": [prior]*2})
    record = split.learner.params["heads"]
    replay = FAMILIES["component_niw"].as_params([fitted(prior, np.array([[x]])) for x in (-2., 2.)])
    np.testing.assert_array_equal(record["mu"], [[0.], [0.]])
    np.testing.assert_array_equal(record["psi"], [[[5.]], [[5.]]])
    np.testing.assert_array_equal(np.abs(record["mu"] - replay["mu"]), [[1.], [1.]])
    np.testing.assert_array_equal(record["psi"] - replay["psi"], [[[2.]], [[2.]]])
    c = split.replay({"p": model}, learner)
    back = stage((c.template, c.arrays), split.learner, MergeStates("selector", 0, 1), {"heads": [prior]})
    check_moments(back.learner.params["heads"], learner.params["heads"], 1e-14)


@pytest.mark.parametrize("root", [False, True])
def test_affine_edit_replays_correlated_design_without_losing_the_intercept(root):
    t, a = gaussian_tree()
    family = "sqrt_mniw" if root else "mniw"
    t.learnables["z"] = LearnableSpec("z", family, ("z/matrix", "z/offset", "z/cov"))
    data = np.random.default_rng(101).normal(size=(100, 5))
    data[:, :2] += data[:, 2:4] * 2 + data[:, 4:]
    data[:, 2] += data[:, 4] * .9
    def prior(d):
        p = conj.MNIW(np.ones((2, d+1))*.2, np.eye(d+1), np.eye(2), 4.)
        return conj.SquareRootMNIW.from_dense(p) if root else p
    old, dest = prior(3), prior(2)
    source = learned((t, a), {"z": old}, {"z": fitted(old, data)})
    edit = stage((t, a), source, PruneGaussianInput("z", "x1"), {"z": dest}, reserve=True)
    replay = FAMILIES[family].as_params(fitted(dest, data[:, :-1]))
    check_moments(edit.learner.params["z"], replay, 2e-12)


@pytest.mark.parametrize("root", [False, True])
def test_component_regression_merge_preserves_joint_information_for_tied_sources(root):
    t, a, _ = _mixture_template(20, 1)
    name = "neutral_dynamics"
    family = "component_sqrt_mniw" if root else "component_mniw"
    t.learnables[name] = replace(t.learnables[name], family=family, semantic_identity=None)
    old = regression(1, np.float64, root)
    rng = np.random.default_rng(12)
    batches = rng.normal(size=(20, 5, 2))
    batches[:, :, 0] += 1.7*batches[:, :, 1]
    post = [fitted(old, data) for data in batches]
    learner = learned((t, a), {name: [old]*20}, {name: post})
    op = MergeStates("outer/source_a/selector", 17, 3)
    edit = stage((t, a), learner, op, {name: [old]*19})
    post[17] = fitted(old, np.concatenate([batches[17], batches[3]]))
    del post[3]
    check_moments(edit.learner.params[name], FAMILIES[family].as_params(post), 1e-12)


def test_invalid_or_mass_losing_migrations_leave_original_parameters_and_key_untouched(tmp_path):
    t, a = _windows(1, learn=("A",))(past=1, steps=1)
    engine = Engine(compile_template(t, arrays=a))
    learner = Learnables(engine, {"A": np.ones((2, 2))})
    result = engine.run(engine.bind_data(engine.init_state(), {"actual0": 1, "applied": 0}), 50)
    learner.accumulate(engine, result)
    save_bundle(tmp_path/"live", t, a, learnables=learner)
    colony = Colony()
    bundle = load_bundle(tmp_path/"live")
    iid = colony.spawn_bundle(bundle, mu3_key=jax.random.key(10))
    learner = colony.learnables(iid)
    live = colony.instances[iid].state
    original = (array_digest(learner.state_dict()), array_digest(bundle.arrays),
                jax.random.key_data(colony.mu3_key_cursor(iid)).copy())
    for op, priors in [(SplitState("z", 0), {}), (SplitState("z", 1), {"A": np.zeros((2, 3))}),
                       (PruneState("z", 1), {"A": np.ones((2, 1))})]:
        bad = propose_learned("p", {"p": (bundle.template, bundle.arrays)}, op, learner, priors=priors)
        assert isinstance(bad, RejectedEdit)
        assert array_digest(colony.learnables(iid).state_dict()) == original[0]
        assert array_digest(bundle.arrays) == original[1] and colony.instances[iid].state is live
        np.testing.assert_array_equal(jax.random.key_data(colony.mu3_key_cursor(iid)), original[2])


def test_growth_threshold_uses_learned_gaussian_parameters_and_birth_begins_at_its_prior():
    model = _prior_mixture_template(regimes=2, dimension=1)
    t, a = model
    t.learnables["emit"] = LearnableSpec("emit", "component_niw", ("mean", "covariance"))
    original = [conj.NIW(np.array([10.+i]), 1., np.eye(1), 4.) for i in range(2)]
    source = learned(model, {"emit": original})
    birth = AddRegime("selector", np.array([10.]), np.eye(1), .25, -5.)
    priors = {"emit": [*original, conj.NIW(np.zeros(1), 2., np.eye(1), 4.)]}
    rejection = propose_learned("p", {"p": model}, birth, source, priors=priors)
    assert rejection.code == "existing_regime"
    edit = stage(model, source, replace(birth, observation=np.zeros(1)), priors)
    np.testing.assert_array_equal(edit.learner.params["emit"]["mu"][:, 0], [10., 11., 0.])
    assert edit.learner.params["emit"]["kappa"][-1] == 2.
    edit.learner.params["emit"]["mu"][-1] = 5.
    with pytest.raises(ValueError, match="stale"):
        edit.replay({"p": model}, source)
    np.testing.assert_array_equal(a["mean"][:, 0], [0., .25])


def test_unrecoverable_change_hazard_and_impossible_perturbations_require_replay():
    t, a = _windows(1, learn=("B",))(past=1, steps=1)
    t.learnables["B"] = replace(t.learnables["B"], change_hazard=.2)
    source = learned((t, a), {"B": 8*a["B"]})
    refused = propose_learned("p", {"p": (t, a)}, SplitState("z", 0), source,
                              priors={"B": np.ones((2, 3, 3))})
    assert isinstance(refused, RejectedEdit) and "replay" in refused.detail
    t, a = _windows(1, learn=("A",))(past=1, steps=1)
    source = learned((t, a), {"A": 8*a["A"]}, {"A": 8*a["A"] + 1})
    op = SplitState("z", 0, emissions=([0., 1.], [0., 1.]))
    refused = propose_learned("p", {"p": (t, a)}, op, source, priors={"A": np.ones((2, 3))})
    assert isinstance(refused, RejectedEdit) and "learned reading" in refused.detail
