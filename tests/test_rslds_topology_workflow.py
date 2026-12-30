"""Balanced recurrence through the public rSLDS builder, inference and fit."""

import jax
import numpy as np
import pytest
from scipy.special import logit

from cffg.vm.bundle import load_bundle, save_bundle
from cffg.compiler import compile_template
from cffg.core.recurrence_tree import Gate, RecurrenceOwners, RecurrenceTree
from cffg.core.serialize import from_json, structure_hash, to_json
from cffg.vm.engine import Engine, RunStatus
from cffg.vm.learn import Learnables
from cffg.models import PCAARHMMInitializer, fit_rslds, rslds, vague_rslds_fit_priors
from test_rslds_fit import _observations


def _fixed_model(tree):
    # With regime-independent dynamics and zero gate slopes, conditioning on
    # the Gaussian observations leaves the exact categorical transition intact.
    root, left, right = logit([0.8, 0.3, 0.6])
    return rslds(
        n_steps=2,
        dynamics_matrix=np.full((4, 1, 1), 0.4),
        dynamics_offset=np.full((4, 1), 0.1),
        dynamics_covariance=np.full((4, 1, 1), 0.7),
        recurrence_weights=np.zeros((4, 3, 1)),
        recurrence_offsets=np.array([
            [root, left, right],
            [root, -left, right],
            [-root, right, left],
            [-root, -right, -left],
        ]),
        emission_matrix=np.eye(1),
        emission_covariance=np.array([[0.4]]),
        initial_state_mean=np.array([-0.2]),
        initial_state_covariance=np.array([[0.8]]),
        initial_regime_probability=np.array([0.1, 0.4, 0.2, 0.3]),
        recurrence_tree=tree,
    )


def _infer(template, arrays, leaf_labels):
    engine = Engine(compile_template(template, arrays=arrays))
    observations = {"y0": np.array([0.2]), "y1": np.array([-0.7])}
    result = engine.run(engine.bind_data(engine.init_state(), observations), 160, tol=1e-9)
    state = result.require_converged()
    assert result.inner_status is RunStatus.CONVERGED
    assert np.isfinite(result.free_energies[-1])
    statistics = engine.gaussian_node_stats(state)
    for step, value in enumerate(observations.values()):
        emission = statistics[f"emission{step}"]
        assert emission["proper"] and emission["mask"]
        np.testing.assert_array_equal(emission["Syx"][:, -1], value)

    # Direct balanced-tree .pi from pypolyagamma 1.2.2 (0003d1be) at A=0.
    # test_tree_recurrence_runtime also covers the odd-cardinality convention.
    # Rows 1–3 exchange the child branches specified by the gate signs above.
    a, b, c, d = (0.24, 0.56, 0.12, 0.08)
    by_path = np.array([[a, b, c, d], [b, a, c, d], [c, d, a, b], [d, c, b, a]])
    expected = arrays["initial_regime_probability"][:, None] * by_path
    pair = engine.recurrence_pair_beliefs(state)["switch1"]
    assert pair["proper"]
    np.testing.assert_allclose(pair["pair_probability"][:, leaf_labels], expected, atol=1e-9, rtol=0)
    z = engine.marginals(state, edges=["z0", "z1"])
    np.testing.assert_allclose(z["z0"], expected.sum(axis=1), atol=1e-9, rtol=0)
    np.testing.assert_allclose(z["z1"][list(leaf_labels)], expected.sum(axis=0), atol=1e-9, rtol=0)
    return engine, result


def test_fixed_balanced_rslds_json_and_learning_bundle(tmp_path):
    tree = RecurrenceTree.balanced(4)
    leaf_labels = (0, 1, 2, 3)
    template, arrays = _fixed_model(tree)
    engine, baseline = _infer(template, arrays, leaf_labels)
    priors = vague_rslds_fit_priors(4, 1, 1, recurrence_tree=tree)
    learner = Learnables(engine, priors=priors.learning_priors())
    path = tmp_path / "balanced.cffgz"
    save_bundle(path, template, arrays, learnables=learner)
    loaded = load_bundle(path)
    assert loaded.resumable
    assert loaded.arrays.keys() == arrays.keys()
    for name, value in arrays.items():
        np.testing.assert_array_equal(loaded.arrays[name], value, strict=True)

    restored_models = ((from_json(to_json(template)), arrays), (loaded.template, loaded.arrays))
    for restored, values in restored_models:
        assert restored.factors["switch1"].recurrence_tree == tree
        assert structure_hash(restored) == structure_hash(template)
        restored_engine, result = _infer(restored, values, leaf_labels)
        assert restored_engine.schedule.fingerprint == engine.schedule.fingerprint
        assert result.termination_reason == baseline.termination_reason
        assert result.iterations == baseline.iterations
        np.testing.assert_array_equal(result.free_energies, baseline.free_energies)
        np.testing.assert_equal(restored_engine.bfe(result.state), engine.bfe(baseline.state))
        jax.tree.map(np.testing.assert_array_equal, result.state, baseline.state)


@pytest.mark.parametrize("labels", [(2, 0, 3, 1), (3, 2, 1, 0), (1, 3, 0, 2)])
def test_serialized_leaf_labels_control_rslds_destinations(labels):
    tree = RecurrenceTree((
        Gate("root", "left", "right"),
        Gate("left", labels[0], labels[1]),
        Gate("right", labels[2], labels[3]),
    ))
    template, arrays = _fixed_model(tree)
    _infer(from_json(to_json(template)), arrays, labels)


def test_observed_balanced_fit_updates_all_four_posteriors():
    # test_rslds_gate_owners checks the installed gate coefficients and a
    # second sequence. Fit all families here starting from observations alone.
    observations = _observations(8, dtype=np.float64)
    layout = {
        "recurrence_tree": RecurrenceTree.balanced(4),
        "recurrence_owners": RecurrenceOwners.source_tied(4),
    }
    priors = vague_rslds_fit_priors(4, 1, 2, recurrence_strength=1.0, **layout)
    result = fit_rslds(
        observations, regimes=4, latent_dimension=1, initializer=PCAARHMMInitializer(),
        priors=priors,
        max_outer_iterations=1, max_inner_iterations=160, inner_tolerance=1e-7,
        key=jax.random.key(42), **layout,
    )
    assert result.status is RunStatus.BUDGET_EXHAUSTED, result.error
    assert result.inner_status is RunStatus.CONVERGED
    assert result.returned_coordinate == result.phases[-1].evaluated_coordinate
    assert result.certified_coordinate is None
    model = result.model_posterior
    np.testing.assert_allclose((model.initial_alpha - priors.initial_alpha).sum(), 1.0)
    dynamics_mass = [
        post.nu - prior.nu for post, prior in zip(model.dynamics, priors.dynamics, strict=True)
    ]
    assert all(mass > 0 for mass in dynamics_mass)
    np.testing.assert_allclose(sum(dynamics_mass), len(observations) - 1)
    emission_mass = result.emission_posterior["nu"] - priors.emission.nu
    np.testing.assert_allclose(emission_mass, len(observations))
    assert np.all(model.recurrence.precision[:, -1, -1] > priors.recurrence.precision[:, -1, -1])
