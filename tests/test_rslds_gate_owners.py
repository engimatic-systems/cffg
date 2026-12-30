"""Compact recurrence owners in observed-only rSLDS initialization and learning."""

from dataclasses import replace

import jax
import numpy as np
import pytest
from scipy.special import expit

from cffg.core.recurrence_tree import RecurrenceOwners, RecurrenceTree
from cffg.vm.engine import RunStatus
from cffg.models import (
    PCAARHMMInitializer,
    RSLDSInitialization,
    fit_rslds,
    vague_rslds_fit_priors,
)
from cffg.models.rslds import rslds, vague_rslds_learning
from cffg.models.rslds_coordinate import transition_probabilities


def test_pca_initializer_pools_branch_counts_before_computing_shared_logits(monkeypatch):
    labels = np.array([1, 0, 3, 1, 0, 2, 2, 2])
    monkeypatch.setattr("cffg.models.rslds_init._transition_kmeans", lambda *args: labels)
    tree = RecurrenceTree.balanced(4)
    owners = RecurrenceOwners(((0, 1, 2), (0, 1, 2), (0, 3, 4), (0, 3, 4)))
    model = PCAARHMMInitializer(transition_pseudocount=0.5)(
        np.arange(9, dtype=np.float32)[:, None], regimes=4, latent_dimension=1,
        recurrence_tree=tree, recurrence_owners=owners, key=jax.random.key(8),
    )
    # The initializer prepends the first cluster label as the first source.
    counts = np.full((4, 4), 0.5)
    np.add.at(counts, (np.r_[labels[0], labels[:-1]], labels), 1)
    first, second = counts[:2].sum(axis=0), counts[2:].sum(axis=0)
    expected = [
        np.log(counts[:, :2].sum() / counts[:, 2:].sum()),
        np.log(first[0] / first[1]), np.log(first[2] / first[3]),
        np.log(second[0] / second[1]), np.log(second[2] / second[3]),
    ]
    np.testing.assert_allclose(model.recurrence_offsets, expected, atol=2e-7, rtol=0)
    np.testing.assert_array_equal(model.recurrence_weights, np.zeros((5, 1)))
    assert model.recurrence_offsets.dtype == np.float32
    template, arrays = rslds(3, **model.arrays(), recurrence_tree=tree, recurrence_owners=owners)
    for name in ("switch1", "switch2"):
        assert template.factors[name].recurrence_tree == tree
        assert template.factors[name].recurrence_owners == owners
    assert arrays["recurrence_weights"].shape == (owners.count, 1)
    gather = np.asarray(owners.indices)
    with pytest.raises(ValueError, match="recurrence_weights must have shape"):
        rslds(
            3, **{**arrays, "recurrence_weights": arrays["recurrence_weights"][gather]},
            recurrence_tree=tree, recurrence_owners=owners,
        )
    slopes = np.linspace(-0.4, 0.8, owners.count)[:, None]
    states = np.array([[-0.5], [1.2]])
    rows = transition_probabilities(
        states, slopes, model.recurrence_offsets, recurrence_tree=tree, recurrence_owners=owners,
    )
    for source, indices in enumerate(gather):
        points = {
            "recurrence_weights": slopes[indices],
            "recurrence_offsets": model.recurrence_offsets[indices],
        }
        np.testing.assert_allclose(
            rows[:, source], _leaf_probabilities(points, states, balanced=True)
        )


def _initialize(
    observations, *, regimes, latent_dimension, key, recurrence_tree, recurrence_owners
):
    assert regimes == recurrence_tree.cardinality == 4 and latent_dimension == 1
    assert recurrence_owners == RecurrenceOwners.source_tied(4)
    return RSLDSInitialization(
        dynamics_matrix=np.full((4, 1, 1), 0.3),
        dynamics_offset=np.array([0.1, -0.05, 0.2, -0.15])[:, None],
        dynamics_covariance=np.ones((4, 1, 1)),
        recurrence_weights=np.array([[0.4], [-0.2], [0.3]]),
        recurrence_offsets=np.array([-0.7, 0.2, 0.4]),
        emission_matrix=np.ones((1, 1)),
        emission_offset=np.zeros(1), emission_covariance=np.eye(1),
        initial_state_mean=np.array([0.1]), initial_state_covariance=np.eye(1),
        initial_regime_probability=np.array([0.4, 0.3, 0.2, 0.1]),
    )


def _leaf_probabilities(points, states, balanced):
    q = expit(states @ points["recurrence_weights"].T + points["recurrence_offsets"])
    root, left, right = q.T
    if balanced:
        cols = root * left, root * (1 - left), (1 - root) * right, (1 - root) * (1 - right)
    else:
        tail = (1 - root) * (1 - left)
        cols = root, (1 - root) * left, tail * right, tail * (1 - right)
    return np.column_stack(cols)


@pytest.mark.parametrize(
    "tree", [RecurrenceTree.decision_list(4), RecurrenceTree.balanced(4)],
    ids=["decision_list", "balanced"],
)
def test_tied_fit_evaluates_declared_transition_and_installs_compact_posterior(tree):
    owners = RecurrenceOwners.source_tied(4)
    layout = dict(recurrence_tree=tree, recurrence_owners=owners)
    observations = np.array([[0.5], [-0.15], [0.8]])
    result = fit_rslds(
        observations, regimes=4, latent_dimension=1, initializer=_initialize,
        priors=vague_rslds_fit_priors(4, 1, 1, recurrence_strength=1.0, **layout),
        max_outer_iterations=1, max_inner_iterations=160, inner_tolerance=1e-7,
        key=jax.random.key(42), **layout,
    )
    assert result.status is RunStatus.BUDGET_EXHAUSTED, result.error
    assert result.inner_status is RunStatus.CONVERGED
    first, terminal = result.phases
    assert first.coordinate_replaced and result.returned_coordinate == terminal.evaluated_coordinate
    assert first.runtime_residual.maximum == result.residuals[0]
    assert np.isfinite(first.legacy_fixed_point_residual)

    # The identity emission makes the unshifted observations the latent probe points.
    balanced = not tree.is_decision_list()
    before = _leaf_probabilities(result.initialization.arrays(), observations, balanced)
    after = _leaf_probabilities(result.parameters, observations, balanced)
    assert first.functional_transition_residual.maximum == pytest.approx(
        np.max(np.abs(after - before))
    )
    model = result.model_posterior
    assert model.recurrence.owners == owners
    assert model.recurrence_tree == tree
    other_tree = RecurrenceTree.decision_list(4) if balanced else RecurrenceTree.balanced(4)
    with pytest.raises(ValueError, match="different trees"):
        replace(model, recurrence_tree=other_tree).state_dict(result.engine)
    assert model.recurrence.eta.shape == (3, 2)
    points = model.parameter_arrays()
    np.testing.assert_allclose(points["recurrence_weights"], result.parameters["recurrence_weights"])
    np.testing.assert_allclose(points["recurrence_offsets"], result.parameters["recurrence_offsets"])
    installed = model.install(result.engine, result.engine.init_state())
    targets = result.learnables.plans["recurrence"].targets
    assert len({(target.key, target.index) for target in targets}) == 2
    for target in targets:
        np.testing.assert_allclose(installed.params[target.key], result.state.params[target.key])
        np.testing.assert_allclose(installed.params[target.key][target.index], points[target.blob])

    # Continue from the returned posterior on a second observed sequence.
    next_state = result.engine.bind_data(installed, {f"y{i}": -y for i, y in enumerate(observations)})
    next_run = result.engine.run(next_state, 160, tol=1e-7)
    assert next_run.status is RunStatus.CONVERGED
    updated = model.update(result.engine, next_run)
    assert updated.recurrence.owners == owners
    assert updated.recurrence_tree == tree
    assert np.all(updated.recurrence.precision[:, -1, -1] > model.recurrence.precision[:, -1, -1])


def test_fit_rejects_different_owner_identity_even_at_equal_shape():
    declared = RecurrenceOwners.source_tied(4)
    other = RecurrenceOwners(((2, 0, 1),) * 4)
    assert vague_rslds_learning(4, 1, recurrence_owners=declared).recurrence.owners == declared
    with pytest.raises(ValueError, match="recurrence prior ownership"):
        fit_rslds(
            np.zeros((3, 1)), regimes=4, latent_dimension=1, initializer=_initialize,
            priors=vague_rslds_fit_priors(4, 1, 1, recurrence_owners=other),
            recurrence_owners=declared, max_outer_iterations=1, key=jax.random.key(7),
        )
