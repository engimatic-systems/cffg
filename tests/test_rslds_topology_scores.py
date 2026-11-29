"""Analytic and synthetic oracles for the external rSLDS topology scorer."""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit, logsumexp

from cffg.core.recurrence_tree import Gate, RecurrenceOwners, RecurrenceTree


SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "rslds_topology_scores.py"
spec = importlib.util.spec_from_file_location("rslds_topology_scores", SCRIPT)
scores = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scores)


@pytest.mark.parametrize("leaves", [(1, 3, 2, 0), (2, 1, 0, 3), (3, 2, 0, 1)])
def test_gate_paths_use_serialized_labels_and_source_owner_rows(leaves):
    tree = RecurrenceTree((Gate("right", leaves[2], leaves[3]), Gate("root", "left", "right"),
                           Gate("left", leaves[0], leaves[1])))
    owners = RecurrenceOwners(((1, 0, 2), (2, 1, 0), (0, 1, 2), (2, 2, 1)))
    slopes = np.array([[0.25, -1.0], [-2.0, 0.5], [1.5, 0.75]])
    intercepts = np.array([0.4, -0.2, -0.3])
    states = np.array([[0.0, 1.0], [1.0, -2.0], [2.0, 1.0], [1.0, 1.0]])
    sources = np.array([3, 2, 1, 0])
    log_mass = scores.transition_log_probabilities(states, sources, slopes, intercepts, tree, owners)
    expected = np.zeros((4, 4))
    for i, (state, source) in enumerate(zip(states, sources, strict=True)):
        logits = slopes @ state + intercepts
        root, left, right = expit(logits[list(owners.indices[source])])
        expected[i, list(leaves)] = (root * left, root * (1 - left), (1 - root) * right, (1 - root) * (1 - right))
    np.testing.assert_allclose(log_mass, np.log(expected), atol=1e-13)


def test_decision_list_retains_extreme_log_mass_at_k32():
    tree = RecurrenceTree.decision_list(32)
    offsets = np.full((32, 31), 1000.0)
    offsets[31] = -1000.0
    log_mass = scores.transition_log_probabilities(np.zeros((2, 1)), [0, 31], np.zeros((32, 31, 1)),
                                                  offsets, tree, RecurrenceOwners.source_specific(32))
    assert np.isfinite(log_mass).all()
    assert log_mass[0, -1] == -31000.0
    assert log_mass[1, 0] == -1000.0
    np.testing.assert_allclose(logsumexp(log_mass, axis=1), 0.0)


def linear_model(k):
    return dict(initial_state_mean=[0.0], initial_state_covariance=[[0.7]],
                initial_regime_probability=np.full(k, 1 / k),
                dynamics_matrix=np.full((k, 1, 1), 0.82), dynamics_offset=np.full((k, 1), 0.2),
                dynamics_covariance=np.full((k, 1, 1), 0.2**2), emission_matrix=[[1.2]],
                emission_offset=[-0.1], emission_covariance=[[0.4**2]],
                recurrence_weights=np.zeros((k - 1, 1)), recurrence_offsets=np.zeros(k - 1))


def test_conditional_gaussian_filter_matches_kalman_oracle_and_replicate_units():
    # The components have identical dynamics, so this switching model has an exact scalar KF.
    y = np.array([1.4, 0.5, -0.15, 0.2, 0.25, 0.5])
    mean, variance = 0.0, 0.7
    exact_scores, exact_states = [], []
    for t, obs in enumerate(y):
        if t:
            mean = 0.82 * mean + 0.2
            variance = 0.82**2 * variance + 0.2**2
        error = obs - (1.2 * mean - 0.1)
        innovation = 1.2**2 * variance + 0.4**2
        exact_scores.append(-0.5 * (math.log(2 * math.pi * innovation) + error**2 / innovation))
        gain = variance * 1.2 / innovation
        mean += gain * error
        variance *= 1 - gain * 1.2
        exact_states.append(mean)
    result = scores.score_suffix(linear_model(2), RecurrenceTree.balanced(2), RecurrenceOwners.source_tied(2),
                                 y[:, None], train_steps=2, particles=8192, seeds=[31, 32, 33, 34])
    steps = np.array(result["replicate_step_log_likelihood"])
    np.testing.assert_allclose(steps.mean(axis=0), exact_scores[2:], atol=0.022)
    np.testing.assert_allclose(np.squeeze(result["filtered_state_mean"]), exact_states[2:], atol=0.012)
    np.testing.assert_allclose(np.sum(result["filtered_regime_probability"], axis=1), 1)
    np.testing.assert_allclose(result["replicate_mean_log_likelihood"], steps.mean(axis=1))
    assert result["mean_log_likelihood"] == pytest.approx(steps.mean())
    assert result["mcse"] == pytest.approx(steps.mean(axis=1).std(ddof=1) / 2)
    json.dumps(result, allow_nan=False)


def test_next_regime_selects_dynamics_and_exact_zero_initial_support():
    model = linear_model(2)
    model.update(initial_regime_probability=[1.0, 0.0], dynamics_matrix=np.zeros((2, 1, 1)),
                 dynamics_offset=[[-4.0], [4.0]], dynamics_covariance=np.full((2, 1, 1), 0.01**2),
                 recurrence_weights=np.zeros((2, 1, 1)), recurrence_offsets=[[-1000.0], [1000.0]])
    result = scores.score_suffix(model, RecurrenceTree.decision_list(2), None, [[0.0], [4.7], [-4.9]],
                                 train_steps=1, particles=128, seeds=[7])
    np.testing.assert_array_equal(result["filtered_regime_probability"], [[0, 1], [1, 0]])
    np.testing.assert_allclose(result["filtered_state_mean"], [[4], [-4]], atol=0.01)
    assert result["mcse"] is None


def test_paired_draws_keep_equivalent_gaussian_trajectories_equal_when_modes_differ():
    model = linear_model(4)
    model["recurrence_offsets"] = np.array([-1000, 1000, 1000])
    observations = [[1.5], [0.5], [0.0], [1.0]]
    outputs = [scores.score_suffix(model, tree, RecurrenceOwners.source_tied(4), observations,
                                   train_steps=2, particles=64, seeds=[100, 101])
               for tree in (RecurrenceTree.decision_list(4), RecurrenceTree.balanced(4))]
    assert outputs[0]["filtered_regime_probability"] != outputs[1]["filtered_regime_probability"]
    for key in ("filtered_state_mean", "replicate_step_log_likelihood"):
        np.testing.assert_array_equal(outputs[0][key], outputs[1][key])


def test_calibration_leaves_unseen_and_zero_overlap_labels_unmapped():
    # In the optimal assignment inferred 1 beats 0 for true 0, and inferred 2 favors true 2.
    a, b = np.repeat([0, 1, 2, 2], [9, 10, 8, 9]), np.repeat([0, 0, 1, 2], [9, 10, 8, 9])
    train = np.random.default_rng(55).normal(size=(len(a), 2))
    test = np.array([[1, 2], [2, -1], [0, 5], [-1, 1], [2, -2]])
    matrix = np.array([[0.5, 3.0], [-2.0, 1.5]])
    offset = np.array([-0.25, 1.0])
    observed = train @ matrix + offset
    aligned_test = test @ matrix + offset
    predicted = np.eye(4)[[1, 2, 0, 3, 2]]
    result = scores.calibration_metrics(train, np.eye(4)[a], observed, b,
                                        test, predicted, aligned_test, [0, 2, 1, 3, 0])
    assert result["label_map"] == [-1, 0, 2, -1]
    assert result["train_inferred_counts"] == [9, 10, 17, 0]
    assert result["train_true_counts"] == [19, 8, 9, 0]
    assert result["regime_accuracy"] == 2 / 5
    assert result["test_label_coverage"] == result["test_true_label_coverage"] == 3 / 5
    assert result["latent_rmse"] < 1e-12
    altered_truth = scores.calibration_metrics(train, np.eye(4)[a], observed, b,
                                               test, predicted, aligned_test + 2, [1, 3, 0, 2, 1])
    assert altered_truth["label_map"] == result["label_map"]
    assert altered_truth["affine_matrix"] == result["affine_matrix"]
    assert altered_truth["latent_rmse"] == pytest.approx(2.0)
    json.dumps(result, allow_nan=False)


def test_improper_covariance_empty_support_and_duplicate_replicates_are_refused():
    model = linear_model(2)
    tree, owners = RecurrenceTree.decision_list(2), RecurrenceOwners.source_tied(2)
    for changes, seeds, match in [
        ({"initial_state_covariance": [[0.0]]}, [1], "positive definite"),
        ({"initial_regime_probability": [0, 0]}, [1], "nonempty support"),
        ({}, [1, 1], "distinct"),
    ]:
        with pytest.raises(ValueError, match=match):
            scores.score_suffix({**model, **changes}, tree, owners, [[0.0], [0.1]],
                                train_steps=1, particles=32, seeds=seeds)


def test_soft_alignment_can_disagree_with_hard_overlap():
    truth = np.repeat([0, 1], 4)
    prob = np.array([[0.51, 0.48, 0.01]] * 3 + [[0.01, 0.98, 0.01]]
                    + [[0.48, 0.51, 0.01]] * 3 + [[0.98, 0.01, 0.01]])
    x = np.arange(8)[:, None]
    result = scores.calibration_metrics(x, prob, x, truth, x[:3], np.eye(3), x[:3], [1, 0, 2])
    assert result["train_label_overlap"] == [[3, 1, 0], [1, 3, 0], [0, 0, 0]]
    np.testing.assert_allclose(result["train_soft_overlap"], [[1.54, 2.42, 0], [2.42, 1.54, 0], [0.04, 0.04, 0]])
    assert result["label_map"] == [1, 0, -1]
    assert result["regime_accuracy"] == result["test_label_coverage"] == 2 / 3
