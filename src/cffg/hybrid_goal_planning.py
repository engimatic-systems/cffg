"""Exact action posteriors for bounded switching affine Gaussian planning chains."""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass

import numpy as np

from cffg.hybrid_goal_chain import extract_chain
from cffg.hybrid_goal_likelihood import (
    constant_goal_log_density, log_integral, observe, pullback, unit,
)


@dataclass(frozen=True)
class HybridGoalPlan:
    """Detached host readouts. Energies and joint action-path entropy are in nats."""

    action_probabilities: dict[str, np.ndarray]
    action_log_probabilities: dict[str, np.ndarray]
    path_count: int
    log_evidence: float
    expected_goal_nll: float
    expected_action_nll: float
    path_entropy: float

    @property
    def free_energy(self) -> float:
        """Exact free energy of the conditioned model, equal to minus log evidence."""
        return -self.log_evidence


def _with_goals(likelihood, goals):
    for goal in goals:
        likelihood = observe(likelihood, *goal)
    return likelihood


def _separate_constants(goal_groups):
    # A state-independent reading can have a huge log density. Add it to
    # the evidence once, outside all comparisons between action paths.
    dependent = []
    constants = []
    for goals in goal_groups:
        group = []
        for goal in goals:
            if np.any(goal.matrix):
                group.append(goal)
            else:
                constants.append(constant_goal_log_density(goal.offset, goal.cov, goal.value))
        dependent.append(group)
    return dependent, math.fsum(constants)


def _plan(chain, max_paths):
    stages = chain.stages
    support = [np.flatnonzero(np.isfinite(stage.log_prior)) for stage in stages]
    path_count = 1
    for choices in support:
        path_count *= len(choices)
        if not path_count:
            raise ValueError("a hybrid selector has no supported actions")
        if path_count > max_paths:
            raise ValueError(f"supported action paths exceed max_paths={max_paths}")

    goals, common_log_density = _separate_constants(
        [chain.root_goals, *(stage.goals for stage in stages)]
    )
    # Each item is the likelihood of all future goals for one suffix of actions.
    suffixes = [unit(stages[-1].offsets.shape[-1])]
    log_priors = np.zeros(1)
    for index in reversed(range(len(stages))):
        stage, choices = stages[index], support[index]
        at_destination = [_with_goals(suffix, goals[index + 1]) for suffix in suffixes]
        suffixes = [
            pullback(suffix, stage.matrices[k], stage.offsets[k], stage.covariances[k])
            for k in choices
            for suffix in at_destination
        ]
        prior = np.asarray(stage.log_prior[choices], dtype=np.float64)
        log_priors = (prior[:, None] + log_priors).ravel()

    log_likelihoods = np.array([
        log_integral(_with_goals(suffix, goals[0]), chain.initial_mean, chain.initial_cov)
        for suffix in suffixes
    ])
    # Remove a common likelihood before adding the prior so a large negative
    # normalizer does not erase differences between action priors.
    anchor = log_likelihoods.max()
    relative = (log_likelihoods - anchor) + log_priors
    best = np.argmax(relative)
    maximum = relative[best]
    relative -= maximum
    # Absolute path scores must resolve their differences on the log-odds
    # scale. A rounded equality in extreme tails can otherwise hide even an
    # order-one action preference. Require half the working precision here.
    eps = np.finfo(log_likelihoods.dtype).eps
    score_roundoff = eps * np.maximum(abs(log_likelihoods[best]), abs(log_likelihoods))
    unresolved = score_roundoff > math.sqrt(eps) * np.maximum(1.0, abs(relative))
    unresolved[best] = False
    if np.any(unresolved):
        raise FloatingPointError("goal log densities cannot resolve competing action odds")
    log_sum = np.log(np.exp(relative).sum())
    log_posterior = relative - log_sum
    posterior = np.exp(log_posterior)
    log_evidence = math.fsum((common_log_density, anchor, maximum, log_sum))

    probabilities = {}
    log_probabilities = {}
    suffix_count = path_count
    for stage, choices in zip(stages, support, strict=True):
        suffix_count //= len(choices)
        # Paths are in chronological lexicographic order, with sparse labels
        # indexed by their position in choices. Keep underflowed live labels in log space.
        by_action = log_posterior.reshape(-1, len(choices), suffix_count)
        logs = np.full(len(stage.log_prior), -np.inf)
        logs[choices] = np.logaddexp.reduce(by_action, axis=(0, 2))
        log_probabilities[stage.selector] = logs
        probabilities[stage.selector] = np.exp(logs)

    return HybridGoalPlan(
        action_probabilities=probabilities,
        action_log_probabilities=log_probabilities,
        path_count=path_count,
        log_evidence=float(log_evidence),
        expected_goal_nll=float(-common_log_density - posterior @ log_likelihoods),
        expected_action_nll=float(posterior @ -log_priors),
        path_entropy=float(posterior @ -log_posterior),
    )


def plan_hybrid(arena, state, *, max_paths):
    """Evaluate live model parameters and bound observations without an iterative solve."""
    if isinstance(max_paths, (bool, np.bool_)):
        raise ValueError("max_paths must be a positive integer")
    try:
        budget = operator.index(max_paths)
    except TypeError as error:
        raise ValueError("max_paths must be a positive integer") from error
    if budget < 1:
        raise ValueError("max_paths must be a positive integer")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            return _plan(extract_chain(arena, state), budget)
    except (OverflowError, np.linalg.LinAlgError) as error:
        raise FloatingPointError("exact hybrid goal calculation is numerically unresolved") from error
