"""Action inference for switching affine Gaussian planning chains."""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from cffg.vm.hybrid_goal_chain import extract_chain, shared_dynamics
from cffg.vm.hybrid_goal_likelihood import (
    constant_goal_log_density, log_integral, observe, pullback, unit,
)
from cffg.vm.runtime_types import RunStatus, SolverDispatch


_AUTO_EXACT_PATHS = 64
_DEFAULT_MAX_PATHS = 4096


class PathLimitExceeded(ValueError):
    """The current live action paths exceed the exact enumeration budget."""

    def __init__(self, count, limit, mode):
        self.path_count = count
        reason = ". Paired inference requires shared A and Q across live actions" if mode == "auto" else ""
        super().__init__(f"{count} supported action paths exceed max_paths={limit}{reason}")


@dataclass(frozen=True)
class HybridGoalPlan:
    """Detached host readouts. Energies and joint action-path entropy are in nats."""

    mode: ClassVar[str] = "exact"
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


@dataclass(frozen=True)
class PairedHybridGoalPlan:
    """Host marginals and variational energies of a first-order Markov action law."""

    mode: ClassVar[str] = "paired"
    log_evidence: ClassVar[None] = None
    action_probabilities: dict[str, np.ndarray]
    action_log_probabilities: dict[str, np.ndarray]
    path_count: int
    pair_probabilities: dict[tuple[str, str], np.ndarray]
    expected_goal_nll: float
    expected_action_nll: float
    path_entropy: float
    free_energy: float
    sweeps: int
    converged: bool
    trace: tuple[float, ...]
    clique_width: int = 2
    clique_probabilities: dict[tuple[str, ...], np.ndarray] = field(default_factory=dict)

    @property
    def status(self) -> RunStatus:
        return RunStatus.CONVERGED if self.converged else RunStatus.BUDGET_EXHAUSTED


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


def chain_dispatch(mode, plan):
    exact = plan.mode == "exact"
    reason = "explicit solver"
    if mode == "auto":
        if not exact:
            reason = "above the exact cutoff or budget, live actions share A and Q"
        elif plan.path_count > _AUTO_EXACT_PATHS:
            reason = "paired unavailable because live actions differ in A or Q"
        else:
            reason = f"within budget and exact cutoff {_AUTO_EXACT_PATHS}"
    return SolverDispatch(mode, plan.mode, "exact" if exact else "variational",
                          f"{plan.path_count} supported action paths: {reason}")


def _plan(chain, path_count):
    stages = chain.stages
    support = [np.flatnonzero(np.isfinite(stage.log_prior)) for stage in stages]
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


def _budget(value, name, minimum):
    if not isinstance(value, (bool, np.bool_)):
        try:
            count = operator.index(value)
        except TypeError:
            pass
        else:
            if count >= minimum:
                return count
    raise ValueError(f"{name} must be an integer >= {minimum}")


def plan_hybrid(arena, state, *, mode="auto", max_paths=None, max_sweeps=None, clique_width=2):
    """Choose a supported solver using the supplied state's live action paths."""
    clique_width = _budget(clique_width, "clique_width", 2)
    if clique_width > 4:
        raise ValueError("clique_width must be 2, 3 or 4")
    if mode == "exact" and clique_width != 2:
        raise ValueError("clique_width applies to variational planning")
    if mode not in ("auto", "paired", "exact"):
        raise ValueError("mode must be 'auto', 'paired' or 'exact'")
    if mode == "paired" and max_paths is not None:
        raise ValueError("max_paths limits exact enumeration")
    if mode == "exact" and max_sweeps is not None:
        raise ValueError("max_sweeps limits paired inference")
    path_limit = _DEFAULT_MAX_PATHS if max_paths is None else _budget(max_paths, "max_paths", 1)
    sweep_limit = 128 if max_sweeps is None else _budget(max_sweeps, "max_sweeps", 0)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            chain = extract_chain(arena, state)
            paths = math.prod(int(np.isfinite(s.log_prior).sum()) for s in chain.stages)
            if not paths:
                raise ValueError("a hybrid selector has no supported actions")
            small = paths <= min(path_limit, _AUTO_EXACT_PATHS)
            if mode == "exact" or mode == "auto" and (small or not shared_dynamics(chain)):
                if paths > path_limit:
                    raise PathLimitExceeded(paths, path_limit, mode)
                return _plan(chain, paths)
            from cffg.vm.hybrid_goal_paired import solve_paired

            return solve_paired(chain, sweep_limit, clique_width, paths)
    except (OverflowError, np.linalg.LinAlgError) as error:
        raise FloatingPointError("hybrid goal calculation is numerically unresolved") from error
