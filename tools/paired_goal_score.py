"""Adapt the retained affine research fixture to the production paired planner."""

import numpy as np

from cffg.vm.hybrid_goal_chain import GaussianGoal, HybridGoalChain, HybridGoalStage
from cffg.vm.hybrid_goal_paired import PairedGoalScore as _PairedGoalScore, solve_paired


def _chain(data, goals):
    habit = np.asarray(data["habit"])
    if habit.ndim != 1 or not np.isfinite(habit).all() or (habit < 0).any():
        raise ValueError("expected finite nonnegative action probabilities")
    prior = habit.astype(float)
    if not len(prior) or abs(prior.sum() - 1) > 8 * np.finfo(habit.dtype).eps:
        raise ValueError("expected a normalized action prior")
    prior /= prior.sum()
    logs = np.full(prior.shape, -np.inf)
    np.log(prior, where=prior > 0, out=logs)

    # The research fixture uses the same model and habit at each step and
    # always computes in host float64, including for float32 source arrays.
    matrices, offsets, covariances = (np.asarray(data[k], dtype=float) for k in ("A", "b", "Q"))
    projection, bias, noise = (np.asarray(data[k], dtype=float) for k in ("C", "offset", "R"))
    goals = np.asarray(goals, dtype=float)
    if goals.ndim == 1:
        goals = goals[:, None]
    if goals.ndim != 2 or not len(goals) or goals.shape[1] != len(noise):
        raise ValueError("expected at least one goal vector of the observation dimension")
    stages = tuple(
        HybridGoalStage(f"z{t}", logs, matrices, offsets, covariances,
                        (GaussianGoal(projection, bias, noise, goal),))
        for t, goal in enumerate(goals)
    )
    return HybridGoalChain(np.asarray(data["m0"], dtype=float), np.asarray(data["P0"], dtype=float),
                           stages, ())


class PairedGoalScore(_PairedGoalScore):
    """Construct the production scorer from the benchmark's original arguments."""

    def __init__(self, data, goals):
        super().__init__(_chain(data, goals))

    def readouts(self, kernels):
        probabilities, _, adjacent = self._readouts(kernels)
        marginals = np.stack([probabilities[name] for name in self.selectors])
        pairs = [adjacent[a, b] for a, b in zip(self.selectors, self.selectors[1:])]
        k = marginals.shape[1]
        return marginals, np.asarray(pairs).reshape(-1, k, k)


def score(data, goals, initial, transitions):
    """Score a supplied Markov law. Unreachable rows may be zero."""
    chain = _chain(data, goals)
    model = _PairedGoalScore(chain)
    live = np.isfinite(chain.stages[0].log_prior)
    k = len(live)
    initial = np.asarray(initial)
    transitions = np.asarray(transitions)
    shape = (len(chain.stages) - 1, k, k)
    if shape[0] == 0 and transitions.shape == (0,):
        transitions = transitions.reshape(shape)
    if initial.shape != (k,) or transitions.shape != shape:
        raise ValueError("expected an initial vector and one transition matrix per adjacent pair")
    kernels = []
    reachable = np.ones(1, dtype=bool)
    for rows in (initial[None, :], *transitions):
        tolerance = 32 * np.finfo(np.result_type(rows.dtype, np.float32)).eps
        rows = rows.astype(float)
        if not np.isfinite(rows).all() or (rows < 0).any():
            raise ValueError("action probabilities must be finite and nonnegative")
        sums = rows.sum(axis=1)
        if ((rows[reachable][:, ~live] > 0).any()
                or np.any(abs(sums[reachable] - 1) > tolerance)
                or np.any((sums != 0) & (abs(sums - 1) > tolerance))):
            raise ValueError("invalid action support or normalization")
        selected = (rows if not kernels else rows[live])[:, live]
        # An unreachable row may put mass on an action outside the habit.
        # Leave it unspecified after removing those columns.
        selected[~(reachable if not kernels else reachable[live])] = 0
        selected_sums = selected.sum(axis=1, keepdims=True)
        selected = np.divide(selected, selected_sums, where=selected_sums > 0,
                             out=np.zeros_like(selected))
        kernels.append(selected)
        reachable = np.any(rows[reachable] > 0, axis=0)
    return model.energy(kernels)


def solve(data, goals, *, max_sweeps=128):
    chain = _chain(data, goals)
    plan = solve_paired(chain, max_sweeps)
    selectors = [stage.selector for stage in chain.stages]
    probabilities = [plan.action_probabilities[name].tolist() for name in selectors]
    pairs = [plan.pair_probabilities[a, b].tolist() for a, b in zip(selectors, selectors[1:])]
    return dict(first=probabilities[0], probabilities=probabilities, pairs=pairs,
                free_energy=plan.free_energy, sweeps=plan.sweeps, converged=plan.converged,
                trace=list(plan.trace))
