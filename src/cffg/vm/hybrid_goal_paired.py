"""Coordinate updates for a first-order Markov law over hybrid-chain actions."""

from __future__ import annotations

from dataclasses import dataclass
import math
import operator

import numpy as np
from scipy.special import softmax, xlogy

from cffg.vm.hybrid_goal_innovations import prepare
from cffg.vm.hybrid_goal_planning import PairedHybridGoalPlan


def _distribution(logits):
    result = softmax(logits, axis=-1)
    if not np.isfinite(result).all() or np.any(result == 0):
        raise FloatingPointError(
            "a live conditional action probability is out of range"
        )
    return result


def _conditional(log_prior, costs, magnitude):
    eps = np.finfo(np.float64).eps
    logits = log_prior - (costs - costs.min(axis=1, keepdims=True))
    best = np.argmax(logits, axis=1)[:, None]
    relative = logits - np.take_along_axis(logits, best, axis=1)
    error = eps * (magnitude + np.take_along_axis(magnitude, best, axis=1))
    # Large common scores can erase an order-one relative preference.
    unresolved = error > np.sqrt(eps) * np.maximum(1.0, abs(relative))
    np.put_along_axis(unresolved, best, False, axis=1)
    if np.any(unresolved):
        raise FloatingPointError(
            "paired goal costs cannot resolve competing action odds"
        )
    return _distribution(relative)


def _mix(previous, kernel):
    pairs = previous[:, None] * kernel
    if np.any((previous[:, None] > 0) & (kernel > 0) & (pairs == 0)):
        raise FloatingPointError("a positive adjacent action probability underflowed")
    pairs /= pairs.sum()
    current = pairs.sum(axis=0)
    reverse = np.divide(pairs, current, out=np.zeros_like(pairs), where=current > 0)
    return current, reverse, pairs


@dataclass(frozen=True)
class _StageCost:
    """Coefficients shared by all sweeps, relative to the first live push."""

    observation_curvature: np.ndarray
    slope_scale: np.ndarray
    push_differences: np.ndarray
    slope_differences: np.ndarray
    quadratic_differences: np.ndarray
    quadratic_scale: np.ndarray


def _stage_cost(step):
    C = step.observation
    differences = step.pushes - step.pushes[0]
    slope_diff = differences @ step.curvature
    sums = (step.pushes + step.pushes[0]) * 0.5
    # (p-q) J (p+q) / 2 avoids subtracting two large nearly equal squares.
    quadratic = np.sum(slope_diff * sums, axis=1)
    scale = np.sum((abs(differences) @ abs(step.curvature)) * abs(sums), axis=1)
    # prepare() checks the projection in state coordinates. A large push
    # can further amplify that rounding scale in action log odds.
    slope_scale = abs(C.T) @ (abs(step.precision) @ abs(step.error))
    return _StageCost(
        C.T @ step.precision @ C, slope_scale, differences, slope_diff, quadratic, scale
    )


class PairedGoalScore:
    """Expected innovation NLL and exact Markov-chain entropy of supplied kernels.

    Each kernel has one column per live label at this stage. Its rows index
    live labels at the preceding stage, with a single row at the root.
    """

    def __init__(self, chain):
        self.steps, self.base_nll = prepare(chain)
        self.selectors = tuple(stage.selector for stage in chain.stages)
        self.priors = tuple(_distribution(step.log_prior) for step in self.steps)
        self.costs = tuple(_stage_cost(step) for step in self.steps)

    def initial(self):
        kernels = []
        previous_size = 1
        for prior in self.priors:
            kernels.append(np.broadcast_to(prior, (previous_size, prior.size)).copy())
            previous_size = prior.size
        return kernels

    def _reachable(self, t, rows, reachable):
        return np.any(rows[reachable] > 0, axis=0)

    def _validated(self, kernels):
        """Normalize numerical input rows; an unreachable row may be unspecified."""
        reachable = np.ones(1, dtype=bool)
        validated = []
        for t, (rows, prior) in enumerate(zip(kernels, self.priors, strict=True)):
            rows = np.asarray(rows)
            if (
                rows.shape != (reachable.size, prior.size)
                or rows.dtype.kind not in "fiu"
            ):
                raise ValueError("invalid conditional action kernel shape or dtype")
            tolerance = 32 * np.finfo(np.result_type(rows.dtype, np.float32)).eps
            rows = np.asarray(rows, dtype=np.float64)
            totals = rows.sum(axis=1)
            if (
                not np.isfinite(rows).all()
                or np.any(rows < 0)
                or np.any((reachable | (totals != 0)) & (abs(totals - 1) > tolerance))
            ):
                raise ValueError(
                    "conditional action rows must be normalized on reachable support"
                )
            reachable = self._reachable(t, rows, reachable)
            validated.append(
                np.divide(
                    rows,
                    totals[:, None],
                    where=totals[:, None] > 0,
                    out=np.broadcast_to(prior, rows.shape).copy(),
                )
            )
        return validated

    def _suffix(self, kernels):
        """Future cost differences and gradients conditioned on the next action."""
        last = self.steps[-1].pushes
        baseline_slope = np.zeros(last.shape[1])
        slope_differences = np.zeros_like(last)
        constants = np.zeros(last.shape[0])
        baseline_scale = np.zeros_like(baseline_slope)
        difference_scale = np.zeros_like(slope_differences)
        constant_scale = np.zeros_like(constants)
        tables = [None] * len(kernels)
        for t in reversed(range(len(kernels))):
            step, cost = self.steps[t], self.costs[t]
            baseline_slope = baseline_slope + step.slope
            baseline_scale = baseline_scale + cost.slope_scale
            linear = slope_differences + cost.slope_differences
            linear_scale = difference_scale + abs(cost.push_differences) @ abs(
                step.curvature
            )
            linear_cost = cost.push_differences @ baseline_slope
            conditional_cost = np.sum(slope_differences * step.pushes, axis=1)
            offsets = (
                constants + linear_cost + conditional_cost + cost.quadratic_differences
            )
            scale = (
                constant_scale
                + abs(cost.push_differences) @ baseline_scale
                + np.sum(difference_scale * abs(step.pushes), axis=1)
                + cost.quadratic_scale
            )
            tables[t] = linear, offsets, linear_scale, scale
            if t:
                kernel = kernels[t]
                difference = kernel - kernel[0]
                kl = xlogy(kernel, kernel).sum(axis=1) - kernel @ step.log_prior
                constants = difference @ offsets + (kl - kl[0])
                constant_scale = abs(difference) @ scale + abs(kl) + abs(kl[0])
                transition = self.steps[t - 1].next_map
                baseline_slope = (
                    baseline_slope
                    + step.pushes[0] @ step.curvature
                    + kernel[0] @ linear
                ) @ transition
                slope_differences = (difference @ linear) @ transition
                baseline_scale = (
                    baseline_scale
                    + abs(step.pushes[0]) @ abs(step.curvature)
                    + kernel[0] @ linear_scale
                ) @ abs(transition)
                difference_scale = (abs(difference) @ linear_scale) @ abs(transition)
        return tables

    def _sweep(self, kernels):
        tables = self._suffix(kernels)
        mass = np.ones(1)
        before = np.zeros((1, self.steps[0].pushes.shape[1]))
        updated = []
        for step, (linear, offsets, linear_scale, scale) in zip(
            self.steps, tables, strict=True
        ):
            costs = before @ linear.T + offsets
            magnitude = abs(before) @ linear_scale.T + scale
            kernel = _conditional(step.log_prior, costs, magnitude)
            updated.append(kernel)
            if step.next_map is not None:
                mass, reverse, _ = _mix(mass, kernel)
                predicted = reverse.T @ before + step.pushes
                before = predicted @ step.next_map.T
        return updated

    def sweep(self, kernels):
        return self._sweep(self._validated(kernels))

    def _moments(self, t, mass, kernel, before, covariance):
        step = self.steps[t]
        mass, reverse, _ = _mix(mass, kernel)
        mixed = reverse.T @ before
        centered = before[:, None, :] - mixed
        covariance = np.einsum("ij,ide->jde", reverse, covariance)
        covariance += np.einsum("ij,ijd,ije->jde", reverse, centered, centered)
        return mass, mixed + step.pushes, covariance, float(-mass @ step.log_prior)

    def _evaluate(self, kernels):
        mass = np.ones(1)
        dim = self.steps[0].pushes.shape[1]
        before = np.zeros((1, dim))
        covariance = np.zeros((1, dim, dim))
        goal_terms = [self.base_nll]
        action_terms, entropies, relative_terms = [], [], []
        for t, (step, cost, kernel) in enumerate(zip(self.steps, self.costs, kernels, strict=True)):
            entropies.append(float(-mass @ xlogy(kernel, kernel).sum(axis=1)))
            mass, predicted, covariance, action_cost = self._moments(
                t, mass, kernel, before, covariance)
            action_terms.append(action_cost)
            shift = predicted @ step.observation.T
            error = step.error - shift
            squared = np.sum((error @ step.precision) * error, axis=1)
            spread = np.einsum("ij,kji->k", cost.observation_curvature, covariance)
            # These are sums of signed products even though the mathematical
            # results are nonnegative. A spurious positive trace can be just
            # as large as a negative one along a nearly flat direction.
            precision_scale = abs(step.precision)
            projection_scale = abs(predicted) @ abs(step.observation.T)
            eps = np.finfo(np.float64).eps
            shift_error = eps * before.shape[1] * projection_scale
            metric_error = shift_error @ precision_scale
            square_error = 2 * np.sum(
                metric_error * (abs(error) + 0.5 * shift_error), axis=1
            ) + eps * np.sum((abs(error) @ precision_scale) * abs(error), axis=1)
            spread_error = eps * np.einsum(
                "ij,kji->k", abs(cost.observation_curvature), abs(covariance)
            )
            tolerance = np.sqrt(eps)
            if (
                np.any(spread_error > tolerance * np.maximum(1.0, abs(spread)))
                or np.any(square_error > tolerance * np.maximum(1.0, abs(squared)))
                or np.any(spread < 0)
                or np.any(squared < 0)
            ):
                raise FloatingPointError(
                    "unresolved Gaussian innovation variance or squared error"
                )
            goal_terms.extend(
                (step.log_normalizer, 0.5 * float(mass @ (squared + spread)))
            )
            # Exclude normalizers and the prior-centered trajectory's fixed
            # squared error from energy-change and monotonicity tests.
            shift_square = np.sum((shift @ step.precision) * shift, axis=1)
            relative_square = predicted @ step.slope + 0.5 * shift_square
            relative_error = (
                eps * (abs(predicted) @ cost.slope_scale)
                + np.sum(metric_error * (abs(shift) + 0.5 * shift_error), axis=1)
                + 0.5
                * eps
                * np.sum((abs(shift) @ precision_scale) * abs(shift), axis=1)
            )
            if np.any(
                relative_error > tolerance * np.maximum(1.0, abs(relative_square))
            ):
                raise FloatingPointError("unresolved relative innovation cost")
            relative_terms.append(float(mass @ (relative_square + 0.5 * spread)))
            if step.next_map is not None:
                before = predicted @ step.next_map.T
                covariance = step.next_map @ covariance @ step.next_map.T
        goal, action, entropy = map(math.fsum, (goal_terms, action_terms, entropies))
        relative = math.fsum((*relative_terms, action, -entropy))
        if not np.isfinite((goal, action, entropy, relative)).all():
            raise FloatingPointError("nonfinite Markov variational energy")
        return (goal, action, entropy), relative

    def components(self, kernels):
        """Expected goal NLL, expected action NLL and joint action-path entropy."""
        return self._evaluate(self._validated(kernels))[0]

    def energy(self, kernels):
        goal, action, entropy = self.components(kernels)
        return math.fsum((goal, action, -entropy))

    def _readouts(self, kernels):
        probabilities, log_probabilities, adjacent = {}, {}, {}
        previous = np.ones(1)
        for t, (name, step, kernel) in enumerate(
            zip(self.selectors, self.steps, kernels, strict=True)
        ):
            current, _, pair = _mix(previous, kernel)
            full = np.zeros(len(step.live))
            full[step.live] = current
            probabilities[name] = full
            logs = np.full(len(full), -np.inf)
            np.log(full, out=logs, where=full > 0)
            log_probabilities[name] = logs
            if t:
                prev = self.steps[t - 1].live
                full_pair = np.zeros((len(prev), len(step.live)))
                full_pair[np.ix_(prev, step.live)] = pair
                adjacent[self.selectors[t - 1], name] = full_pair
            previous = current
        return probabilities, log_probabilities, adjacent


@np.errstate(over="raise", invalid="raise", divide="raise", under="ignore")
def solve_paired(chain, max_sweeps, clique_width=2):
    """Optimize the Markov action law, returning the last evaluated iterate."""
    if isinstance(max_sweeps, (bool, np.bool_)):
        raise ValueError("max_sweeps must be a nonnegative integer")
    try:
        budget = operator.index(max_sweeps)
    except TypeError as error:
        raise ValueError("max_sweeps must be a nonnegative integer") from error
    if budget < 0:
        raise ValueError("max_sweeps must be a nonnegative integer")
    if clique_width == 2:
        model = PairedGoalScore(chain)
    else:
        from cffg.vm.hybrid_goal_cliques import CliqueGoalScore

        model = CliqueGoalScore(chain, clique_width)
    kernels = model.initial()
    (goal, action, entropy), previous = model._evaluate(kernels)
    trace = [math.fsum((goal, action, -entropy))]
    eps = np.finfo(np.float64).eps
    converged = False
    for _ in range(budget):
        updated = model._sweep(kernels)
        (goal, action, entropy), current = model._evaluate(updated)
        scale = max(1.0, abs(previous), abs(current))
        if current - previous > 128 * eps * len(kernels) * scale:
            raise ArithmeticError(
                "a Markov coordinate sweep increased variational free energy"
            )
        delta = max(np.max(abs(a - b)) for a, b in zip(updated, kernels, strict=True))
        converged = (
            delta <= np.sqrt(eps) and abs(current - previous) <= np.sqrt(eps) * scale
        )
        trace.append(math.fsum((goal, action, -entropy)))
        previous, kernels = current, updated
        if converged:
            break
    if clique_width == 2:
        probabilities, logs, pairs = model._readouts(kernels)
        first = model.selectors[0]
        cliques = {(first,): probabilities[first], **pairs}
    else:
        probabilities, logs, pairs, cliques = model.readouts(kernels)
    return PairedHybridGoalPlan(
        action_probabilities=probabilities,
        action_log_probabilities=logs,
        pair_probabilities=pairs,
        clique_probabilities=cliques,
        clique_width=clique_width,
        expected_goal_nll=goal,
        expected_action_nll=action,
        path_entropy=entropy,
        free_energy=trace[-1],
        sweeps=len(trace) - 1,
        converged=bool(converged),
        trace=tuple(trace),
    )
