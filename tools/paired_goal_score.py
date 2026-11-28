"""First-order Markov action approximation for the shared affine goal model."""

from __future__ import annotations

import operator

import numpy as np
from scipy.special import softmax, xlogy

from compact_goal_score import CompactGoalScore


class PairedGoalScore:
    """Optimize adjacent action conditionals with absolute Gaussian innovation scores."""

    def __init__(self, data, goals):
        self.model = CompactGoalScore(data, goals)
        model = self.model
        self.prior = model.prior[model.live]
        reference_push = self.prior @ model.offsets
        self.pushes = model.offsets - reference_push
        self.errors = []
        self.slopes = []
        self.push_slopes = []
        self.push_costs = []
        self.observation_curvatures = []
        mean = model.initial_mean
        for step in model.steps:
            predicted = model.A @ mean + reference_push
            error = step.goal - model.C @ predicted
            mean = predicted + step.gain @ error
            self.errors.append(error)
            self.slopes.append(-model.C.T @ step.precision @ error)
            self.observation_curvatures.append(model.C.T @ step.precision @ model.C)
            push_slopes = self.pushes @ step.curvature
            self.push_slopes.append(push_slopes)
            self.push_costs.append(0.5 * np.sum(push_slopes * self.pushes, axis=1))

    def initial(self):
        k = len(self.prior)
        return [np.broadcast_to(self.prior, (1 if t == 0 else k, k)).copy()
                for t in range(len(self.model.steps))]

    def _row_kl(self, kernel):
        return xlogy(kernel, kernel).sum(axis=1) - kernel @ self.model.log_prior

    def _suffix(self, kernels):
        """Coefficients of future cost given the current push and predicted state."""
        k = len(self.prior)
        slopes = np.zeros_like(self.pushes)
        constants = np.zeros(k)
        tables = [None] * len(kernels)
        for t in reversed(range(len(kernels))):
            slopes = slopes + self.slopes[t]
            linear = slopes + self.push_slopes[t]
            cost = constants + np.sum(slopes * self.pushes, axis=1) + self.push_costs[t]
            tables[t] = (linear, cost)
            if t:
                kernel = kernels[t]
                constants = kernel @ cost + self._row_kl(kernel)
                # A common additive constant vanishes in the next softmax.
                constants -= constants.min()
                slopes = (kernel @ linear) @ self.model.steps[t - 1].next_map
        return tables

    @staticmethod
    def _mix(mass, kernel):
        pairs = mass[:, None] * kernel
        if np.any((mass[:, None] > 0) & (kernel > 0) & (pairs == 0)):
            raise FloatingPointError("a positive adjacent action probability underflowed")
        following = pairs.sum(axis=0)
        reverse = np.divide(pairs, following, out=np.zeros_like(pairs), where=following > 0)
        return following, reverse

    def sweep(self, kernels):
        tables = self._suffix(kernels)
        mass = np.ones(1)
        before_push = np.zeros((1, self.pushes.shape[1]))
        updated = []
        for step, (linear, cost) in zip(self.model.steps, tables, strict=True):
            logits = self.model.log_prior - cost - before_push @ linear.T
            kernel = softmax(logits, axis=1)
            if not np.isfinite(kernel).all() or np.any(kernel == 0):
                raise FloatingPointError("an active conditional action probability is out of range")
            updated.append(kernel)
            mass, reverse = self._mix(mass, kernel)
            predicted = reverse.T @ before_push + self.pushes
            before_push = predicted @ step.next_map.T
        return updated

    def energy(self, kernels):
        """Average the full innovation density using conditional means and covariances."""
        mass = np.ones(1)
        dim = self.pushes.shape[1]
        before_push = np.zeros((1, dim))
        covariance = np.zeros((1, dim, dim))
        total = 0.0
        for t, (step, kernel) in enumerate(zip(self.model.steps, kernels, strict=True)):
            total += mass @ self._row_kl(kernel)
            mass, reverse = self._mix(mass, kernel)
            mixed = reverse.T @ before_push
            centered = before_push[:, None, :] - mixed
            covariance = np.tensordot(reverse.T, covariance, axes=1) + np.einsum(
                "ij,ijd,ije->jde", reverse, centered, centered
            )
            predicted = mixed + self.pushes
            error = self.errors[t] - predicted @ self.model.C.T
            squared_error = np.sum((error @ step.precision) * error, axis=1)
            spread = np.einsum("ij,kji->k", self.observation_curvatures[t], covariance)
            total += step.log_normalizer + 0.5 * (mass @ (squared_error + spread))
            before_push = predicted @ step.next_map.T
            covariance = step.next_map @ covariance @ step.next_map.T
        if not np.isfinite(total):
            raise FloatingPointError("nonfinite Markov variational free energy")
        return float(total)

    def readouts(self, kernels):
        live = self.model.live
        k = len(live)
        n = len(kernels)
        probabilities = np.zeros((n, k))
        pairs = np.zeros((n - 1, k, k))
        mass = kernels[0][0]
        probabilities[0, live] = mass
        for t, kernel in enumerate(kernels[1:]):
            pair = mass[:, None] * kernel
            pairs[t][np.ix_(live, live)] = pair
            mass = pair.sum(axis=0)
            probabilities[t + 1, live] = mass
        return probabilities, pairs


def score(data, goals, initial, transitions):
    """Score a supplied Markov law. Unreachable rows may be zero."""
    model = PairedGoalScore(data, goals)
    live = model.model.live
    k = len(live)
    initial = np.asarray(initial)
    transitions = np.asarray(transitions)
    shape = (len(model.model.steps) - 1, k, k)
    if shape[0] == 0 and transitions.shape == (0,):
        transitions = transitions.reshape(shape)
    if initial.shape != (k,) or transitions.shape != shape:
        raise ValueError("expected an initial vector and one transition matrix per adjacent pair")
    kernels = []
    reachable = np.ones(1, dtype=bool)
    for rows in (initial[None, :], *transitions):
        dtype = np.result_type(rows.dtype, np.float32)
        tolerance = 32 * np.finfo(dtype).eps
        rows = rows.astype(float)
        if not np.isfinite(rows).all() or (rows < 0).any():
            raise ValueError("action probabilities must be finite and nonnegative")
        sums = rows.sum(axis=1)
        if ((rows[reachable][:, ~live] > 0).any()
                or np.any(abs(sums[reachable] - 1) > tolerance)
                or np.any((sums != 0) & (abs(sums - 1) > tolerance))):
            raise ValueError("invalid action support or normalization")
        selected = rows if not kernels else rows[live]
        selected_sums = selected.sum(axis=1, keepdims=True)
        selected = np.divide(selected, selected_sums, where=selected_sums > 0,
                             out=np.zeros_like(selected))
        kernels.append(selected[:, live])
        reachable = np.any(rows[reachable] > 0, axis=0)
    return model.energy(kernels)


def solve(data, goals, *, max_sweeps=128):
    budget = operator.index(max_sweeps)
    if budget < 0:
        raise ValueError("negative sweep budget")
    model = PairedGoalScore(data, goals)
    kernels = model.initial()
    trace = [model.energy(kernels)]
    eps = np.finfo(float).eps
    converged = False
    for _ in range(budget):
        updated = model.sweep(kernels)
        energy = model.energy(updated)
        scale = max(1.0, abs(energy), abs(trace[-1]))
        if energy - trace[-1] > 128 * eps * len(kernels) * scale:
            raise ArithmeticError("a Markov coordinate sweep increased variational free energy")
        delta = max(np.max(np.abs(a - b)) for a, b in zip(updated, kernels, strict=True))
        converged = delta <= np.sqrt(eps) and abs(energy - trace[-1]) <= np.sqrt(eps) * scale
        trace.append(energy)
        kernels = updated
        if converged:
            break
    marginals, pairs = model.readouts(kernels)
    return dict(first=marginals[0].tolist(), probabilities=marginals.tolist(), pairs=pairs.tolist(),
                free_energy=trace[-1], sweeps=len(trace) - 1, converged=bool(converged), trace=trace)
