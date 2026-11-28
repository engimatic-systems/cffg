"""Research comparison for approximate action inference with shared affine dynamics."""

from __future__ import annotations

import json
import operator
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import cho_solve
from scipy.special import softmax, xlogy


@dataclass
class Step:
    goal: np.ndarray
    precision: np.ndarray
    gain: np.ndarray
    next_map: np.ndarray
    linear: np.ndarray
    curvature: np.ndarray
    log_normalizer: float


class CompactGoalScore:
    """Gaussian innovation model for fixed A,Q and independent action offsets."""

    def __init__(self, data, goals):
        habit = np.asarray(data["habit"])
        if habit.ndim != 1 or not np.isfinite(habit).all() or (habit < 0).any():
            raise ValueError("expected finite nonnegative action probabilities")
        if abs(float(habit.astype(float).sum()) - 1) > 8 * np.finfo(habit.dtype).eps:
            raise ValueError("expected a normalized action prior")
        self.live = habit > 0
        self.prior = habit.astype(float) / habit.astype(float).sum()
        self.log_prior = np.log(self.prior[self.live])
        matrices = np.asarray(data["A"], dtype=float)[self.live]
        noises = np.asarray(data["Q"], dtype=float)[self.live]
        if not (np.all(matrices == matrices[0]) and np.all(noises == noises[0])):
            raise ValueError("this comparison needs common A and Q across supported actions")
        self.A, noise = matrices[0], noises[0]
        self.offsets = np.asarray(data["b"], dtype=float)[self.live]
        self.initial_mean = np.asarray(data["m0"], dtype=float)
        self.C = np.asarray(data["C"], dtype=float)
        obs_noise = np.asarray(data["R"], dtype=float)
        cov = np.asarray(data["P0"], dtype=float)
        goals = np.asarray(goals, dtype=float)
        if goals.ndim == 1:
            goals = goals[:, None]
        if goals.ndim != 2 or goals.shape[1] != len(obs_noise) or not len(goals):
            raise ValueError("expected at least one goal vector of the observation dimension")
        for value in (self.A, self.offsets, self.initial_mean, self.C, goals, data["offset"]):
            if not np.isfinite(value).all():
                raise ValueError("model and goals must be finite")
        for value in (noise, obs_noise, cov):
            if not np.isfinite(value).all() or not np.array_equal(value, value.T):
                raise ValueError("expected a finite symmetric source covariance")
            np.linalg.cholesky(value)

        self.steps = []
        for goal in goals - np.asarray(data["offset"], dtype=float):
            predicted = self.A @ cov @ self.A.T + noise
            cross = predicted @ self.C.T
            chol = np.linalg.cholesky(self.C @ cross + obs_noise)
            precision = cho_solve((chol, True), np.eye(len(goal)))
            gain = cho_solve((chol, True), cross.T).T
            residual = np.eye(len(cov)) - gain @ self.C
            cov = residual @ predicted @ residual.T + gain @ obs_noise @ gain.T
            normalizer = len(goal) * 0.5 * np.log(2 * np.pi) + np.log(chol.diagonal()).sum()
            self.steps.append(Step(goal, precision, gain, self.A @ residual,
                                   self.C.T @ precision @ goal,
                                   self.C.T @ precision @ self.C, float(normalizer)))
        # The curvature of all future goals wrt the current push is independent
        # of the observed goal values and of every action probability.
        for t in reversed(range(len(self.steps) - 1)):
            step = self.steps[t]
            step.curvature += step.next_map.T @ self.steps[t + 1].curvature @ step.next_map

    def energy(self, q):
        mean = self.initial_mean
        total = 0.0
        for step, probs in zip(self.steps, q[:, self.live], strict=True):
            push = probs @ self.offsets
            predicted = self.A @ mean + push
            error = step.goal - self.C @ predicted
            mean = predicted + step.gain @ error
            centered = self.offsets - push
            spread = np.sum((centered @ step.curvature) * centered, axis=1)
            total += step.log_normalizer + 0.5 * (error @ step.precision @ error + probs @ spread)
            total += xlogy(probs, probs).sum() - probs @ self.log_prior
        if not np.isfinite(total):
            raise FloatingPointError("nonfinite compact variational free energy")
        return float(total)

    def sweep(self, q):
        pushes = q[:, self.live] @ self.offsets
        linear = [step.linear.copy() for step in self.steps]
        for t in reversed(range(len(self.steps) - 1)):
            step = self.steps[t]
            intercept = self.A @ step.gain @ step.goal + pushes[t + 1]
            linear[t] += step.next_map.T @ (linear[t + 1] - self.steps[t + 1].curvature @ intercept)

        updated = np.zeros_like(q)
        mean = self.initial_mean
        for t, step in enumerate(self.steps):
            base = self.A @ mean
            curvature_cost = np.sum((self.offsets @ step.curvature) * self.offsets, axis=1)
            logits = self.log_prior + self.offsets @ (linear[t] - step.curvature @ base)
            probs = softmax(logits - 0.5 * curvature_cost)
            updated[t, self.live] = probs
            predicted = base + probs @ self.offsets
            mean = predicted + step.gain @ (step.goal - self.C @ predicted)
        return updated


def score(data, goals, probabilities):
    model = CompactGoalScore(data, goals)
    q = np.asarray(probabilities, dtype=float)
    if (q.shape != (len(model.steps), len(model.prior)) or not np.isfinite(q).all()
            or (q < 0).any() or np.any(q[:, ~model.live])
            or not np.allclose(q.sum(axis=1), 1, rtol=0, atol=32 * np.finfo(float).eps)):
        raise ValueError("expected one normalized action marginal on the declared support per step")
    return model.energy(q)


def solve(data, goals, *, max_sweeps=128):
    budget = operator.index(max_sweeps)
    if budget < 0:
        raise ValueError("negative sweep budget")
    model = CompactGoalScore(data, goals)
    q = np.tile(model.prior, (len(model.steps), 1))
    trace = [model.energy(q)]
    eps = np.finfo(float).eps
    converged = False
    for _ in range(budget):
        updated = model.sweep(q)
        energy = model.energy(updated)
        scale = max(1.0, abs(energy), abs(trace[-1]))
        if energy - trace[-1] > 128 * eps * len(q) * scale:
            raise ArithmeticError("a coordinate sweep increased variational free energy")
        converged = (np.max(np.abs(updated - q)) <= np.sqrt(eps)
                     and abs(energy - trace[-1]) <= np.sqrt(eps) * scale)
        q = updated
        trace.append(energy)
        if converged:
            break
    return dict(first=q[0].tolist(), probabilities=q.tolist(), free_energy=trace[-1],
                sweeps=len(trace) - 1, converged=bool(converged), trace=trace)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    from hybrid_planning_fixture import planning_fixture

    cases = []
    for horizon in (2, 15, 150):
        _, data, _ = planning_fixture(horizon)
        for final in (0., 2.):
            goals = np.zeros(horizon)
            goals[-1] = final
            cases.append(dict(horizon=horizon, final=final, **solve(data, goals)))
    print(json.dumps(cases, allow_nan=False, indent=2))
