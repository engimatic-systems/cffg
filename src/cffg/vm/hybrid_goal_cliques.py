"""D3.6 coordinate updates for overlapping action cliques of width 3 or 4."""

from math import prod

import numpy as np
from scipy.special import xlogy

from cffg.vm.hybrid_goal_paired import PairedGoalScore, _conditional


class CliqueGoalScore(PairedGoalScore):
    def __init__(self, chain, width):
        super().__init__(chain)
        self.width = width
        sizes = tuple(p.size for p in self.priors)
        # A row before t is the most recent w-1 labels; appending a label
        # forgets the oldest coordinate once the window is full.
        self.shapes = tuple(sizes[max(0, t - width + 1):t + 1] for t in range(len(sizes)))
        self.next_sizes = tuple(prod(shape[-(width - 1):]) for shape in self.shapes)

    def initial(self):
        return [np.broadcast_to(p, (prod(shape[:-1]), p.size)).copy()
                for p, shape in zip(self.priors, self.shapes, strict=True)]

    def _reachable(self, t, rows, reachable):
        live = reachable[:, None] & (rows > 0)
        return live.reshape(-1, self.next_sizes[t]).any(axis=0)

    def _mix(self, t, previous, kernel):
        joint = previous[:, None] * kernel
        if np.any((previous[:, None] > 0) & (kernel > 0) & (joint == 0)):
            raise FloatingPointError("a positive action clique probability underflowed")
        joint /= joint.sum()
        # Flattening in C order makes columns the retained separator and
        # rows the oldest (forgotten) label or a singleton.
        incoming = joint.reshape(-1, self.next_sizes[t])
        mass = incoming.sum(axis=0)
        reverse = np.divide(incoming, mass, out=np.zeros_like(incoming), where=mass > 0)
        return mass, reverse, joint

    @staticmethod
    def _average(reverse, values):
        return np.einsum("oj,oj...->j...", reverse,
                         values.reshape(*reverse.shape, *values.shape[2:]))

    def _project(self, t, kernel, before, mass):
        mass, reverse, joint = self._mix(t, mass, kernel)
        candidates = before[:, None, :] + self.steps[t].pushes
        mean = self._average(reverse, candidates)
        return mass, reverse, joint, candidates, mean

    def _moments(self, t, mass, kernel, before, covariance):
        mass, reverse, joint, candidates, mean = self._project(t, kernel, before, mass)
        dim = before.shape[-1]
        centered = candidates.reshape(*reverse.shape, dim) - mean
        spread = np.einsum("oj,ojd,oje->jde", reverse, centered, centered)
        cov = np.broadcast_to(covariance[:, None], (*kernel.shape, dim, dim))
        spread += self._average(reverse, cov)
        return mass, mean, spread, float(-joint.sum(axis=0) @ self.steps[t].log_prior)

    def _suffix(self, kernels):
        dim = self.steps[0].pushes.shape[1]
        baseline = np.zeros(dim)
        baseline_scale = np.zeros(dim)
        slope = np.zeros((self.next_sizes[-1], dim))
        slope_scale = np.zeros_like(slope)
        offset = np.zeros(len(slope))
        offset_scale = np.zeros_like(offset)
        tables = [None] * len(kernels)
        for t in reversed(range(len(kernels))):
            step, cost, kernel = self.steps[t], self.costs[t], kernels[t]
            # One row per retained context and one column per next action.
            # Older contexts share this table when their suffixes agree.
            k = kernel.shape[1]
            slope = slope.reshape(-1, k, dim)
            slope_scale = slope_scale.reshape(-1, k, dim)
            baseline += step.slope
            baseline_scale += cost.slope_scale
            linear = slope + cost.slope_differences
            linear_scale = slope_scale + abs(cost.push_differences) @ abs(step.curvature)
            values = (offset.reshape(-1, k) + cost.push_differences @ baseline
                      + (slope * step.pushes).sum(axis=-1) + cost.quadratic_differences)
            scale = (offset_scale.reshape(-1, k) + abs(cost.push_differences) @ baseline_scale
                     + (slope_scale * abs(step.pushes)).sum(axis=-1) + cost.quadratic_scale)
            tables[t] = linear, values, linear_scale, scale
            if t == 0:
                break
            # Reference the fixed path taking the first live action at every
            # future step. Each row then averages deviations from one common
            # path, so roundoff bounds are propagated by stochastic weights.
            contexts = np.arange(len(kernel)) % len(values)
            kl = xlogy(kernel, kernel).sum(axis=1) - kernel @ step.log_prior
            offset = (kernel * values[contexts]).sum(axis=1) + kl
            offset_scale = (kernel * scale[contexts]).sum(axis=1) + abs(kl)
            transition = self.steps[t - 1].next_map
            baseline = (baseline + step.pushes[0] @ step.curvature) @ transition
            slope = np.einsum("ik,ikd->id", kernel, linear[contexts]) @ transition
            baseline_scale = (baseline_scale + abs(step.pushes[0]) @ abs(step.curvature)) @ abs(transition)
            slope_scale = np.einsum("ik,ikd->id", kernel, linear_scale[contexts]) @ abs(transition)
        return tables

    def _sweep(self, kernels):
        before = np.zeros((1, self.steps[0].pushes.shape[1]))
        mass = np.ones(1)
        updated = []
        for t, (linear, values, linear_scale, scale) in enumerate(self._suffix(kernels)):
            step = self.steps[t]
            contexts = np.arange(len(before)) % len(values)
            costs = np.einsum("id,ikd->ik", before, linear[contexts]) + values[contexts]
            magnitude = np.einsum("id,ikd->ik", abs(before), linear_scale[contexts]) + scale[contexts]
            kernel = _conditional(step.log_prior, costs, magnitude)
            updated.append(kernel)
            if step.next_map is not None:
                mass, _, _, _, mean = self._project(t, kernel, before, mass)
                before = mean @ step.next_map.T
        return updated

    def readouts(self, kernels):
        single, logs, pairs, cliques = {}, {}, {}, {}
        mass = np.ones(1)
        for t, (kernel, shape) in enumerate(zip(kernels, self.shapes, strict=True)):
            mass, _, joint = self._mix(t, mass, kernel)
            start = t + 1 - len(shape)
            selectors = self.selectors[start:t + 1]
            masks = [s.live for s in self.steps[start:t + 1]]
            full = np.zeros(tuple(len(mask) for mask in masks))
            full[np.ix_(*masks)] = joint.reshape(shape)
            cliques[selectors] = full
            values = full.sum(axis=tuple(range(full.ndim - 1)))
            single[selectors[-1]] = values
            log_values = np.full_like(values, -np.inf)
            np.log(values, out=log_values, where=values > 0)
            logs[selectors[-1]] = log_values
            if t:
                pairs[selectors[-2:]] = full.sum(axis=tuple(range(full.ndim - 2)))
        return single, logs, pairs, cliques
