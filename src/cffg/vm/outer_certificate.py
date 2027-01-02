"""Sufficient finite-arithmetic checks for a fixed categorical support face (D7)."""

from dataclasses import dataclass
from math import log

import numpy as np

from cffg.compiler.compiled import NEG, Arena
from cffg.vm.schedule import ScanStage


def _path_depth(arena, stages):
    """Longest ordinary dependency through these sequential stage writes."""
    depths = np.zeros(arena.n_slots, dtype=np.int64)

    def fire(element, rows):
        if element.kind != "disc":
            return
        group = arena.groups[element.group]
        reads = depths[np.asarray(group.gather)[rows]]
        writes = np.asarray(group.scatter)[rows]
        for role in range(len(group.roles)):
            other = np.delete(reads, role, axis=1)
            depths[writes[:, role]] = 1 + other.max(axis=1, initial=0)

    for stage in stages:
        if isinstance(stage, ScanStage):
            for i in range(stage.length):
                for element in stage.elems:
                    fire(element, element.rows[i])
        else:
            fire(stage, stage.rows)
    return int(depths.max(initial=0))


@dataclass(frozen=True)
class CategoricalRootCertificate:
    arena: Arena
    depth: int
    bp_gain: float

    @classmethod
    def from_engine(cls, engine):
        arena = engine.arena
        if (arena.semiring != "sum" or not arena.gfe_groups or arena.gfe_tm_groups
                or arena.hybrid_gfe_groups or arena.dirichlet_groups or arena.constraint_groups
                or arena.mix_groups or arena.recurrence_groups
                or arena.prec_groups or arena.ef_groups or arena.mu3_groups
                or any(g.learned or g.goal_learned or g.parent_card or g.channel_keys for g in arena.gfe_groups)):
            return None
        gain = 1.
        for group in arena.groups:
            if group.mode != "bp":
                return None
            if group.kernel is None:  # Structural equality.
                bound = 2 * (len(group.cards) - 1)
            else:
                binding = group.kernel.binding
                capability = binding.fixed_support_bound
                if capability is None or capability.message is not binding.bp.message:
                    return None
                bound = capability.gain(group.cards)
            if bound is None or not np.isfinite(bound) or bound < 0:
                return None
            gain = max(gain, bound)
        # With no cross-family factors, an eliminated Gaussian forest has no
        # path to a free root coordinate. Cyclic Gaussian coordinates need
        # their own chart sensitivity bound.
        eliminated = engine._outer_eliminated.get("gaussian", ())
        for group in arena.gauss_groups:
            if group.kernel is not None:
                binding = group.kernel.binding
                if binding.exact_elimination_message is not binding.message:
                    return None
            if any(slot not in eliminated for slot in np.asarray(group.scatter).flat):
                return None
        program = engine._schedule_program
        if engine._iter_step is not program.iter_step or engine._reconstruct is not program.reconstruct:
            return None
        if not hasattr(engine, "_certificate_depth"):
            engine._certificate_depth = 1 + sum(_path_depth(arena, stages) for stages in
                                               (engine.schedule.stages, engine.schedule.forest_stages))
        depth = engine._certificate_depth
        return cls(arena, depth, gain)

    def accepts(self, params, before, after, residual, scale):
        from cffg.vm.reserved_parameters import ReservedParameters
        if isinstance(params, ReservedParameters):
            params = params.host()
        dtype = before.messages.dtype
        if dtype not in (np.dtype("float32"), np.dtype("float64")):
            return False
        info = np.finfo(dtype)
        limit = log(info.max)
        incoming, outgoing = map(np.asarray, (before.messages, after.messages))
        for value in (incoming, outgoing):
            if not np.isfinite(value).all() or np.any((value != NEG) & (np.abs(value) > limit)):
                return False
        for group in self.arena.groups:
            if group.kernel is None:
                continue
            log_keys = {spec.key for spec in group.kernel.binding.parameters.values()
                        if spec.transform == "probability_to_log"}
            for key, path in group.parameter_paths:
                value = np.asarray(params[path])
                active = value != NEG if key in log_keys else True
                if not np.isfinite(value).all() or np.any(active & (np.abs(value) > limit)):
                    return False
        gain = 1.
        for group in self.arena.gfe_groups:
            log_a = np.asarray(params[group.name + ":A"], dtype=np.float64)
            log_c = np.asarray(params[group.name + ":c"])
            m, k = group.cards
            if not np.isfinite(log_a).all() or not np.isfinite(log_c).all() or np.any(abs(log_c) > limit):
                return False
            if np.any(log_a <= -limit / 4) or np.any(log_c == NEG) or np.any(log_a > 0):
                return False
            a = np.exp(log_a)
            if np.any(abs(a.sum(axis=1) - 1) > 8 * m * info.eps):
                return False
            minimum = float(a.min())
            # M mixes a common component of mass at least beta in each row.
            beta = float(np.min(a.min(axis=2) / a.max(axis=2)))
            inverse_bound = k / beta
            indices = self.arena.message_indices
            cavity = incoming[indices(group.gather_z, k)]
            if not (cavity != NEG).any(axis=1).all():
                return False
            # Bound accumulation in the local floating Jacobian, including
            # division by positive q. Normalized softmax derivatives have
            # bounded row sums even on strongly skewed input logits.
            construction_error = 16 * info.eps * k * (m + k) / minimum**2
            if construction_error * inverse_bound >= .25:
                return False
            # Standard partial-pivot LU backward error, including worst-case
            # element growth, is sufficient for smaller well-scaled blocks.
            if k > 1:
                if k > 64:
                    return False
                error = 8 * info.eps * k**3 * 2.**(k - 1)
                if error * inverse_bound >= .25:
                    rho = outgoing[indices(group.scatter_z, k)]
                    if not _regular_blocks(a, cavity, rho, log_c, info, inverse_bound):
                        return False
            # Bound normalization, the chart transforms, the implicit solve,
            # the predictive logarithm and their intermediate contractions.
            gain = max(gain, 32 * (m + k)**3 * 2.**k * inverse_bound / minimum**2)
        scaled = np.asarray(residual, dtype=np.float64) / np.asarray(scale, dtype=np.float64)
        if not np.isfinite(scaled).all():
            return False
        n = max(1, incoming.size)
        min_scale = float(np.min(scale, initial=1.))
        if min_scale <= 0 or not np.isfinite(min_scale):
            return False
        # Compose declared row sensitivities along the longest scheduled path.
        log_gradient = (self.depth * log(self.bp_gain) + log(gain) + 2 * log(n)
                        + log(max(1., float(np.max(abs(scaled), initial=0.)))) - log(min_scale))
        return 2 * log_gradient < limit - log(16.)


def _regular_blocks(channels, cavity, rho, log_c, info, inverse_bound):
    """Enclose the reduced implicit Jacobian and check its elimination pivots."""
    m, k = channels.shape[1:]
    for a, d, message, goal in zip(channels, cavity, rho, log_c, strict=True):
        supported = d != NEG
        if not supported.any():
            return False
        guarded = np.full(k, np.log(info.tiny))
        live = d[supported].astype(np.float64)
        guarded[supported] = live - np.logaddexp.reduce(live)
        logits = guarded + message
        z = np.exp(logits - logits.max())
        z /= z.sum()
        q = a @ z
        markov = (a.T / q) @ (a * z)
        matrix = np.eye(k) + markov
        reduced = (matrix - matrix.mean(axis=0))[:-1, :-1]
        # Account for the softmax/logit reconstruction, multiply/add reductions
        # and division by q >= min(A) in the local JAX Jacobian.
        size = 1 + np.max(abs(guarded)) + np.max(abs(message)) + np.max(abs(goal))
        radius = 64 * info.eps * (m + k) * size / a.min()**2
        if not _safe_elimination(reduced, radius, info, inverse_bound):
            return False
    return True


def _safe_elimination(mid, radius, info, inverse_bound):
    """Certify nonzero partial pivots despite local roundoff in either dtype."""
    mid = mid.copy()
    rad = np.full_like(mid, radius)
    size = len(mid)
    maximum = np.max(abs(mid) + rad)
    for i in range(size):
        column = abs(mid[i:, i])
        pivot = i + int(np.argmax(column))
        lower = abs(mid[pivot, i]) - rad[pivot, i]
        rivals = column + rad[i:, i]
        rivals[pivot - i] = 0
        if not lower > max(rivals.max(), 1 / (4 * size**2)):
            return False
        mid[[i, pivot]], rad[[i, pivot]] = mid[[pivot, i]], rad[[pivot, i]]
        multiplier = mid[i+1:, i:i+1] / mid[i, i]
        error = (rad[i+1:, i:i+1] + abs(multiplier) * rad[i, i]) / lower
        error += info.eps * (abs(multiplier) + error)
        row = mid[i, i+1:]
        row_error = rad[i, i+1:]
        product = multiplier * row
        target = mid[i+1:, i+1:]
        update_error = error * (abs(row) + row_error) + abs(multiplier) * row_error
        rad[i+1:, i+1:] += update_error + 4 * info.eps * (abs(target) + abs(product) + update_error)
        target -= product
        maximum = max(maximum, np.max(abs(target) + rad[i+1:, i+1:], initial=0))
    # |L_ij| <= 1 under partial pivoting. The absolute LU backward error
    # is bounded by gamma(3n) |L||U|; leave headroom for the triangular solves.
    return 8 * info.eps * size**3 * maximum * inverse_bound < .25
