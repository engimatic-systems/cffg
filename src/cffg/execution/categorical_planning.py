"""Reusable forward passes for scheduled BP islands with fixed categorical GFE sensors."""

from dataclasses import replace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from cffg import efrules, rules
from cffg.compiled import NEG
from cffg.execution.categorical_forest import PackedForest, ledger
from cffg.execution.categorical_program import builtin_bp, capacity, checked_execute, sentinel_margin, sparse_stage_arrays
from cffg.execution.failures import FailureIndex, simultaneous_failure
from cffg.failure_facts import empty_failure, first_failure, local_failure, nonfinite_rows


def validate_policy(policy, limit):
    if policy not in ("auto", "none"):
        raise ValueError("bucket_policy must be 'auto' or 'none'")
    if not isinstance(limit, int) or limit < 0:
        raise ValueError("stage_unroll_limit must be a nonnegative integer")


class Sensors(NamedTuple):
    incoming: jax.Array
    latent: jax.Array
    outcome: jax.Array
    ranks: jax.Array
    active: jax.Array
    channel: jax.Array
    goal: jax.Array


def _sensors(arena, params, layout, dtype):
    # Exact sensor and latent dimensions preserve the Newton residual and
    # stopping boundary. Only the independent batch axis is padded.
    by_cards = {}
    for group in arena.gfe_groups:
        by_cards.setdefault(tuple(group.cards), []).append(group)
    ranks = FailureIndex(arena)
    result = []
    for (ko, ki), groups in sorted(by_cards.items()):
        size = sum(len(g.members) for g in groups)
        rows = capacity(size)
        incoming = np.full((rows, ki), layout.message_capacity - 1, np.int32)
        latent = np.full((rows, ki), layout.message_capacity, np.int32)
        outcome = np.full((rows, ko), layout.message_capacity, np.int32)
        ids = np.zeros(rows, np.int32)
        channel = np.full((rows, ko, ki), NEG, dtype)
        channel[size:, 0] = 0
        goal = np.zeros((rows, ko), dtype)
        start = 0
        for group in groups:
            end = start + len(group.members)
            ix = slice(start, end)
            k = group.cards[0]
            incoming[ix] = arena.message_indices(group.gather_z, ki)
            latent[ix] = arena.message_indices(group.scatter_z, ki)
            outcome[ix, :k] = arena.message_indices(group.scatter_x, k)
            ids[ix] = ranks.ranks(group.members)
            channel[ix, :k] = params[group.name + ":A"]
            goal[ix, :k] = params[group.name + ":c"]
            start = end
        result.append(Sensors(*map(jax.device_put, (
            incoming, latent, outcome, ids, np.arange(rows) < size, channel, goal
        ))))
    return tuple(result)


@jax.jit
def _local(messages, sensor):
    # Propagation and the physical GFE ledger solve the same stationary
    # simplex equation. Both callers reuse this executable and its diagnostics.
    abar, h = rules.gfe_parameter_stats(sensor.channel)
    supported = jnp.any(abar > 0, axis=2)
    goal = jnp.where(supported, sensor.goal, 0)
    z, residual, status = rules.gfe_stationary_stats(messages[sensor.incoming], abar, h, goal)
    potential = jax.vmap(rules._gfe_rho)(abar, h, goal, z)
    qx = jnp.einsum("moi,mi->mo", abar, z)
    latent = efrules.CATEGORICAL.normalize(potential)
    prediction = efrules.CATEGORICAL.normalize(jnp.where(qx > 0, rules._safe_log(qx), NEG))
    energy = rules.gfe_stationary_energy(z, potential)
    status = jnp.where(sensor.active, status, 0)
    invalid = nonfinite_rows(latent, log_support=True) | nonfinite_rows(prediction, log_support=True)
    failure = local_failure(sensor.ranks, status=status, nonfinite=sensor.active & invalid)
    return (latent, prediction, jnp.max(jnp.where(sensor.active, residual, 0)),
            jnp.max(status), failure, jnp.sum(jnp.where(sensor.active, energy, 0)))


@jax.jit
def _phase(before, sensors, outputs, damp):
    updated = before
    residual, status, failure = jnp.zeros((), before.dtype), jnp.int32(0), empty_failure()
    for sensor, out in zip(sensors, outputs, strict=True):
        updated = updated.at[sensor.latent].set(out[0], mode="drop")
        updated = updated.at[sensor.outcome].set(out[1], mode="drop")
        residual = jnp.maximum(residual, out[2])
        status = jnp.maximum(status, out[3])
        failure = simultaneous_failure(failure, out[4])
    updated = _blend(before, updated, damp)
    safe = jnp.all((updated == NEG) | (jnp.abs(updated) < sentinel_margin(before.dtype)))
    return updated, residual, status, failure, safe


@jax.jit
def _blend(before, after, damp):
    return jnp.maximum(damp * before + (1 - damp) * after, NEG)


class BucketedPlanning:
    """Static control owns only layouts; XLA sees bucket capacities and dynamic operands."""

    @staticmethod
    def supports(arena, schedule, limit):
        other_families = (arena.gauss_groups, arena.prec_groups, arena.ef_groups,
                          arena.mix_groups, arena.dirichlet_groups, arena.constraint_groups,
                          arena.gfe_tm_groups, arena.hybrid_gfe_groups, arena.recurrence_groups)
        return (schedule.kind in ("mixed", "colored") and bool(arena.groups)
                and len(schedule.stages) > limit and builtin_bp(arena)
                and not any(other_families) and not len(arena.delta_pairs)
                and all(not (g.learned or g.goal_learned or g.mu3) for g in arena.gfe_groups))

    def __init__(self, arena, program):
        self.arena = arena
        self.program = program
        self.forest = PackedForest(arena)
        self.forest.paths += tuple(g.name + suffix for g in arena.gfe_groups for suffix in (":A", ":c"))
        self.prepared = None
        self._last_ledger = None
        self._last_sensors = None

    def _data(self, messages, params):
        data = self.forest.data(params, messages.dtype)
        if self.prepared is None or self.prepared[0] is not data:
            self.prepared = data, _sensors(self.arena, params, data.layout, messages.dtype)
        return self.prepared

    def usable(self, messages, params):
        if isinstance(messages, jax.core.Tracer) or any(isinstance(p, jax.core.Tracer) for p in params.values()):
            return False
        return (all(d.platform == "cpu" for d in messages.devices())
                and self.forest.representable(messages, params))

    def _propagate(self, messages, data, stages):
        key = id(stages)
        if key not in data.members:
            data.members[key] = sparse_stage_arrays(self.arena, stages, data.layout)
        tables, slots, ranks, widths = data.members[key]
        return checked_execute(messages, tables, data.values, slots, ranks, widths)

    @staticmethod
    def _compact(messages, size):
        return jax.device_put(np.asarray(messages)[:size])

    def _ordinary_energy(self, messages, padded, data):
        cached = self._last_ledger
        if cached is None or cached[0] is not messages or cached[1] is not data:
            cached = messages, data, ledger(padded, data.values, *data.ledger)
            self._last_ledger = cached
        return cached[2]

    def supported(self, messages, params):
        data, _ = self._data(messages, params)
        _, supported = self._ordinary_energy(messages, self.forest.padded(messages, data), data)
        return bool(supported)

    def _local_outputs(self, messages, padded, data, sensors):
        cached = self._last_sensors
        if cached is None or cached[0] is not messages or cached[1] is not data:
            cached = messages, data, tuple(_local(padded, s) for s in sensors)
            self._last_sensors = cached
        return cached[2]

    def propagation(self, stages, original):
        if original is None:
            return None

        def propagate(messages, eta, lam, ef, go, gm, eo, em, params):
            if not self.usable(messages, params):
                return original(messages, eta, lam, ef, go, gm, eo, em, params)
            data, _ = self._data(messages, params)
            updated, failure, safe = self._propagate(self.forest.padded(messages, data), data, stages)
            if not bool(safe):
                return original(messages, eta, lam, ef, go, gm, eo, em, params)
            return self._compact(updated, len(messages)), eta, lam, ef, failure

        return propagate

    def step(self, messages, eta, lam, go, gm, ef, eo, em, params, damp=0.0, harden=True):
        if not self.usable(messages, params):
            return self.program.iter_step(messages, eta, lam, go, gm, ef, eo, em, params, damp, harden)
        data, sensors = self._data(messages, params)
        before = self.forest.padded(messages, data)
        if sensors:
            outputs = self._local_outputs(messages, before, data, sensors)
            updated, residual, status, failure, phase_safe = _phase(before, sensors, outputs, damp)
        else:
            updated, phase_safe = before, True
            residual, status, failure = jnp.zeros((), messages.dtype), jnp.int32(0), empty_failure()
        updated, other, stage_safe = self._propagate(updated, data, self.program.schedule.stages)
        if not bool(phase_safe & stage_safe):
            return self.program.iter_step(messages, eta, lam, go, gm, ef, eo, em, params, damp, harden)
        if not sensors:
            updated = _blend(before, updated, damp)
        return self._compact(updated, len(messages)), eta, lam, ef, residual, status, first_failure(failure, other)

    def schedule(self):
        p = self.program
        return replace(p, iter_step=self.step,
                       prime=self.propagation(p.schedule.prime_stages, p.prime),
                       reconstruct=self.propagation(p.schedule.forest_stages, p.reconstruct))

    def energy(self, original):
        def evaluate(messages, eta, lam, go, gm, ef, eo, em, params):
            if not self.usable(messages, params):
                return original(messages, eta, lam, go, gm, ef, eo, em, params)
            data, sensors = self._data(messages, params)
            padded = self.forest.padded(messages, data)
            value, _ = self._ordinary_energy(messages, padded, data)
            for output in self._local_outputs(messages, padded, data, sensors):
                value = value + output[-1]
            return value
        return evaluate
