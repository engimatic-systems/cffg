"""Capacity-bucketed ScheduleProgram stages using registered local updates."""

from collections import defaultdict
from dataclasses import dataclass, field
from functools import partial
from itertools import groupby
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from cffg import efrules, gauss, kernels, rules
from cffg.compiled import NEG
from cffg.execution.owners import SCHEDULED_EXECUTORS
from cffg.execution.failures import output_failure
from cffg.execution.registered import ef_parameter_paths
from cffg.failure_facts import empty_failure, first_failure
from cffg.schedule import BatchStage


def validate_policy(policy, limit):
    if policy not in ("auto", "none", "bucketed"):
        raise ValueError("bucket_policy must be 'auto', 'none' or 'bucketed'")
    if not isinstance(limit, int) or limit < 0:
        raise ValueError("stage_unroll_limit must be a nonnegative integer")


def capacity(count):
    return 0 if not count else 1 << (int(count) - 1).bit_length()


def _pad_bank(values):
    extra = capacity(len(values)) - len(values)
    if not extra:
        return values
    return jnp.pad(values, ((0, extra),) + ((0, 0),) * (values.ndim - 1))


@dataclass(frozen=True)
class Rule:
    """Static fields consumed by the local executor, independent of arena addresses."""

    kind: str
    type: str
    roles: tuple
    cards: tuple
    dims: tuple
    observed_role: int | None
    taps: tuple
    signature: tuple
    kernel: object = field(compare=False, hash=False)
    plan: object = field(compare=False, hash=False)
    mode: str = "bp"

    @property
    def name(self):
        return self.type


class Addresses(NamedTuple):
    gather: tuple
    scatter: tuple
    rows: jax.Array
    ranks: jax.Array
    active: jax.Array
    observations: tuple
    taps: tuple


def _indices(index, slots, sizes):
    return tuple(index(slots[:, role], size).astype(np.int32)
                 for role, size in enumerate(sizes))


def _addresses(arena, group, stage, width, ranks):
    n = len(stage.rows)
    active = np.arange(width) < n
    # Replicating one real row keeps inactive solves in the rule's domain.
    rows = np.resize(stage.rows, width).astype(np.int32)
    read, write = np.asarray(group.gather)[rows], np.asarray(group.scatter)[rows]
    obs = ()
    taps = ()
    if stage.kind == "disc":
        gather = (_indices(arena.message_indices, read, group.cards),)
        scatter = (_indices(arena.message_indices, write, group.cards),)
    elif stage.kind == "gauss":
        indices = (arena.g_eta_indices, arena.g_lam_indices)
        gather = tuple(_indices(index, read, group.dims) for index in indices)
        scatter = tuple(_indices(index, write, group.dims) for index in indices)
        if group.obs_rows is not None:
            obs_rows = np.asarray(group.obs_rows)[rows]
            obs = (arena.g_obs_indices(obs_rows, group.observed_dim), obs_rows)
        taps = tuple((np.asarray(tap.indices)[rows], np.asarray(tap.rows)[rows]) for tap in group.taps)
    else:
        gather, scatter = (read,), (write,)
        if group.obs_rows is not None:
            obs_rows = np.asarray(group.obs_rows)[rows]
            obs = (obs_rows, obs_rows)
    return Addresses(gather, scatter, rows, ranks[rows], active, obs, taps)


def _read(bank, indices, sizes, fill):
    width = max(sizes)
    return jnp.stack([
        jnp.pad(bank[index], ((0, 0),) + ((0, width - size),) * (index.ndim - 1),
                constant_values=fill)
        for index, size in zip(indices, sizes, strict=True)
    ], axis=1)


def _write(bank, indices, values, active):
    for index, value in zip(indices, values, strict=True):
        mask = active.reshape((-1,) + (1,) * (index.ndim - 1))
        bank = bank.at[jnp.where(mask, index, len(bank))].set(value, mode="drop")
    return bank


@partial(jax.jit, static_argnames=("rule", "executors", "op"))
def run_stages(rule, executors, op, addresses, banks, observations, parameters):
    """All edit-dependent operands, including the stage order, are device arrays."""
    plan = rule if rule.plan is None else rule.plan

    def update(carry, stage):
        banks, previous = carry
        local = {key: values[stage.rows] for key, values in parameters.items()}
        values, mask = observations
        observed, bound = ((values[stage.observations[0]], mask[stage.observations[1]])
                           if stage.observations else (None, None))
        for role, (index, row) in zip(rule.taps, stage.taps, strict=True):
            local[f"point{role}"] = values[index]
            local[f"bound{role}"] = (row >= 0) & (mask[jnp.maximum(row, 0)] != 0)
        if rule.kind == "disc":
            messages, = banks
            inputs = _read(messages, stage.gather[0], rule.cards, NEG)
            delta = executors.discrete(plan, inputs, local, op)
            fact, _ = output_failure(rule, delta, "disc", stage.ranks,
                                     discrete_dtype=messages.dtype, active=stage.active)
            outputs = (jnp.maximum(delta.outgoing[:, i, :k], NEG) for i, k in enumerate(rule.cards))
            banks = (_write(messages, stage.scatter[0], outputs, stage.active),)
        elif rule.kind == "gauss":
            eta, lam = banks
            inputs = (_read(bank, indices, rule.dims, 0)
                      for bank, indices in zip(banks, stage.gather, strict=True))
            delta = executors.gaussian(plan, *inputs, local, observed, bound)
            fact, _ = output_failure(rule, delta, "gauss", stage.ranks,
                                     gaussian_dtypes=(eta.dtype, lam.dtype), active=stage.active)
            eta_rows, lam_rows = zip(*delta.outgoing, strict=True)
            banks = (_write(eta, stage.scatter[0], eta_rows, stage.active),
                     _write(lam, stage.scatter[1], lam_rows, stage.active))
        else:
            eta, = banks
            delta = executors.exponential_family(plan, eta[stage.gather[0]], local, observed, bound)
            fact, _ = output_failure(rule, delta, "ef", stage.ranks,
                                     ef_dtype=eta.dtype, active=stage.active)
            banks = (_write(eta, stage.scatter, (delta.outgoing.astype(eta.dtype),), stage.active),)
        return (banks, first_failure(previous, fact)), None

    result, _ = jax.lax.scan(update, (banks, empty_failure()), addresses)
    return result


def _run(arena, stages, op, executors, failures):
    first = stages[0]
    groups = {"disc": arena.groups, "gauss": arena.gauss_groups, "ef": arena.ef_groups}
    g = groups[first.kind][first.group]
    kernel = getattr(g, "kernel", None)
    callback = None
    if first.kind == "disc":
        callback = rules.BP_UPDATES.get(g.type)
    elif first.kind == "ef":
        kernel = kernels.KERNELS.get(g.type)
        callback = efrules.equality_messages if kernel is None else kernel.message
    elif kernel is None:
        callback = gauss.equality_messages
    # Injected executors may inspect additional fields of the actual plan.
    plan = None if executors == SCHEDULED_EXECUTORS else g
    rule = Rule(first.kind, g.type, g.roles, getattr(g, "cards", ()), getattr(g, "dims", ()),
                getattr(g, "observed_role", None), tuple(t.role for t in getattr(g, "taps", ())),
                (id(kernel), callback, id(plan)), kernel, plan)
    width = capacity(max(len(s.rows) for s in stages))
    ranks = failures.ranks(g.members)
    addresses = jax.tree.map(lambda *a: np.stack(a), *(
        _addresses(arena, g, stage, width, ranks) for stage in stages
    ))
    paths = ef_parameter_paths(g) if first.kind == "ef" else g.parameter_paths
    return BatchRun(rule, executors, op, paths, addresses)


class BatchRun(eqx.Module):
    rule: Rule = eqx.field(static=True)
    executors: object = eqx.field(static=True)
    op: object = eqx.field(static=True)
    paths: tuple = eqx.field(static=True)
    addresses: Addresses

    def __call__(self, *args):
        return self.apply(self.addresses, *args)

    def apply(self, addresses, messages, eta, precision, ef, g_obs, g_mask, ef_obs, ef_mask, params):
        rule = self.rule
        buffers = [messages, eta, precision, ef]
        if rule.kind == "disc":
            slots, obs = (0,), (None, None)
        elif rule.kind == "gauss":
            slots, obs = (1, 2), (g_obs, g_mask)
        else:
            slots, obs = (3,), (ef_obs, ef_mask)
        if rule.plan is None:
            local = {key: _pad_bank(params[path]) for key, path in self.paths}
        else:
            select = self.executors.ef_parameters if rule.kind == "ef" else self.executors.parameters
            local = jax.tree.map(_pad_bank, select(rule.plan, params, None))
        banks = tuple(_pad_bank(buffers[i]) for i in slots)
        result, failure = run_stages(rule, self.executors, self.op, addresses, banks,
                                     jax.tree.map(_pad_bank, obs), local)
        for i, bank in zip(slots, result, strict=True):
            buffers[i] = bank[:len(buffers[i])]
        return *buffers, failure


class StageBlock(eqx.Module):
    """Dispatch an ordered stream of stages to a reusable set of native batch kernels."""
    batches: tuple[BatchRun, ...]
    order: np.ndarray

    @eqx.filter_jit
    def __call__(self, messages, eta, precision, ef, *context):
        def branch(batch):
            def apply(inputs):
                index, banks = inputs
                stage = jax.tree.map(lambda x: jax.lax.dynamic_slice_in_dim(x, index, 1), batch.addresses)
                return batch.apply(stage, *banks, *context)
            return apply

        branches = tuple(branch(batch) for batch in self.batches)

        def advance(carry, instruction):
            banks, failure = carry
            selector, index = instruction
            def fire(_):
                *updated, fact = jax.lax.switch(selector, branches, (index, banks))
                return tuple(updated), first_failure(failure, fact)
            return jax.lax.cond(selector >= 0, fire, lambda _: carry, None), None

        banks = messages, eta, precision, ef
        (banks, failure), _ = jax.lax.scan(advance, (banks, empty_failure()), self.order)
        return *banks, failure


def _signature(stage):
    return stage.kind, stage.group, capacity(len(stage.rows))


def _batches(arena, stages, op, executors, failures):
    runs = [(key, tuple(run)) for key, run in groupby(stages, _signature)]
    grouped = defaultdict(list)
    for key, run in runs:
        grouped[key].extend(run)
    # Short schedules preserve fusion. Interleaved repetitions share each branch's code.
    if len(runs) <= 4 or len(grouped) == len(runs):
        for _, run in runs:
            yield _run(arena, run, op, executors, failures)
        return
    keys = sorted(grouped)
    branches = []
    for key in keys:
        rows = grouped[key]
        padded = rows + [rows[-1]] * (capacity(len(rows)) - len(rows))
        branches.append(_run(arena, padded, op, executors, failures))
    selectors = {key: i for i, key in enumerate(keys)}
    offsets = defaultdict(int)
    order = np.full((capacity(len(stages)), 2), -1, dtype=np.int32)
    for i, stage in enumerate(stages):
        key = _signature(stage)
        order[i] = selectors[key], offsets[key]
        offsets[key] += 1
    yield StageBlock(tuple(branches), order)


def bucket_runs(arena, stages, op, executors, failures):
    """Retain specialized scans and group ordinary runs between them."""
    for ordinary, run in groupby(stages, lambda stage: isinstance(stage, BatchStage)):
        if ordinary:
            yield from _batches(arena, tuple(run), op, executors, failures)
        else:
            yield from run
