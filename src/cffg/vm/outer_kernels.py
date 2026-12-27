"""Shared derivative programs over dynamic chart, schedule and state operands."""

from dataclasses import dataclass, field
from functools import lru_cache, partial
from typing import NamedTuple, Protocol

import equinox as eqx
import jax
import numpy as np

from cffg.vm.adaptive_proposals import make_adaptive_proposals
from cffg.vm.fixed_point import RootProgram, root_context
from cffg.vm.outer import OuterChart, OuterKernelPlan, _make_root_diagnostics, _make_trust_kernel
from cffg.vm.outer_batch import ChartKernel
from cffg.vm.outer_candidate import make_candidate
from cffg.vm.outer_fixed import make_fixed_controller
from cffg.vm.runtime_types import State

type HardBlock = tuple[np.ndarray, np.ndarray, jax.Array]


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _BoundOperation:
    """Expose only arrays to jit/vmap, preserving a callable's static controls."""

    operands: tuple
    structure: object = field(metadata={"static": True})
    constants: tuple = field(metadata={"static": True})

    @classmethod
    def bind(cls, operation):
        if operation is None:
            return None
        leaves, structure = jax.tree.flatten(operation)
        return cls(tuple(x for x in leaves if eqx.is_array(x)), structure,
                   tuple((i, x) for i, x in enumerate(leaves) if not eqx.is_array(x)))

    def __call__(self, *args):
        constants = dict(self.constants)
        operands = iter(self.operands)
        leaves = [constants[i] if i in constants else next(operands)
                  for i in range(self.structure.num_leaves)]
        return jax.tree.unflatten(self.structure, leaves)(*args)


class _Execution(NamedTuple):
    chart: object
    step: _BoundOperation
    reconstruct: _BoundOperation | None
    ledger: _BoundOperation | None
    hard_indices: tuple

    def program(self):
        return RootProgram(self.chart, self.step, self.reconstruct, self.hard_indices)


def _residual(value, context):
    return context.execution.program().residual(value, context)


@lru_cache(maxsize=128)
def _derivatives(size, trust_factory, diagnostics_factory):
    return trust_factory(_residual, size), diagnostics_factory(_residual)


@jax.jit
def _propose(initial, context, budget, tolerance):
    op = make_adaptive_proposals(context.execution.program(), context.execution.ledger)
    return op.__wrapped__(initial, context, budget, tolerance)


def _candidate(capacity, current, mapped, inner, context, budget, tolerance):
    return make_candidate(context.execution.program(), capacity)(current, mapped, inner,
                                                                  context, budget, tolerance)


def _fixed(capacity, trust, current, value, scale, radius, ceiling, inner, context, budget, tol):
    operation = make_fixed_controller(context.execution.program(), trust, context.execution.ledger, capacity)
    return operation(current, value, scale, radius, ceiling, inner, context, budget, tol)


@lru_cache(maxsize=128)
def _stage(capacity, trust):
    return ChartKernel.build(partial(_candidate, capacity) if trust is None else partial(_fixed, capacity, trust))


class KernelPlanProvider(Protocol):
    def __call__(
        self, chart: OuterChart, state: State, hard_blocks: list[HardBlock]
    ) -> OuterKernelPlan: ...


class OuterKernelProvider:
    """Record local plan use while module-level kernels share machine code."""

    def __init__(self):
        self.cache = {}
        self.stages = {}
        self._operations = None

    def _context(self, chart, state, hard_blocks, step, reconstruct, ledger):
        hooks = step, reconstruct, ledger
        if self._operations is None or any(a is not b for a, b in zip(hooks, self._operations[0])):
            self._operations = hooks, tuple(_BoundOperation.bind(op) for op in hooks)
        execution = _Execution(chart.program.tables, *self._operations[1],
                               tuple((i, j) for i, j, _ in hard_blocks))
        return root_context(chart, state, tuple(hot for _, _, hot in hard_blocks))._replace(
            execution=execution)

    def stage(self, chart, state, hard_blocks, *, iter_step, reconstruct, capacity, trust=None, ledger=None):
        kernel = _stage(capacity, trust)
        self.stages[capacity, trust] = kernel
        return kernel, self._context(chart, state, hard_blocks, iter_step, reconstruct, ledger)

    def plan(self, chart, state, hard_blocks, *, iter_step, reconstruct, belief_kernel=None):
        context = self._context(chart, state, hard_blocks, iter_step, reconstruct, belief_kernel)
        leaves, structure = jax.tree.flatten(context)
        factories = _make_trust_kernel, _make_root_diagnostics
        key = structure, tuple((a.shape, a.dtype) for a in leaves), factories, _propose
        compiled = key not in self.cache
        if compiled:
            self.cache[key] = (*_derivatives(chart.size, *factories), None if belief_kernel is None else _propose)
        trust, diagnostics, proposal = self.cache[key]
        return OuterKernelPlan(trust, diagnostics, context, compiled, proposal)
