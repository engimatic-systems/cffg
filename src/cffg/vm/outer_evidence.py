"""Auxiliary outer-map evidence, independent of numerical solver decisions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

from cffg.kernels._immutable import FrozenArray
from cffg.vm.runtime_types import OuterTerminationReason, State

from cffg.kernels.failure_facts import (
    FailureAt, FailureFact, FailurePhase, empty_failure, empty_failure_at, in_phase,
)

if TYPE_CHECKING:
    from cffg.vm.outer import OuterSolveResult


def map_evidence(output):
    """Accept legacy numerical triples and maps with an auxiliary fourth leaf."""
    arrays, residual, code, *auxiliary = output
    return arrays, residual, code, auxiliary[0] if auxiliary else empty_failure()


def terminal_failure(fact: FailureFact, attempt: int) -> FailureAt:
    """Call only at terminal host decisions, never inside derivative traces."""
    return FailureAt(
        in_phase(fact, FailurePhase.OUTER),
        jnp.where(fact.reason != 0, jnp.int32(attempt), jnp.int32(-1)),
    )


def offset_failure(failure: FailureAt, completed: int) -> FailureAt:
    """Translate an inner solve's attempt without turning absence into evidence."""
    return failure._replace(iteration=jnp.where(
        failure.fact.reason != 0, failure.iteration + completed, failure.iteration,
    ))


@dataclass(frozen=True)
class OuterOutcome:
    """Accumulated work plus the last solve's own numerical diagnostics."""

    state: State
    reason: OuterTerminationReason
    iterations: int = 0
    message_deltas: FrozenArray = ()
    free_energies: FrozenArray = ()
    residual: float = float("inf")
    inner_code: int = 0
    inner_residual: float = 0.0
    tolerance_requested: bool = False
    functional_pending: bool = False
    functional_failure: bool = False
    last_solve: OuterSolveResult | None = None
    accepted_steps: int = 0
    rejected_steps: int = 0
    outer_map_evaluations: int = 0
    trial_evaluations: int = 0
    linear_iterations: int = 0
    solver_compilations: int = 0
    initial_rejection: bool = False
    failure: FailureAt = field(default_factory=empty_failure_at)

    def __post_init__(self):
        for name in ("message_deltas", "free_energies"):
            values = np.asarray(getattr(self, name), dtype=np.float64)
            if values.ndim != 1:
                raise ValueError(f"{name} must be a one-dimensional trace")
            object.__setattr__(self, name, FrozenArray(values))
