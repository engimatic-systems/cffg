"""Host control for gauge-reduced mixed-GFE outer inference.

The scientific objective remains the engine's Bethe/generalised free-energy
ledger. The fixed-point residual is a numerical merit for trust-step acceptance.
Coordinate and derivative-kernel exports retain their existing import paths.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from cffg.compiled import Arena
from cffg.failure_facts import FailureAt, FailureFact, empty_failure_at
from cffg.outer_chart import (
    OuterArrays as OuterArrays,
    OuterChart as OuterChart,
    _CategoricalBlock as _CategoricalBlock,
    _PrecisionBlock as _PrecisionBlock,
    _VectorBlock as _VectorBlock,
    _linear_map as _linear_map,
    _unit_scaled as _unit_scaled,
    build_outer_chart as build_outer_chart,
    chart_arrays as chart_arrays,
    chart_coordinates as chart_coordinates,
    outer_chart_signature as outer_chart_signature,
)
from cffg.outer_batch import ChartCall, run_phases
from cffg.outer_evidence import map_evidence, offset_failure, terminal_failure
from cffg.outer_structure import OuterStructure
from cffg.outer_trust import (
    OuterKernelPlan as OuterKernelPlan,
    TrustStep as TrustStep,
    _boundary_distance as _boundary_distance,
    _make_root_diagnostics as _make_root_diagnostics,
    _make_trust_kernel as _make_trust_kernel,
)
from cffg.runtime_types import OuterTerminationReason as OuterTerminationReason


@dataclass(frozen=True)
class OuterSolveResult:
    arrays: OuterArrays
    reason: OuterTerminationReason
    iterations: int
    message_deltas: tuple[float, ...]
    free_energies: tuple[float, ...]
    outer_residual: float
    merit: float
    gradient_norm: float | None
    trust_radius: float
    accepted_steps: int
    rejected_steps: int
    inner_residual: float
    inner_code: int
    outer_map_evaluations: int = 0
    trial_evaluations: int = 0
    linear_iterations: int = 0
    solver_compilations: int = 0
    failure: FailureAt = field(default_factory=empty_failure_at)


def _root_reason(*diagnostics: float) -> OuterTerminationReason:
    if all(np.isfinite(value) for value in diagnostics):
        return OuterTerminationReason.ROOT_CONVERGED
    return OuterTerminationReason.NONFINITE_EVALUATION


def _finite(arrays: OuterArrays) -> bool:
    return all(
        bool(np.isfinite(np.asarray(value)).all()) for value in arrays
    )


@jax.jit
def _field_deltas(left, right):
    return tuple(jnp.max(jnp.abs(a - b)) for a, b in zip(left, right, strict=True) if a.size)


def _array_delta(left: OuterArrays, right: OuterArrays) -> float:
    return max(map(float, _field_deltas(left, right)), default=0.0)


@jax.jit
def _initial_distances(coordinates, mapped):
    residual = mapped - coordinates
    return residual, jnp.linalg.norm(residual), jnp.linalg.norm(coordinates)


@jax.jit
def _coordinate_distance(coordinates, mapped):
    residual = mapped - coordinates
    distance = jnp.max(jnp.abs(residual) / (1.0 + jnp.abs(coordinates)), initial=0.0)
    return residual, distance


def solve_outer(*args, stage_kernel=None, **kwargs):
    """Return phase requests when batching, otherwise run the host controller."""
    phases = outer_phases(*args, stage_kernel=stage_kernel, **kwargs)
    return phases if stage_kernel is not None else run_phases([phases])[0]


def outer_phases(
    initial: OuterArrays,
    arena: Arena | OuterStructure,
    outer_map: Callable[
        [OuterArrays], tuple[OuterArrays, jax.Array, jax.Array]
        | tuple[OuterArrays, jax.Array, jax.Array, FailureFact]
    ],
    energy: Callable[[OuterArrays], float],
    infeasible: Callable[[OuterArrays], bool],
    *,
    n_iters: int,
    tol: float,
    eliminated: dict[str, frozenset[int]] | None = None,
    kernel_factory: Callable[[OuterChart], OuterKernelPlan] | None = None,
    candidate_limit: int = 128,
    root_certificate: Callable | None = None,
    adaptive_gaussian: bool = False,
    initial_failure: FailureAt | None = None,
    host_categorical: bool = False,
    _support_restarts: int = 0,
    stage_kernel=None,
):
    """Globalize one fixed-support deterministic outer map."""
    current = initial
    dtype = np.asarray(initial.messages).dtype
    eps = np.finfo(dtype).eps
    effective_tol = max(float(tol), 64.0 * eps)
    energies: list[float] = []
    deltas: list[float] = []
    accepted = rejected = 0
    restarts = _support_restarts
    radius = 1.0
    merit = gradient_norm = outer_residual = float("inf")
    inner_residual = float("inf")
    inner_code = 0
    outer_map_evaluations = 0
    trial_evaluations = 0
    linear_iterations = 0
    solver_compilations = 0
    discovery_prefix = initial_failure or empty_failure_at()

    def stopped(*args, **kwargs):
        # A compiled prefix retains its work when the host classifies the boundary.
        if stage_kernel is not None:
            kwargs.update(outer_map_evaluations=outer_map_evaluations, trial_evaluations=trial_evaluations,
                          linear_iterations=linear_iterations, solver_compilations=solver_compilations)
        return OuterSolveResult(*args, **kwargs)

    initial_energy = energy(current)
    if np.isfinite(initial_energy):
        energies.append(initial_energy)

    # Discover structural support and a proper continuous reference before
    # freezing the chart. A changed face restarts exactly; no coordinate is
    # floored into the old face.
    restart_limit = max(
        sum(
            2
            for edge in arena.edges.values()
            if not edge.dim and not edge.ef and not edge.param_shape
            and edge.slot0 not in (eliminated or {}).get("messages", ())
        ),
        1,
    )
    while True:
        chart = build_outer_chart(arena, current, eliminated)
        if host_categorical and chart.categorical and not (chart.vectors or chart.precisions):
            chart = replace(chart, host_categorical=True)
        coordinates = chart_coordinates(chart, current)

        def evaluate(value):
            nonlocal outer_map_evaluations
            outer_map_evaluations += 1
            mapped, local_residual, local_code, fact = map_evidence(outer_map(
                chart_arrays(chart, value)
            ))
            return chart_coordinates(chart, mapped), mapped, local_residual, local_code, fact

        mapped_coordinates, mapped, local_residual, local_code, fact = evaluate(
            coordinates
        )
        inner_residual = float(local_residual)
        inner_code = int(local_code)
        discovery_failure = (
            discovery_prefix if int(discovery_prefix.fact.reason) != 0
            else terminal_failure(fact, 1)
        )
        if inner_code:
            return OuterSolveResult(
                current, OuterTerminationReason.INNER_FAILURE, 0,
                tuple(deltas), tuple(energies), outer_residual, merit,
                gradient_norm, radius, accepted, rejected,
                inner_residual, inner_code,
                outer_map_evaluations=outer_map_evaluations,
                failure=discovery_failure,
            )
        if not _finite(current) or not _finite(mapped):
            return OuterSolveResult(
                current, OuterTerminationReason.NONFINITE_EVALUATION, 0,
                tuple(deltas), tuple(energies), float("inf"), float("inf"),
                float("inf"), radius, accepted, rejected,
                inner_residual, inner_code,
                outer_map_evaluations=outer_map_evaluations,
                failure=discovery_failure,
            )
        if infeasible(current) or infeasible(mapped):
            return OuterSolveResult(
                current, OuterTerminationReason.INFEASIBLE, 0,
                tuple(deltas), tuple(energies), float("inf"), float("inf"),
                float("inf"), radius, accepted, rejected,
                inner_residual, inner_code,
                outer_map_evaluations=outer_map_evaluations,
                failure=discovery_failure,
            )
        if adaptive_gaussian and not chart.proper_reference:
            # Admission happens once, in the budgeted startup program.
            return OuterSolveResult(
                current, OuterTerminationReason.INNER_FAILURE, 0,
                tuple(deltas), tuple(energies), outer_residual, merit,
                gradient_norm, radius, accepted, rejected,
                float("inf"), 2, outer_map_evaluations=outer_map_evaluations,
                failure=discovery_failure,
            )
        if chart.support_changed(mapped.messages) or not chart.proper_reference:
            restarts += 1
            if restarts > restart_limit:
                return OuterSolveResult(
                    current,
                    OuterTerminationReason.SUPPORT_RESTART_EXHAUSTED,
                    0, tuple(deltas), tuple(energies), float("inf"),
                    float("inf"), float("inf"), radius, accepted, rejected,
                    inner_residual, inner_code,
                    outer_map_evaluations=outer_map_evaluations,
                    failure=discovery_failure,
                )
            current = mapped
            discovery_prefix = empty_failure_at()
            continue
        break

    residual_fn = lambda value: evaluate(value)[0] - value
    if chart.host_categorical:
        initial_residual = np.asarray(mapped_coordinates) - np.asarray(coordinates)
        initial_norm = np.linalg.norm(initial_residual)
        coordinate_norm = np.linalg.norm(np.asarray(coordinates))
    else:
        initial_residual, initial_norm, coordinate_norm = _initial_distances(coordinates, mapped_coordinates)
    residual_scale = chart.residual_scale(initial_residual)
    if adaptive_gaussian:
        # Gaussian whitening already fixes units; initial residuals must not reweight equations.
        residual_scale = jnp.ones_like(initial_residual)
    radius = max(float(initial_norm), 1.0)
    radius_ceiling = (
        max(
            float(coordinate_norm),
            radius,
            np.sqrt(max(chart.size, 1)),
        )
        / np.sqrt(eps)
    )
    shadow_coordinates = np.asarray(coordinates).copy()
    shadow_history_coordinates: list[np.ndarray] = []
    shadow_history_residuals: list[np.ndarray] = []

    # A damped fixed-point sequence is a cheap candidate generator for the
    # common benign case. It advances the arena arrays directly, avoiding
    # chart dispatch on every sweep, but never certifies itself.
    candidate_iterations = 0
    candidate_budget = min(candidate_limit, n_iters // 2)
    device_candidate = None
    if stage_kernel is not None and candidate_budget:
        device_candidate, candidate_context = stage_kernel(chart, candidate_limit)
    def array_delta(left, right):
        if chart.host_categorical:
            return float(np.max(np.abs(np.asarray(left.messages) - np.asarray(right.messages)), initial=0))
        return _array_delta(left, right)

    def distance_from(left, right):
        if chart.host_categorical:
            value = np.asarray(left)
            diff = np.asarray(right) - value
            return diff, np.max(np.abs(diff) / (1 + np.abs(value)), initial=0)
        return _coordinate_distance(left, right)

    while candidate_budget:
        if device_candidate is not None and candidate_iterations < candidate_budget:
            result = yield ChartCall(device_candidate, (
                current, mapped, jnp.asarray(local_residual),
                candidate_context, jnp.int32(candidate_budget - candidate_iterations),
                jnp.asarray(effective_tol, mapped.messages.dtype),
            ))
            count = int(result.count)
            outer_map_evaluations += int(result.maps)
            proposed, successor = jax.tree.map(jnp.asarray, (result.current, result.mapped))
            inner = result.inner
            if count and bool(result.advance):
                # Recheck the terminal candidate with the standalone undamped map.
                # Batch fusion can round a boundary differently from a single sweep.
                successor, inner, code, _ = map_evidence(outer_map(proposed))
                outer_map_evaluations += 1
                if (int(code) or not np.isfinite(float(inner)) or not _finite(successor)
                        or infeasible(successor) or chart.support_changed(successor.messages)):
                    # Reproduce the first failing transition and its cause on the host.
                    device_candidate = None
                    continue
            candidate_iterations += count
            current, mapped = proposed, successor
            inner_residual = float(inner)
            deltas.extend(np.asarray(result.deltas)[:count].tolist())

        raw_residual = array_delta(current, mapped)
        if raw_residual <= effective_tol:
            coordinates = chart_coordinates(chart, current)
            mapped_coordinates = chart_coordinates(chart, mapped)
            _, distance = distance_from(coordinates, mapped_coordinates)
            outer_residual = float(distance)
            current_energy = energy(current)
            mapped_energy = energy(mapped)
            ledger_stationary = (
                np.isfinite(current_energy)
                and np.isfinite(mapped_energy)
                and abs(mapped_energy - current_energy)
                <= effective_tol * (1.0 + abs(current_energy))
            )
            if (
                outer_residual <= effective_tol
                and ledger_stationary
                and chart.proper_reference
            ):
                certified = False
                if root_certificate is not None:
                    # The derivative program decodes chart coordinates before
                    # propagation. Certify that same representative of the face.
                    representative = chart_arrays(chart, coordinates)
                    check, checked_map, inner, code, _ = evaluate(coordinates)
                    forward_residual, distance = distance_from(coordinates, check)
                    checked_energy = energy(checked_map)
                    reference_energy = energy(representative)
                    if (int(code) == 0 and np.isfinite(float(inner)) and _finite(checked_map)
                            and np.isfinite(reference_energy) and np.isfinite(checked_energy)
                            and abs(checked_energy - reference_energy) <= effective_tol * (1 + abs(reference_energy))
                            and not infeasible(representative) and not infeasible(checked_map)
                            and not chart.support_changed(checked_map.messages)
                            and float(distance) <= effective_tol):
                        certified = root_certificate(representative, checked_map,
                                                     forward_residual, residual_scale)
                if certified:
                    scaled = forward_residual / (np.asarray(residual_scale) if chart.host_categorical else residual_scale)
                    merit = float(0.5 * (np.vdot(scaled, scaled) if chart.host_categorical
                                         else jnp.vdot(scaled, scaled)).real)
                    gradient_norm = None
                    reason = _root_reason(merit)
                else:
                    if kernel_factory is None:
                        root_diagnostics = _make_root_diagnostics(residual_fn)
                        root_merit, root_gradient = root_diagnostics(coordinates, residual_scale)
                    else:
                        plan = kernel_factory(chart)
                        solver_compilations += int(plan.compiled)
                        root_merit, root_gradient = plan.root_diagnostics(
                            coordinates, residual_scale, plan.context
                        )
                    outer_map_evaluations += 1
                    merit = float(root_merit)
                    gradient_norm = float(root_gradient)
                    reason = _root_reason(merit, gradient_norm)
                deltas.append(outer_residual)
                if not energies or energies[-1] != current_energy:
                    energies.append(current_energy)
                return OuterSolveResult(
                    current, reason,
                    candidate_iterations, tuple(deltas), tuple(energies),
                    outer_residual, merit, gradient_norm, radius, accepted,
                    rejected, inner_residual, inner_code,
                    outer_map_evaluations, trial_evaluations,
                    linear_iterations, solver_compilations,
                )

        if candidate_iterations == candidate_budget:
            break
        if chart.host_categorical:
            mean = 0.5 * np.asarray(current.messages) + 0.5 * np.asarray(mapped.messages)
            next_arrays = current._replace(messages=jax.device_put(mean))
        else:
            next_arrays = OuterArrays(*(0.5 * left + 0.5 * right for left, right in zip(current, mapped)))
        deltas.append(array_delta(current, next_arrays))
        current = next_arrays
        candidate_iterations += 1
        mapped, local_residual, local_code, fact = map_evidence(outer_map(current))
        outer_map_evaluations += 1
        inner_residual = float(local_residual)
        inner_code = int(local_code)
        if inner_code:
            return stopped(
                current, OuterTerminationReason.INNER_FAILURE,
                candidate_iterations, tuple(deltas), tuple(energies),
                outer_residual, merit, gradient_norm, radius, accepted,
                rejected, inner_residual, inner_code,
                failure=terminal_failure(fact, candidate_iterations + 1),
            )
        # ``current`` is a convex blend of the previous two already-valid
        # states on the same exact support face, so only the fresh map output
        # needs another finite/feasibility check here.
        if not _finite(mapped):
            return stopped(
                current, OuterTerminationReason.NONFINITE_EVALUATION,
                candidate_iterations, tuple(deltas), tuple(energies),
                float("inf"), float("inf"), float("inf"), radius,
                accepted, rejected, inner_residual, inner_code,
                failure=terminal_failure(fact, candidate_iterations + 1),
            )
        if infeasible(mapped):
            return stopped(
                current, OuterTerminationReason.INFEASIBLE,
                candidate_iterations, tuple(deltas), tuple(energies),
                float("inf"), float("inf"), float("inf"), radius,
                accepted, rejected, inner_residual, inner_code,
                failure=terminal_failure(fact, candidate_iterations + 1),
            )
        if chart.support_changed(mapped.messages):
            restarts += 1
            if restarts > restart_limit:
                return stopped(
                    current,
                    OuterTerminationReason.SUPPORT_RESTART_EXHAUSTED,
                    candidate_iterations, tuple(deltas), tuple(energies),
                    float("inf"), float("inf"), float("inf"), radius,
                    accepted, rejected, inner_residual, inner_code,
                    failure=terminal_failure(fact, candidate_iterations + 1),
                )
            restarted = yield from outer_phases(
                mapped, arena, outer_map, energy, infeasible,
                n_iters=max(n_iters - candidate_iterations, 0),
                tol=tol,
                eliminated=eliminated,
                kernel_factory=kernel_factory,
                candidate_limit=candidate_limit,
                root_certificate=root_certificate,
                adaptive_gaussian=adaptive_gaussian,
                _support_restarts=restarts,
                stage_kernel=stage_kernel,
            )
            return OuterSolveResult(
                restarted.arrays,
                restarted.reason,
                candidate_iterations + restarted.iterations,
                tuple((*deltas, *restarted.message_deltas)),
                tuple((*energies, *restarted.free_energies)),
                restarted.outer_residual,
                restarted.merit,
                restarted.gradient_norm,
                restarted.trust_radius,
                accepted + restarted.accepted_steps,
                rejected + restarted.rejected_steps,
                restarted.inner_residual,
                restarted.inner_code,
                outer_map_evaluations + restarted.outer_map_evaluations,
                trial_evaluations + restarted.trial_evaluations,
                linear_iterations + restarted.linear_iterations,
                solver_compilations + restarted.solver_compilations,
                offset_failure(restarted.failure, candidate_iterations),
            )

    n_iters -= candidate_iterations
    chart = build_outer_chart(arena, current, eliminated)
    coordinates = chart_coordinates(chart, current)

    def evaluate(value):
        nonlocal outer_map_evaluations
        outer_map_evaluations += 1
        mapped, local_residual, local_code, fact = map_evidence(outer_map(
            chart_arrays(chart, value)
        ))
        return chart_coordinates(chart, mapped), mapped, local_residual, local_code, fact

    residual_fn = lambda value: evaluate(value)[0] - value
    mapped_coordinates, mapped, local_residual, local_code, fact = evaluate(coordinates)
    inner_residual = float(local_residual)
    inner_code = int(local_code)
    if chart.host_categorical:
        initial_residual = np.asarray(mapped_coordinates) - np.asarray(coordinates)
        initial_norm = np.linalg.norm(initial_residual)
        coordinate_norm = np.linalg.norm(np.asarray(coordinates))
    else:
        initial_residual, initial_norm, coordinate_norm = _initial_distances(coordinates, mapped_coordinates)
    residual_scale = chart.residual_scale(initial_residual)
    if adaptive_gaussian:
        # Whitened coordinates are dimensionless; initially exact rows retain unit weight.
        residual_scale = jnp.maximum(residual_scale, 1.0)
    radius = max(float(initial_norm), 1.0)
    radius_ceiling = (
        max(
            float(coordinate_norm),
            radius,
            np.sqrt(max(chart.size, 1)),
        )
        / np.sqrt(eps)
    )
    shadow_coordinates = np.asarray(coordinates).copy()
    shadow_history_coordinates = []
    shadow_history_residuals = []
    if kernel_factory is None:
        plan = OuterKernelPlan(
            _make_trust_kernel(residual_fn, chart.size),
            _make_root_diagnostics(residual_fn),
            None,
            True,
        )
    else:
        plan = kernel_factory(chart)
    solver_compilations += int(plan.compiled)
    trust_kernel = plan.trust

    completed = 0
    if stage_kernel is not None and chart.size and n_iters:
        # Trace storage is bounded by iterations, never by the size of the arena.
        capacity = 1 << (n_iters - 1).bit_length()
        device_trust, context = stage_kernel(chart, capacity, plan.trust)
        fixed = yield ChartCall(device_trust, (
            current, coordinates, residual_scale,
            jnp.asarray(radius, coordinates.dtype), jnp.asarray(radius_ceiling, coordinates.dtype),
            jnp.asarray(inner_residual, coordinates.dtype), context, jnp.int32(n_iters),
            jnp.asarray(effective_tol, coordinates.dtype),
        ))
        accepted = int(fixed.accepted)
        rejected = int(fixed.rejected)
        completed = accepted + rejected
        outer_map_evaluations += int(fixed.maps)
        trial_evaluations += int(fixed.trials)
        linear_iterations += int(fixed.linear)
        if completed:
            coordinates = jnp.asarray(fixed.value)
            current = jax.tree.map(jnp.asarray, fixed.arrays)
            deltas.extend(np.asarray(fixed.deltas)[:accepted].tolist())
            energies.extend(np.asarray(fixed.energies)[:accepted].tolist())
            radius, merit = float(fixed.radius), float(fixed.merit)
            outer_residual, gradient_norm = float(fixed.norm), float(fixed.gradient)
            inner_residual = float(fixed.inner)
            shadow_coordinates = np.asarray(fixed.shadow).copy()
            length = int(fixed.history)
            shadow_history_coordinates = list(np.asarray(fixed.points)[-length:])
            shadow_history_residuals = list(np.asarray(fixed.residuals)[-length:])

    for iteration in range(completed, n_iters + 1):
        mapped_coordinates, mapped, local_residual, local_code, fact = evaluate(
            coordinates
        )
        inner_residual = float(local_residual)
        inner_code = int(local_code)
        if inner_code:
            return stopped(
                current, OuterTerminationReason.INNER_FAILURE,
                candidate_iterations + iteration,
                tuple(deltas), tuple(energies), outer_residual, merit,
                gradient_norm, radius, accepted, rejected,
                inner_residual, inner_code,
                failure=terminal_failure(fact, candidate_iterations + iteration + 1),
            )
        if not _finite(current) or not _finite(mapped):
            return stopped(
                current, OuterTerminationReason.NONFINITE_EVALUATION,
                candidate_iterations + iteration,
                tuple(deltas), tuple(energies), float("inf"), float("inf"),
                float("inf"), radius, accepted, rejected,
                inner_residual, inner_code,
                failure=terminal_failure(fact, candidate_iterations + iteration + 1),
            )
        if infeasible(current) or infeasible(mapped):
            return stopped(
                current, OuterTerminationReason.INFEASIBLE,
                candidate_iterations + iteration,
                tuple(deltas), tuple(energies), float("inf"), float("inf"),
                float("inf"), radius, accepted, rejected,
                inner_residual, inner_code,
                failure=terminal_failure(fact, candidate_iterations + iteration + 1),
            )
        if chart.support_changed(mapped.messages):
            restarts += 1
            if restarts > restart_limit:
                return stopped(
                    current,
                    OuterTerminationReason.SUPPORT_RESTART_EXHAUSTED,
                    candidate_iterations + iteration,
                    tuple(deltas), tuple(energies), float("inf"),
                    float("inf"), float("inf"), radius, accepted, rejected,
                    inner_residual, inner_code,
                    failure=terminal_failure(fact, candidate_iterations + iteration + 1),
                )
            restarted = yield from outer_phases(
                mapped,
                arena,
                outer_map,
                energy,
                infeasible,
                n_iters=max(n_iters - iteration, 0),
                tol=tol,
                eliminated=eliminated,
                kernel_factory=kernel_factory,
                candidate_limit=candidate_limit,
                root_certificate=root_certificate,
                adaptive_gaussian=adaptive_gaussian,
                _support_restarts=restarts,
                stage_kernel=stage_kernel,
            )
            return OuterSolveResult(
                restarted.arrays,
                restarted.reason,
                candidate_iterations + iteration + restarted.iterations,
                tuple((*deltas, *restarted.message_deltas)),
                tuple((*energies, *restarted.free_energies)),
                restarted.outer_residual,
                restarted.merit,
                restarted.gradient_norm,
                restarted.trust_radius,
                accepted + restarted.accepted_steps,
                rejected + restarted.rejected_steps,
                restarted.inner_residual,
                restarted.inner_code,
                outer_map_evaluations + restarted.outer_map_evaluations,
                trial_evaluations + restarted.trial_evaluations,
                linear_iterations + restarted.linear_iterations,
                solver_compilations + restarted.solver_compilations,
                offset_failure(restarted.failure, candidate_iterations + iteration),
            )
        residual, distance = distance_from(coordinates, mapped_coordinates)
        outer_residual = float(distance)
        current_energy = energy(current)
        mapped_energy = energy(mapped)
        ledger_stationary = (
            np.isfinite(current_energy)
            and np.isfinite(mapped_energy)
            and abs(mapped_energy - current_energy)
            <= effective_tol * (1.0 + abs(current_energy))
        )
        if (
            outer_residual <= effective_tol
            and ledger_stationary
            and chart.proper_reference
        ):
            scaled_residual = residual / residual_scale
            merit = 0.5 * float(
                jnp.vdot(scaled_residual, scaled_residual).real
            )
            root_merit, root_gradient = plan.root_diagnostics(
                coordinates,
                residual_scale,
                plan.context,
            )
            outer_map_evaluations += 1
            gradient_norm = float(root_gradient)
            deltas.append(outer_residual)
            if not energies or energies[-1] != current_energy:
                energies.append(current_energy)
            return OuterSolveResult(
                current, _root_reason(merit, float(root_merit), gradient_norm),
                candidate_iterations + iteration,
                tuple(deltas), tuple(energies), outer_residual, merit,
                gradient_norm,
                radius, accepted, rejected, inner_residual, inner_code,
                outer_map_evaluations, trial_evaluations,
                linear_iterations, solver_compilations,
            )
        if iteration == n_iters:
            break

        scaled_residual = residual / residual_scale
        merit = 0.5 * float(jnp.vdot(scaled_residual, scaled_residual).real)
        host_coordinates = np.asarray(coordinates)
        shadow_mapped_coordinates, shadow_mapped, shadow_inner, shadow_code, _ = (
            evaluate(jnp.asarray(shadow_coordinates))
        )
        shadow_residual = (
            np.asarray(shadow_mapped_coordinates) - shadow_coordinates
        )
        shadow_arrays = chart_arrays(
            chart, jnp.asarray(shadow_coordinates)
        )
        shadow_outer_residual = float(
            np.max(
                np.abs(shadow_residual)
                / (1.0 + np.abs(shadow_coordinates)),
                initial=0.0,
            )
        )
        shadow_energy = energy(shadow_arrays)
        shadow_mapped_energy = energy(shadow_mapped)
        shadow_root = (
            int(shadow_code) == 0
            and np.isfinite(float(shadow_inner))
            and _finite(shadow_arrays)
            and _finite(shadow_mapped)
            and not infeasible(shadow_arrays)
            and not infeasible(shadow_mapped)
            and not chart.support_changed(shadow_mapped.messages)
            and shadow_outer_residual <= effective_tol
            and np.isfinite(shadow_energy)
            and np.isfinite(shadow_mapped_energy)
            and abs(shadow_mapped_energy - shadow_energy)
            <= effective_tol * (1.0 + abs(shadow_energy))
        )
        if shadow_root:
            shadow_scaled = jnp.asarray(shadow_residual) / residual_scale
            shadow_merit = 0.5 * float(
                jnp.vdot(shadow_scaled, shadow_scaled).real
            )
            diagnostic_merit, shadow_gradient = plan.root_diagnostics(
                jnp.asarray(shadow_coordinates),
                residual_scale,
                plan.context,
            )
            outer_map_evaluations += 1
            deltas.append(shadow_outer_residual)
            energies.append(shadow_energy)
            return OuterSolveResult(
                shadow_arrays,
                _root_reason(shadow_merit, float(diagnostic_merit), float(shadow_gradient)),
                candidate_iterations + iteration,
                tuple(deltas),
                tuple(energies),
                shadow_outer_residual,
                shadow_merit,
                float(shadow_gradient),
                radius,
                accepted + 1,
                rejected,
                float(shadow_inner),
                int(shadow_code),
                outer_map_evaluations,
                trial_evaluations,
                linear_iterations,
                solver_compilations,
            )
        if not (
            int(shadow_code) == 0
            and np.isfinite(float(shadow_inner))
            and np.isfinite(shadow_residual).all()
            and np.isfinite(shadow_energy)
            and np.isfinite(shadow_mapped_energy)
        ):
            # A rejected auxiliary proposal cannot enter the least-squares history.
            shadow_coordinates = host_coordinates.copy()
            shadow_residual = np.asarray(residual).copy()
            shadow_history_coordinates.clear()
            shadow_history_residuals.clear()
        shadow_history_coordinates.append(shadow_coordinates.copy())
        shadow_history_residuals.append(shadow_residual.copy())
        shadow_history_coordinates = shadow_history_coordinates[-6:]
        shadow_history_residuals = shadow_history_residuals[-6:]
        accelerated_step = np.zeros_like(host_coordinates)
        has_accelerated_step = False
        if len(shadow_history_coordinates) >= 2:
            ys = np.stack(shadow_history_coordinates)
            rs = np.stack(shadow_history_residuals)
            delta_y = np.diff(ys, axis=0).T
            delta_r = np.diff(rs, axis=0).T
            scaled_delta_r = delta_r / np.asarray(residual_scale)[:, None]
            rank_threshold = (
                eps * max(scaled_delta_r.shape)
            )
            coefficients = np.linalg.lstsq(
                scaled_delta_r,
                shadow_residual / np.asarray(residual_scale),
                rcond=rank_threshold,
            )[0]
            shadow_step = (
                shadow_residual
                - (delta_y + delta_r) @ coefficients
            )
        else:
            shadow_step = 0.5 * shadow_residual
        shadow_trial = shadow_coordinates + shadow_step
        shadow_valid = (
            int(shadow_code) == 0
            and np.isfinite(float(shadow_inner))
            and np.isfinite(shadow_trial).all()
            and _finite(shadow_mapped)
            and not chart.support_changed(shadow_mapped.messages)
        )
        if shadow_valid:
            shadow_coordinates = shadow_trial
            accelerated_step = shadow_coordinates - host_coordinates
            has_accelerated_step = bool(
                np.isfinite(accelerated_step).all()
            )
        radius_floor = np.sqrt(eps) * max(
            float(jnp.linalg.norm(coordinates)), 1.0
        )
        values = trust_kernel(
            coordinates,
            residual_scale,
            jnp.asarray(radius, coordinates.dtype),
            jnp.asarray(accelerated_step),
            jnp.asarray(has_accelerated_step),
            plan.context,
        )
        outer_map_evaluations += 1
        linear_iterations += int(values[10])
        step = TrustStep(
            values[0], float(values[1]), float(values[2]), bool(values[3]),
            bool(values[4]), bool(values[5]),
        )
        gradient_norm = step.gradient_norm
        gradient_floor = (
            eps
            * max(chart.size, 1)
            * max(float(jnp.linalg.norm(scaled_residual)), 1.0)
        )
        if not step.finite:
            return stopped(
                current, OuterTerminationReason.NONFINITE_EVALUATION,
                candidate_iterations + iteration,
                tuple(deltas), tuple(energies), outer_residual,
                merit, gradient_norm, radius, accepted, rejected,
                inner_residual, inner_code,
            )
        if gradient_norm <= gradient_floor:
            return stopped(
                current, OuterTerminationReason.STATIONARY_NONROOT,
                candidate_iterations + iteration,
                tuple(deltas), tuple(energies), outer_residual, merit,
                gradient_norm, radius, accepted, rejected,
                inner_residual, inner_code,
            )
        prediction_floor = eps * max(merit, np.finfo(dtype).tiny)
        if step.predicted_reduction <= prediction_floor:
            reason = (
                OuterTerminationReason.LINEAR_SOLVE_BUDGET
                if step.linear_exhausted
                else OuterTerminationReason.STAGNATION
            )
            return stopped(
                current, reason, candidate_iterations + iteration,
                tuple(deltas), tuple(energies),
                outer_residual, merit, gradient_norm, radius, accepted,
                rejected, inner_residual, inner_code,
            )

        def candidate(candidate_step, prediction):
            nonlocal trial_evaluations
            trial_evaluations += 1
            candidate_coordinates = coordinates + candidate_step
            (candidate_mapped_coordinates, candidate_mapped, candidate_inner,
             candidate_code, candidate_fact) = evaluate(candidate_coordinates)
            candidate_arrays = chart_arrays(chart, candidate_coordinates)
            candidate_residual = (
                candidate_mapped_coordinates - candidate_coordinates
            ) / residual_scale
            candidate_merit = 0.5 * float(
                jnp.vdot(candidate_residual, candidate_residual).real
            )
            candidate_energy = energy(candidate_arrays)
            valid = (
                int(candidate_code) == 0
                and np.isfinite(float(candidate_inner))
                and _finite(candidate_arrays)
                and _finite(candidate_mapped)
                and np.isfinite(candidate_merit)
                and np.isfinite(candidate_energy)
                and not infeasible(candidate_arrays)
                and not infeasible(candidate_mapped)
                and not chart.support_changed(candidate_mapped.messages)
            )
            actual_reduction = (
                merit - candidate_merit if valid else -float("inf")
            )
            ratio_value = actual_reduction / prediction
            return (
                candidate_coordinates,
                candidate_arrays,
                candidate_inner,
                candidate_code,
                candidate_merit,
                candidate_energy,
                valid,
                actual_reduction,
                ratio_value,
                float(jnp.linalg.norm(candidate_step)) >= radius,
                candidate_fact,
            )

        trials = [candidate(step.step, step.predicted_reduction)]
        for fixed_candidate, fixed_prediction in zip(
            values[8], values[9]
        ):
            prediction = float(fixed_prediction)
            if (
                prediction >= 0.1 * step.predicted_reduction
                and not np.array_equal(
                    np.asarray(fixed_candidate),
                    np.asarray(step.step),
                )
            ):
                fixed_trial = candidate(fixed_candidate, prediction)
                trials.append(fixed_trial)
        if has_accelerated_step:
            for accelerated_candidate, accelerated_prediction in zip(
                values[6], values[7]
            ):
                prediction = float(accelerated_prediction)
                if (
                    prediction > prediction_floor
                    and not np.array_equal(
                        np.asarray(accelerated_candidate),
                        np.asarray(step.step),
                    )
                ):
                    trials.append(
                        candidate(accelerated_candidate, prediction)
                    )
        acceptable = [
            trial
            for trial in trials
            if trial[6] and trial[8] >= 0.01 and trial[7] > 0.0
        ]
        if acceptable:
            selected = max(acceptable, key=lambda trial: trial[7])
        else:
            selected = max(trials, key=lambda trial: trial[8])
        (
            trial_coordinates,
            trial,
            trial_inner,
            trial_code,
            trial_merit,
            trial_energy,
            trial_valid,
            actual,
            ratio,
            selected_boundary,
            trial_fact,
        ) = selected
        if ratio < 0.25:
            radius *= 0.25
        elif ratio > 0.75 and (step.hit_boundary or selected_boundary):
            radius = min(2.0 * radius, radius_ceiling)

        if trial_valid and ratio >= 0.01 and actual > 0.0:
            delta = _array_delta(current, trial)
            deltas.append(delta)
            current = trial
            coordinates = trial_coordinates
            energies.append(trial_energy)
            merit = trial_merit
            inner_residual = float(trial_inner)
            inner_code = int(trial_code)
            accepted += 1
        else:
            rejected += 1

        if radius <= radius_floor:
            return OuterSolveResult(
                current, OuterTerminationReason.TRUST_REGION_COLLAPSED,
                candidate_iterations + iteration + 1,
                tuple(deltas), tuple(energies),
                outer_residual, merit, gradient_norm, radius, accepted,
                rejected, inner_residual, inner_code,
                outer_map_evaluations, trial_evaluations,
                linear_iterations, solver_compilations,
                failure=(
                    terminal_failure(trial_fact, candidate_iterations + iteration + 1)
                    if not any(trial[6] for trial in trials)
                    else empty_failure_at()
                ),
            )

    return OuterSolveResult(
        current, OuterTerminationReason.ITERATION_BUDGET,
        candidate_iterations + n_iters,
        tuple(deltas), tuple(energies), outer_residual, merit,
        gradient_norm, radius, accepted, rejected,
        inner_residual, inner_code,
        outer_map_evaluations, trial_evaluations,
        linear_iterations, solver_compilations,
    )
