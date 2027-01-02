"""Belief free energy and decoded assignment scoring, without run control."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import fsum, isfinite
from types import MappingProxyType

import jax
import jax.numpy as jnp
import numpy as np

from cffg.vm.readouts.energy import EnergyRows, sum_nodes
from cffg.kernels import efrules
from cffg.vm import ledger_terms as terms
from cffg.compiler.compiled import Arena, ConstraintPlan
from cffg.vm.execution import parameters as _parameters
from cffg.vm.execution.support import host_log_support
from cffg.vm.execution.transport import _disc_both, _disc_rows
from cffg.kernels.runtime import discrete_energy as _disc_energy
from cffg.kernels.runtime import discrete_assignment as _disc_assignment
from cffg.kernels.runtime import parameters as _kernel_params
from cffg.vm.reserved_parameters import numeric_parameters
from cffg.vm.runtime_types import State
from cffg.vm.schedule_contracts import FreeEnergy, Parameters


@dataclass(frozen=True)
class AssignmentScore:
    """Energy of one tuple, with separate evidence and factor attribution."""

    factor_energies: Mapping[str, float]
    conflicting_data: tuple[str, ...]
    invalid_data: tuple[str, ...] = ()
    conflicting_clamps: tuple[str, ...] = ()

    @property
    def rejected_factors(self) -> tuple[str, ...]:
        return tuple(name for name, cost in self.factor_energies.items() if cost == np.inf)

    @property
    def energy(self) -> float:
        # Invalid arithmetic takes precedence over an impossible tuple.
        if self.invalid_data:
            return float("nan")
        try:
            total = fsum(cost for cost in self.factor_energies.values() if cost != np.inf)
        except OverflowError:
            return float("nan")
        if not isfinite(total):
            return float("nan")
        return float("inf") if self.conflicting_data or self.conflicting_clamps or self.rejected_factors else total


@dataclass(frozen=True)
class ObjectiveLedger:
    """Two distinct objectives sharing current compiled parameter ownership.

    The raw belief kernel serves fused schedules and direct JAX transforms.
    The host operation retains semiring, readiness and exact-support gates.
    Decoding is the caller's responsibility; assignment scoring never updates
    messages or chooses a public run status.
    """

    arena: Arena
    belief_kernel: FreeEnergy

    @property
    def contract(self) -> dict[str, str | bool | None]:
        if self.arena.semiring == "max":
            return {
                "objective": "decoded_assignment_energy",
                "approximate": False,
                "evidence_bound": None,
                "stationarity": "max-product message fixed point",
                "optimality": "see run.map_certificate for discrete forests",
            }
        if self.arena.hybrid_regions:
            return {"objective": "hybrid-regime-ec-v1", "approximate": True, "evidence_bound": None,
                    "jj_bound": True, "history_projection": any(len(r.gates) > 1 for r in self.arena.hybrid_regions),
                    "stationarity": "hybrid moment matching, fitted PG arguments and exterior BP"}
        objectives = {g.kernel.binding.objective for g in self.arena.gauss_groups
                      if g.kernel is not None and g.kernel.binding.iterative}
        mixture = bool(self.arena.mix_groups)
        suffix = " with moment-collapsed Gaussian mixtures" if mixture else ""
        hybrid = bool(self.arena.hybrid_gfe_groups)
        if hybrid:
            suffix += (" and" if mixture else " with") + " local hybrid GFE entropy bounds"
        variational = any(g.mode == "variational" for g in self.arena.groups)
        if variational:
            suffix += " with local discrete variational bounds"
        if "box event EP" in objectives:
            conditions = "matched Gaussian moments and binary event marginals"
            if "interval EP" in objectives:
                conditions += " and matched interval moments"
            if objectives - {"box event EP", "interval EP"}:
                conditions += " and frozen Gaussian coefficients"
            return {
                "objective": "box_event_moment_constrained_bethe_energy",
                "approximate": True, "evidence_bound": None, "stationarity": conditions + suffix,
            }
        if "interval EP" in objectives:
            return {
                "objective": "interval_moment_constrained_bethe_energy",
                "approximate": True,
                "evidence_bound": None,
                "stationarity": ("matched interval moments and frozen Gaussian coefficients"
                                 if len(objectives) > 1 else "matched interval moments") + suffix,
            }
        adaptive = bool(objectives)
        return {
            "objective": "energy_with_adaptive_gaussian_surrogates" if adaptive else "declared_bethe_or_generalised_energy",
            "approximate": True if adaptive or mixture or hybrid or variational else None,
            "evidence_bound": None,
            "stationarity": ("frozen Gaussian coefficients only" if adaptive else "declared factor contract") + suffix,
        }

    @property
    def metadata(self) -> dict[str, dict[str, str | bool | None]]:
        """Gaussian node objective meaning; no bound is inferred for a surrogate."""
        result = {
            name: {
                "objective": "moment-collapsed Gaussian mixture",
                "approximate": True,
                "normalization": "normalized mixture components",
                "stationarity": "matched Gaussian edge moments",
                "evidence_bound": None,
            }
            for group in self.arena.mix_groups for name in group.members
        }
        for r in self.arena.hybrid_regions:
            for name in r.gates + r.motions + ((r.bank,) if r.bank else ()):
                result[name] = {**self.contract, "normalization": "joint labeled Gaussian"}
        for group in self.arena.hybrid_gfe_groups:
            for name in group.members:
                result[name] = {
                    "objective": "hybrid GFE", "approximate": True,
                    "normalization": "predictive mixture",
                    "stationarity": ("selector at fixed Gaussian moments" if group.preference == "fixed"
                                     else f"selector and {group.preference} parent at matched moments"),
                    "evidence_bound": None,
                }
        for group in self.arena.gauss_groups:
            binding = group.kernel.binding if group.kernel is not None else None
            adaptive = binding is not None and binding.iterative
            for name in group.members:
                if binding is not None and binding.objective == "box event EP":
                    method = {1: "scalar truncation", 2: "conditional quadrature"}.get(
                        group.dims[0], "successive Gaussian projection in coordinate order")
                    result[name] = {
                        "objective": binding.objective, "approximate": True,
                        "normalization": "binary indicator via " + method,
                        "stationarity": "matched Gaussian moments and binary event marginal",
                        "evidence_bound": None,
                    }
                    continue
                if binding is not None and binding.objective == "interval EP":
                    result[name] = {
                        "objective": binding.objective, "approximate": True,
                        "normalization": ("uniform density" if group.type == "gaussian_box" else "indicator"),
                        "stationarity": "matched interval moments", "evidence_bound": None,
                    }
                    continue
                result[name] = {
                    "objective": binding.objective if binding is not None else "analytic",
                    "approximate": adaptive,
                    "normalization": "normalized Gaussian conditional" if adaptive else "analytic factor",
                    "stationarity": "frozen coefficients only" if adaptive else "Bethe stationary equations",
                    "evidence_bound": None,
                }
        return result

    def free_energy(
        self,
        state: State,
        *,
        evaluate: FreeEnergy,
        zero_support: Callable[[State], bool],
        require_ready: Callable[[State], None],
    ) -> float:
        if self.arena.semiring == "max":
            raise RuntimeError(
                "min-sum reports an objective value, not a free energy — call Engine.objective"
            )
        require_ready(state)
        # NEG is a finite representation of log zero, so the local ledger can
        # otherwise turn an empty belief into a finite score. F=+inf here
        # also covers failed variational support on a satisfiable model.
        if zero_support(state):
            return float("inf")
        return float(
            evaluate(
                state.messages,
                state.g_eta,
                state.g_lam,
                state.g_obs,
                state.g_mask,
                state.ef_eta,
                state.ef_obs,
                state.ef_mask,
                numeric_parameters(state.params),
            )
        )

    def assignment_energy(
        self, assignment: Mapping[str, int], params: Parameters
    ) -> float:
        """Score a tuple using factor parameters alone, without external evidence."""
        return self.score_assignment(assignment, params).energy

    def score_assignment(
        self, assignment: Mapping[str, int], params: Parameters, *, state=None
    ) -> AssignmentScore:
        """Evaluate live potentials once per member, independent of decoding."""
        arena = self.arena
        if (arena.n_gslots or arena.n_efslots or arena.dirichlet_groups
                or arena.gfe_groups or arena.gfe_tm_groups):
            raise ValueError("assignment scoring requires ordinary discrete factors")
        if assignment.keys() != arena.edges.keys():
            raise ValueError("supply one label per edge, without extra labels")
        slots = {}
        for name, edge in arena.edges.items():
            value = assignment[name]
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
                    or not 0 <= value < edge.card):
                raise ValueError(f"invalid label {value!r} for edge {name!r}")
            slots[edge.slot0] = slots[edge.slot1] = int(value)

        costs = {}
        for group in arena.groups:
            labels = np.array([[slots[int(s)] for s in row] for row in group.scatter], dtype=np.int32)
            if group.type == "equality":
                for name, row in zip(group.members, labels, strict=True):
                    costs[name] = 0.0 if np.all(row == row[0]) else np.inf
                continue
            values = _disc_assignment(group, _kernel_params(group, params), labels)
            for name, value in zip(group.members, values, strict=True):
                if not host_log_support(value):
                    costs[name] = np.inf
                else:
                    costs[name] = -float(value) if np.isfinite(value) else np.nan

        for plan in arena.constraint_groups:
            values = [slots[int(slot)] for slot in plan.scatter]
            parameters = _parameters.constraint_parameters(plan, params)
            if any(p is not None and not np.isfinite(p).all() for p in parameters):
                costs[plan.members[0]] = np.nan
            else:
                valid = constraint_satisfied(plan, values, parameters)
                costs[plan.members[0]] = 0.0 if valid else np.inf

        conflicts = []
        invalid_data = []
        clamps = []
        if state is not None:
            mask = np.asarray(state.clamp_mask)
            evidence = np.asarray(state.clamp_evidence)
            if arena.data_slots:
                messages = np.asarray(state.messages)
                for port, slot in arena.data_slots.items():
                    start = arena.message_starts[slot]
                    # A clamp can occupy the external slot when DATA is missing.
                    if mask[start]:
                        continue
                    row = messages[start:arena.message_starts[slot + 1]]
                    if np.any(np.isnan(row) | np.isposinf(row)):
                        invalid_data.append(port)
                    if not host_log_support(row[slots[slot]]):
                        conflicts.append(port)
            for name, edge in arena.edges.items():
                index = arena.message_starts[edge.slot0] + slots[edge.slot0]
                if mask[index] and not evidence[index]:
                    clamps.append(name)
        return AssignmentScore(
            MappingProxyType(costs), tuple(conflicts),
            invalid_data=tuple(invalid_data), conflicting_clamps=tuple(clamps),
        )


def constraint_satisfied(
    c: ConstraintPlan, v: list[int], parameters: _parameters.ConstraintParameters
) -> bool:
    if c.type == "alldifferent":
        return len(set(v)) == len(v)
    if c.type == "exactly_k":
        return sum(v) == int(np.asarray(parameters.threshold))
    if c.type == "at_most_k":
        return sum(v) <= int(np.asarray(parameters.threshold))
    # table: the assignment must be one of the allowed tuples
    return any(
        np.array_equal(np.asarray(v), row) for row in np.asarray(parameters.table)
    )


def make_belief_energy(arena: Arena, *, detailed=False, discrete_energy=None):
    """Build the existing ordered BFE/GFE sum for raw JIT and schedule use."""
    groups = arena.groups
    local_discrete = discrete_energy or _disc_energy

    def bfe(
        messages: jax.Array,
        g_eta: jax.Array,
        g_lam: jax.Array,
        g_obs: jax.Array,
        g_mask: jax.Array,
        ef_eta: jax.Array,
        ef_obs: jax.Array,
        ef_mask: jax.Array,
        params: dict[str, jax.Array],
    ) -> jax.Array:
        report = EnergyRows(arena) if detailed else None
        total = jnp.asarray(0.0, dtype=messages.dtype)
        # prec_groups included so the interior-edge entropy tables run even for
        # a prec-only model: terms.gaussian_energy owns gauss_interior (the out edges),
        # terms.ef_energy owns ef_interior (the prec edges), both EdgeInfo-driven.
        if arena.gauss_groups or arena.prec_groups or arena.recurrence_groups or arena.mix_groups:
            total = total + terms.gaussian_energy(
                arena, messages, g_eta, g_lam, g_obs, g_mask, params, report
            )
        if arena.mix_groups:
            total = total + terms.mixture_energy(
                arena, messages, g_eta, g_lam, g_obs, g_mask, params, report
            )
        if arena.recurrence_groups:
            total = total + terms.recurrence_energy(
                arena, messages, g_eta, g_lam, params, report
            )
        if arena.hybrid_gfe_groups:
            total = total + terms.hybrid_gfe_energy(
                arena, messages, g_eta, g_lam, params, report
            )
        if arena.ef_groups or arena.prec_groups:
            total = total + terms.ef_energy(arena, ef_eta, ef_obs, ef_mask, params, report)
        if arena.prec_groups:
            total = total + terms.precision_energy(arena, g_eta, g_lam, ef_eta, params, report)
        total = terms.add_dirichlet_terms(total, arena, messages, params, report)
        for g in groups:
            if g.mode == "vmp":
                inc = _disc_both(arena, messages, g.gather_both, g.cards)
            else:
                inc = _disc_rows(arena, messages, g.gather, g.cards)
            values = local_discrete(g, inc, _kernel_params(g, params))
            direction = "reported_bfe_upper_bounds_local" if g.mode == "variational" else ""
            total = total + sum_nodes(g, values, report, direction=direction)
        total = terms.add_constraint_terms(total, arena, messages, params, report)
        total = terms.add_gfe_terms(total, arena, messages, params, report)
        total = terms.add_transition_gfe_terms(total, arena, messages, params, report)
        for pair_group in arena.interior_slot_groups:
            card, pairs = pair_group
            lq = efrules.CATEGORICAL.product(
                messages[arena.message_indices(pairs[:, 0], card)],
                messages[arena.message_indices(pairs[:, 1], card)],
            )
            if report is not None:
                report.edges("categorical", pairs, efrules.CATEGORICAL.entropy(lq))
            if getattr(pair_group, "active", None) is None:
                total = total + efrules.CATEGORICAL.entropy_total(lq)
            else:
                total = total + jnp.where(pair_group.active, efrules.CATEGORICAL.entropy(lq), 0.).sum()
        return (total, report.blocks) if detailed else total

    return bfe
