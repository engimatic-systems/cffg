"""Bounded exact conditioning of an ordinary hybrid model.

The categorical equality classes are the coordinates of one joint discrete
variable. Its values select rows in the same Gaussian forest. Only this
derived forest runs two-pass BP; the original messages never supply a prior.
"""

from collections import defaultdict
from dataclasses import dataclass, field, replace
from functools import cached_property
from itertools import product
from math import fsum, log, prod
from numbers import Integral
from types import MappingProxyType
from typing import Mapping

import jax
import jax.numpy as jnp
import numpy as np

from cffg.compiler.compiled import Arena, GaussGroupPlan, GaussianTapRole
from cffg.kernels.registry import BUILTIN_KERNELS
from cffg.vm.exact_strategy import structural_tolerance
from cffg.vm.readouts import energy
from cffg.vm.runtime_types import RunStatus, _replace
from cffg.vm.ticks import factor_components


@dataclass(frozen=True)
class SeparatorCost:
    axes: tuple[tuple[str, ...], ...]
    cardinalities: tuple[int, ...]

    @property
    def assignments(self) -> int:
        return prod(self.cardinalities)


@dataclass(frozen=True)
class ConditionalGaussian:
    log_evidence: float
    relative_residual: float
    marginals: Mapping[str, tuple[np.ndarray, np.ndarray]]
    node_stats: Mapping[str, Mapping[str, np.ndarray]]
    ledger: energy.FreeEnergyBreakdown


@dataclass(frozen=True)
class SeparatorResult:
    """Rows follow cost.axes. A None conditional denotes an excluded assignment.

    log_prior contains ordinary discrete log potentials including hard
    evidence. It need not be normalized. log_weights are normalized only
    on success. No partial posterior is returned on a failure.
    """

    status: RunStatus
    cost: SeparatorCost
    reason: str
    assignments: tuple[tuple[int, ...], ...] = ()
    log_prior: tuple[float, ...] = ()
    conditionals: tuple[ConditionalGaussian | None, ...] = ()
    log_weights: tuple[float, ...] = ()
    gaussian_marginals: Mapping[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    ledger: energy.FreeEnergyBreakdown | None = None

    @property
    def free_energy(self):
        return None if self.ledger is None else self.ledger.total

    @property
    def weights(self):
        return np.exp(self.log_weights)

    @property
    def discrete_marginals(self):
        if not self.log_weights:
            return {}
        weights = self.weights
        return {name: np.bincount(column, weights=weights, minlength=card)
                for names, card, column in zip(self.cost.axes, self.cost.cardinalities,
                                                zip(*self.assignments), strict=True)
                for name in names}


def _cost(edges, groups):
    by_slot = {slot: name for name, e in edges.items() for slot in (e.slot0, e.slot1)}
    junctions = {name: tuple((by_slot[int(s)], role) for s, role in zip(row, g.roles, strict=True))
                 for g in groups if g.type == "equality"
                 for name, row in zip(g.members, g.scatter, strict=True)}
    _, roots = factor_components(junctions)
    classes = defaultdict(list)
    for name in sorted(edges):
        classes[roots.get(name, name)].append(name)
    axes = tuple(map(tuple, classes.values()))
    return SeparatorCost(axes, tuple(int(edges[names[0]].card) for names in axes))


_CONDITIONAL_TYPES = {
    "gaussian_mixture": ("gaussian", ("out",)),
    "gaussian_mixture_linear": ("gaussian_linear", ("out", "in")),
    "gaussian_switched_affine": ("gaussian_affine", ("out",)),
}


def _ordinary(arena):
    if (arena is None or arena.semiring != "sum" or arena.ef_groups or arena.prec_groups or arena.recurrence_groups
            or arena.dirichlet_groups or arena.gfe_groups or arena.gfe_tm_groups or arena.hybrid_gfe_groups
            or len(arena.delta_pairs) or any(g.mode != "bp" for g in arena.groups)):
        return False
    for group in arena.gauss_groups:
        if group.type == "equality":
            continue
        if not any(group.kernel is BUILTIN_KERNELS[k]
                   for k in ("gaussian", "gaussian_linear", "gaussian_affine")):
            return False
    return bool(arena.mix_groups) and all(g.type in _CONDITIONAL_TYPES for g in arena.mix_groups)


def _as_gaussian(mix):
    kind, roles = _CONDITIONAL_TYPES[mix.type]
    if kind == "gaussian_affine":
        roles += tuple(f"x{i}" for i in range(len(mix.dims) - 1))
    keys = ("m", "W") if kind == "gaussian" else ("A", "b", "W")
    paths = tuple((key, f"{mix.name}:{key}") for key in keys)
    return GaussGroupPlan(
        mix.name, kind, roles, mix.dims, mix.members,
        mix.g_gather, mix.g_scatter, obs_rows=mix.obs_rows,
        kernel=BUILTIN_KERNELS[kind], parameter_paths=paths,
        observed_role=mix.observed_role,
    )


def _forest(arena, mixtures):
    """Keep active Gaussian slot addresses, independent of discrete slots and capacity."""
    edges = {k: e for k, e in arena.edges.items() if e.dim}
    slots, rows = 2 * len(edges), len(arena.gauss_data)
    taps = dict(arena.gaussian_taps)
    # Use point substitution even on exterior outputs to expose their actual
    # point moments and, on missing rows, the full conditional cross moment.
    taps.update({arena.ports[p].variable: r for p, (r, _) in arena.gauss_data.items()})
    groups = []
    for group in (*arena.gauss_groups, *mixtures):
        if group.obs_rows is not None and group.kernel is not BUILTIN_KERNELS["gaussian_affine"]:
            tap = GaussianTapRole(0, group.obs_rows, arena.g_obs_indices(group.obs_rows, group.dims[0]))
            group = replace(group, type="gaussian_linear" if len(group.dims) == 2 else "gaussian",
                            observed_role=None, obs_rows=None, taps=(*group.taps, tap))
        groups.append(group)
    return Arena(
        arena.template_name, 0, np.zeros(1, dtype=np.int64), edges, (), {},
        n_gslots=slots, g_eta_starts=arena.g_eta_starts[:slots + 1],
        g_lam_starts=arena.g_lam_starts[:slots + 1], gauss_groups=tuple(groups),
        gauss_data=arena.gauss_data, n_obs_rows=rows, g_obs_starts=arena.g_obs_starts[:rows + 1],
        gauss_interior=arena.gauss_interior, gaussian_taps=taps,
        endpoints={k: arena.endpoints[k] for k in edges},
        ports={p: v for p, v in arena.ports.items() if v.variable in edges},
    )


def _posterior(priors, conditionals):
    joint = np.array([p + c.log_evidence if c else -np.inf
                      for p, c in zip(priors, conditionals, strict=True)])
    base = joint.max()
    if not np.isfinite(base):
        raise FloatingPointError("non-finite joint evidence")
    shifted = joint - base
    correction = log(fsum(np.exp(shifted)))
    return -float(base + correction), tuple(map(float, shifted - correction))


def _combine(scores, conditionals, log_weights, free_energy):
    rows = defaultdict(list)
    entropy = []
    active = []
    for w, log_w, score, conditional in zip(np.exp(log_weights), log_weights, scores, conditionals, strict=True):
        if not w:
            continue
        active.append((w, conditional.marginals))
        entropy.append(w * log_w)
        for key, value in score.factor_energies.items():
            rows["factor", key].append(w * value)
        for entry in conditional.ledger.entries:
            rows[entry.owner_kind, entry.owner_name].append(w * entry.total)
    rows["negative_entropy", "joint_discrete"] = entropy
    entries = tuple(energy.EnergyEntry(kind, name, fsum(parts), MappingProxyType({}))
                    for (kind, name), parts in rows.items())
    marginals = {}
    for edge in active[0][1]:
        mean = sum(w * np.asarray(m[edge][0], dtype=float) for w, m in active)
        cov = sum(w * (m[edge][1] + np.outer(m[edge][0] - mean, m[edge][0] - mean)) for w, m in active)
        if not np.isfinite(mean).all() or not np.isfinite(cov).all():
            raise FloatingPointError("non-finite posterior moments")
        marginals[edge] = mean, cov
    return energy.FreeEnergyBreakdown(free_energy, entries), marginals


class SeparatorPlan:
    def __init__(self, ledger):
        if ledger is None:  # Interval-only engines have no categorical arena.
            self.arena, self.cost = None, SeparatorCost((), ())
            return
        self.arena = a = ledger.arena
        edges = {k: e for k, e in a.edges.items() if not e.dim and not e.ef and not e.param_shape}
        self.discrete = replace(ledger, arena=replace(a, edges=edges, n_gslots=0, n_efslots=0))
        self.cost = _cost(edges, a.groups)
        self.axes = {slot: i for i, names in enumerate(self.cost.axes) for n in names
                     for slot in (edges[n].slot0, edges[n].slot1)}

    @cached_property
    def program(self):
        from cffg.vm.engine import Engine

        mixtures = tuple(map(_as_gaussian, self.arena.mix_groups))
        engine = Engine(_forest(self.arena, mixtures), schedule="two_pass")
        return engine, mixtures, jax.vmap(engine._exact_unit, in_axes=(None,) * 8 + (0,))

    def _parameters(self, state, assignments, mixtures):
        params = {}
        for g in self.arena.gauss_groups:
            for _, key in g.parameter_paths:
                value = state.params[key]
                params[key] = jnp.broadcast_to(value, (len(assignments), *value.shape))
        for mix, group in zip(self.arena.mix_groups, mixtures, strict=True):
            axes = [self.axes[int(slot)] for slot in mix.s_scatter]
            labels = np.asarray(assignments)[:, axes]
            for _, key in group.parameter_paths:
                params[key] = state.params[key][np.arange(len(axes)), labels]
        return params

    def _solve(self, state, assignments):
        engine, groups, solve = self.program
        params = self._parameters(state, assignments, groups)
        blank = engine.init_state()
        obs = state.g_obs[:blank.g_obs.size]
        mask = state.g_mask[:blank.g_mask.size]
        _, eta, lam, _, delta, rel, fe, pre, post, *_ = solve(
            blank.messages, blank.g_eta, blank.g_lam, obs, mask, blank.ef_eta,
            blank.ef_obs, blank.ef_mask, params,
        )
        finite = all(np.isfinite(v).all() for v in (eta, lam, delta, rel, fe, obs, mask))
        if not finite or np.any(pre) or np.any(post):
            raise FloatingPointError("improper or non-finite Gaussian conditional")
        if np.any(np.asarray(rel) > structural_tolerance(eta.dtype)):
            raise FloatingPointError("uncertified two-pass residual")
        for i in range(len(assignments)):
            row = _replace(blank, g_obs=obs, g_mask=mask, params={k: v[i] for k, v in params.items()},
                           g_eta=eta[i], g_lam=lam[i])
            ledger = engine.fe_breakdown(row)
            marginals = engine.gaussian_marginals(row)
            stats = engine.gaussian_node_stats(row)
            if (not np.isfinite(ledger.total) or not all(np.isfinite(e.total) for e in ledger.entries)
                    or not all(s["proper"] for s in stats.values())
                    or not all(np.isfinite(v).all() for v in jax.tree.leaves((marginals, stats)))):
                raise FloatingPointError("improper conditional moments")
            yield ConditionalGaussian(-ledger.total, float(rel[i]), marginals, stats, ledger)

    def condition(self, state, max_assignments):
        if isinstance(max_assignments, bool) or not isinstance(max_assignments, Integral) or max_assignments < 0:
            raise ValueError("max_assignments must be a nonnegative integer")
        if not _ordinary(self.arena):
            return SeparatorResult(RunStatus.UNSUPPORTED, self.cost, "requires ordinary Gaussian mixtures")
        if self.cost.assignments > max_assignments:
            return SeparatorResult(RunStatus.BUDGET_EXHAUSTED, self.cost, "assignment cap exceeded")
        try:
            # Reject a cyclic conditional before allocating even supported tuples.
            _ = self.program
        except ValueError as exc:
            return SeparatorResult(RunStatus.UNSUPPORTED, self.cost, str(exc))
        assignments = tuple(product(*map(range, self.cost.cardinalities)))
        scores = [self.discrete.score_assignment(
            {n: x for names, x in zip(self.cost.axes, labels, strict=True) for n in names},
            state.params, state=state,
        ) for labels in assignments]
        priors = tuple(-s.energy for s in scores)
        if np.isnan(priors).any():
            return SeparatorResult(RunStatus.DIVERGED, self.cost, "invalid discrete weight")
        supported = [labels for labels, p in zip(assignments, priors, strict=True) if np.isfinite(p)]
        if not supported:
            return SeparatorResult(RunStatus.INFEASIBLE, self.cost, "empty support", assignments, priors,
                                   ledger=energy.empty_support(variational=False))
        try:
            solved = self._solve(state, supported)
            conditional = tuple(next(solved) if np.isfinite(p) else None for p in priors)
            free_energy, log_weights = _posterior(priors, conditional)
            ledger, moments = _combine(scores, conditional, log_weights, free_energy)
        except (FloatingPointError, OverflowError, np.linalg.LinAlgError) as exc:
            return SeparatorResult(RunStatus.DIVERGED, self.cost, str(exc))
        return SeparatorResult(RunStatus.CONVERGED, self.cost, "exact conditional forests",
                               assignments, priors, conditional, log_weights, moments, ledger)
