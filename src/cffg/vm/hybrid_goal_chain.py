"""Recognize a directed mixture chain and extract its live normalized factors."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from cffg.compiler.compiled import NEG, Arena
from cffg.vm.readouts.gaussian import _moments


class ChainTopologyError(ValueError):
    """The complete graph is outside the switching-chain solver's domain."""


class GaussianGoal(NamedTuple):
    matrix: np.ndarray
    offset: np.ndarray
    cov: np.ndarray
    value: np.ndarray


class HybridGoalStage(NamedTuple):
    selector: str
    log_prior: np.ndarray
    matrices: np.ndarray
    offsets: np.ndarray
    covariances: np.ndarray
    goals: tuple[GaussianGoal, ...]


class HybridGoalChain(NamedTuple):
    initial_mean: np.ndarray
    initial_cov: np.ndarray
    stages: tuple[HybridGoalStage, ...]
    root_goals: tuple[GaussianGoal, ...]


def shared_dynamics(chain: HybridGoalChain) -> bool:
    """Whether A and Q agree across finite-prior labels within every stage."""
    for stage in chain.stages:
        live = np.flatnonzero(np.isfinite(stage.log_prior))
        if not live.size:
            raise ValueError("hybrid selector has empty support")
        for values in (stage.matrices, stage.covariances):
            if not np.all(values[live] == values[live[0]]):
                return False
    return True


def _admit_arena(arena):
    if not isinstance(arena, Arena):
        raise ChainTopologyError("hybrid planning requires an ordinary Gaussian and discrete arena")
    if arena.has_declared_constraints:
        raise ChainTopologyError("hybrid planning chains require unconstrained sum-product factors")
    if arena.semiring != "sum":
        raise ChainTopologyError("hybrid planning chains require sum-product")
    for field in (
        "dirichlet_groups", "constraint_groups", "recurrence_groups",
        "recurrence_components", "prec_groups", "ef_groups", "ef_data",
        "gfe_groups", "goal_parameter_plans", "mu3_groups", "gfe_tm_groups",
        "hybrid_gfe_groups", "gfe_x_edges", "delta_pairs",
        "gaussian_taps", "data_slots",
    ):
        if len(getattr(arena, field)):
            raise ChainTopologyError(f"hybrid planning chains do not support {field}")
    if not arena.mix_groups:
        raise ChainTopologyError("hybrid planning chains require a mixture transition")


def _require_builtin(group, name):
    from cffg.kernels.registry import BUILTIN_KERNELS

    if group.kernel is not BUILTIN_KERNELS[name]:
        raise ChainTopologyError(f"{group.name}: expected the built-in {name} implementation")


def _array(value, shape, label, *, allow_log_zero=False):
    a = np.array(value, copy=True)
    if a.shape != shape or a.dtype not in (np.float32, np.float64):
        raise ValueError(f"{label}: expected float32 or float64 with shape {shape}")
    valid = np.isfinite(a)
    if allow_log_zero:
        valid |= np.isneginf(a)
    if not np.all(valid):
        raise ValueError(f"{label}: invalid numerical parameter")
    return a


def _parameter(state, group, key, shape):
    paths = dict(group.parameter_paths)
    path = paths[key]
    if path not in state.params:
        raise ValueError(f"missing live parameter {path!r}")
    return _array(state.params[path], (len(group.members), *shape), path,
                  allow_log_zero=(key == "logf"))


def _covariance(precision, name):
    # Use the Gaussian readout's scale-invariant rank check at source precision.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        _, cov = _moments(np.zeros(precision.shape[:-1], dtype=precision.dtype), precision)
    if not np.all(np.isfinite(cov)):
        raise ValueError(f"{name}: Gaussian precision or covariance is unresolved")
    return cov


def _priors(arena, state):
    by_slot = {}
    for group in arena.groups:
        if (group.type, group.roles, group.mode) != ("categorical", ("out",), "bp"):
            raise ChainTopologyError(f"{group.name}: expected an independent categorical prior")
        _require_builtin(group, "categorical")
        logs = _parameter(state, group, "logf", group.cards)
        logs[logs == np.asarray(NEG, dtype=logs.dtype)] = -np.inf
        # Use the compiler's stochasticity tolerance, keeping the actual mass.
        mass = np.exp(logs.astype(np.float64)).sum(axis=-1)
        if not np.allclose(mass, 1.0, atol=1e-6):
            raise ValueError(f"{group.name}: selector prior is not normalized")
        for slot, row in zip(np.asarray(group.scatter)[:, 0], logs, strict=True):
            by_slot[int(slot)] = row
    return by_slot


def _transitions(arena, state):
    priors = _priors(arena, state)
    selectors = {slot: edge for edge in arena.edges.values() if not edge.dim
                 for slot in (edge.slot0, edge.slot1)}
    result = {}
    for group in arena.mix_groups:
        if group.type != "gaussian_mixture_linear" or group.obs_rows is not None:
            raise ChainTopologyError(f"{group.name}: expected a Gaussian mixture transition")
        dout, din = group.dims
        shape = (len(group.members), group.k_sel, dout)
        params = {}
        for key, dims in (("A", (*shape, din)), ("b", shape), ("W", (*shape, dout))):
            path = f"{group.name}:{key}"
            if path not in state.params:
                raise ValueError(f"missing live parameter {path!r}")
            params[key] = _array(state.params[path], dims, path)
        cov = _covariance(params["W"], group.name)
        for i, name in enumerate(group.members):
            selector_slot = int(group.s_gather[i])
            edge = selectors[selector_slot]
            log_prior = priors.pop(selector_slot, None)
            if log_prior is None or not edge.interior or edge.card != group.k_sel:
                raise ChainTopologyError(f"{name}: selector needs its own categorical prior")
            stage = HybridGoalStage(edge.name, log_prior, params["A"][i],
                                    params["b"][i], cov[i], ())
            result[int(group.g_gather[i, 1])] = (name, int(group.g_scatter[i, 0]), stage)
    if priors:
        raise ChainTopologyError("unconnected categorical prior outside the mixture chain")
    return result


def _observations(arena, state):
    mask = np.asarray(state.g_mask)
    if mask.shape != (arena.n_obs_rows,) or not np.isin(mask, [0, 1]).all():
        raise ValueError("invalid Gaussian DATA mask")
    starts = np.asarray(arena.g_obs_starts)
    obs = np.asarray(state.g_obs)
    if obs.shape != (starts[-1],) or obs.dtype not in (np.float32, np.float64):
        raise ValueError("invalid packed Gaussian DATA observations")
    return mask, starts, obs


def _terminal_preferences(transitions, equalities, gaussians, projections, goals, remaining):
    """Eliminate terminal sensor noise, then identify the unique upstream prior.

    A Gaussian density on an output side of a transition is a preference.
    A density on a projected sensor closes that branch. Neither is a state
    source. Two unmarked densities upstream of the first switch are ambiguous.
    """
    downstream = set()
    frontier = [slot for _, slot, _ in transitions.values()]
    while frontier:
        slot = frontier.pop()
        if slot in downstream:
            continue
        downstream.add(slot)
        if slot in equalities:
            frontier.extend(equalities[slot][1])

    # A terminal preference may follow several noisy linear projections.
    parents = {output: (source, a, b, q)
               for source, (output, a, b, q) in projections.items()}
    roots = []
    for slot, (name, output, mean, cov) in gaussians.items():
        if slot not in parents and slot not in downstream:
            roots.append((output, mean, cov))
            continue
        matrix = np.eye(len(mean), dtype=cov.dtype)
        offset = np.zeros_like(mean)
        while slot in parents:
            slot, a, b, q = parents.pop(slot)
            cov = cov + matrix @ q @ matrix.T
            offset = offset + matrix @ b
            matrix = matrix @ a
        if slot in goals:
            raise ChainTopologyError(f"{name}: ambiguous terminal Gaussian preference")
        goals[slot] = (name, GaussianGoal(matrix, offset, cov, mean))
        remaining.add(name)
    if parents:
        raise ChainTopologyError("an affine goal projection requires a terminal Gaussian preference")
    if len(roots) != 1:
        raise ChainTopologyError("hybrid planning chains require one unambiguous Gaussian root")
    return roots[0]


def extract_chain(arena, state) -> HybridGoalChain:
    """Extract factors from an entire supported arena and the supplied state.

    DATA with mask zero marginalizes a normalized observation factor. Equality
    trees may broadcast any state to multiple goals. The solver's messages
    are unnecessary: only parameters and bound DATA define the path law.
    """
    _admit_arena(arena)
    transitions = _transitions(arena, state)
    mask, starts, observations = _observations(arena, state)
    gaussian_edges = {slot: edge for edge in arena.edges.values() if edge.dim
                      for slot in (edge.slot0, edge.slot1)}
    remaining = {name for name, _, _ in transitions.values()}
    equalities = {}
    goals = {}
    rows = set()
    gaussians, projections = {}, {}
    for group in arena.gauss_groups:
        if group.taps:
            raise ChainTopologyError(f"{group.name}: equality-leg DATA is unsupported")
        scatter, gather = np.asarray(group.scatter), np.asarray(group.gather)
        if group.type == "gaussian":
            _require_builtin(group, "gaussian")
            if group.roles != ("out",):
                raise ChainTopologyError("expected an ordinary Gaussian density")
            dim, = group.dims
            mean = _parameter(state, group, "m", (dim,))
            cov = _covariance(_parameter(state, group, "W", (dim, dim)), group.name)
            for i, name in enumerate(group.members):
                gaussians[int(gather[i, 0])] = name, int(scatter[i, 0]), mean[i], cov[i]
        elif group.type == "equality":
            if group.kernel is not None or group.roles != ("a", "b", "c"):
                raise ChainTopologyError(f"{group.name}: unsupported equality")
            for i, name in enumerate(group.members):
                for leg, slot in enumerate(gather[i]):
                    branches = tuple(int(s) for j, s in enumerate(scatter[i]) if j != leg)
                    equalities[int(slot)] = (name, branches)
                remaining.add(name)
        elif group.type in ("gaussian_linear_obs", "gaussian_linear"):
            _require_builtin(group, "gaussian_linear")
            observed = group.type == "gaussian_linear_obs"
            if (observed and group.observed_role != 0) or group.roles != ("out", "in"):
                raise ChainTopologyError(f"{group.name}: only an observed output can be a goal")
            dout, din = group.dims
            matrices = _parameter(state, group, "A", (dout, din))
            offsets = _parameter(state, group, "b", (dout,))
            cov = _covariance(_parameter(state, group, "W", (dout, dout)), group.name)
            for i, name in enumerate(group.members):
                if not observed:
                    projections[int(gather[i, 1])] = (
                        int(scatter[i, 0]), matrices[i], offsets[i], cov[i])
                    continue
                row = int(group.obs_rows[i])
                if (row in rows or not 0 <= row < len(mask)
                        or gaussian_edges[int(scatter[i, 0])].interior):
                    raise ChainTopologyError(f"{name}: expected a distinct terminal Gaussian DATA row")
                rows.add(row)
                goal = None
                if mask[row]:
                    value = _array(observations[starts[row]:starts[row + 1]], (dout,), name)
                    goal = GaussianGoal(matrices[i], offsets[i], cov[i], value)
                goals[int(gather[i, 1])] = (name, goal)
                remaining.add(name)
        else:
            raise ChainTopologyError(f"{group.name}: unsupported Gaussian factor {group.type}")
    if rows != set(range(arena.n_obs_rows)):
        raise ChainTopologyError("expected complete coverage of Gaussian DATA")

    output, initial_mean, initial_cov = _terminal_preferences(
        transitions, equalities, gaussians, projections, goals, remaining,
    )
    stages = []
    # A producer's own slot is its consumer's gather slot. Follow all equality
    # legs at this state before advancing to its unique successor.
    while True:
        frontier = [output]
        state_goals = []
        successor = None
        while frontier:
            slot = frontier.pop()
            if slot in equalities:
                name, outputs = equalities[slot]
                frontier.extend(reversed(outputs))
            elif slot in goals:
                name, goal = goals[slot]
                if goal is not None:
                    state_goals.append(goal)
            elif slot in transitions:
                if successor is not None:
                    raise ChainTopologyError("branching mixture transitions do not form one chain")
                name, output, successor = transitions[slot]
            elif not gaussian_edges[slot].interior:
                continue  # A free terminal state is integrated over its whole space.
            else:
                raise ChainTopologyError(f"{gaussian_edges[slot].name}: unexpected factor orientation")
            if name not in remaining:
                raise ChainTopologyError(f"{name}: repeated factor in Gaussian chain")
            remaining.remove(name)
        if stages:
            stages[-1] = stages[-1]._replace(goals=tuple(state_goals))
        else:
            root_goals = tuple(state_goals)
        if successor is None:
            break
        stages.append(successor)
    if remaining:
        raise ChainTopologyError(f"disconnected factors outside chain: {sorted(remaining)}")
    return HybridGoalChain(initial_mean, initial_cov, tuple(stages), root_goals)
