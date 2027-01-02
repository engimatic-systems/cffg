"""Host-side facts and optimistic acceptance at a committed boundary."""

from dataclasses import asdict, dataclass
from math import exp, fsum

import jax
import numpy as np

from cffg.core.clock import ClockSpec, _digest, _value
from cffg.kernels.neural_artifacts import array_digest
from cffg.vm.readouts.discrete import missing_category
from cffg.vm.runtime_types import FailureDiagnostic, RunResult, RunStatus, TickResult


@dataclass(frozen=True)
class Evidence:
    """One objective and its signed rows. Counts refer only to this window."""

    scope: str
    objective: str
    total: float | None
    mask: tuple[tuple[str, bool | None], ...]
    counts: tuple[tuple[str, int | None], ...]
    owners: tuple[tuple[str, str, float, str | None], ...] = ()
    observed: tuple[str, ...] = ()
    credits: tuple[tuple[str, int, int, str, float], ...] = ()


@dataclass(frozen=True)
class BoundaryDigest:
    """Detached inspection data. Only the revision and cutoff authorize continuation."""

    revision: str
    cutoff: str
    tick: int
    episode: int
    episode_tick: int
    watermarks: tuple
    capacity: tuple[tuple[str, int], ...]
    beliefs: tuple
    applied: object
    primitive: object = None
    evidence: Evidence | None = None
    goals_due: tuple = ()
    action_ties: tuple = ()
    command: object = None
    planning_score: float | None = None
    held: bool = False
    status: str | None = None
    failure: FailureDiagnostic | None = None
    version: int = 1


@dataclass(frozen=True)
class NestedBoundaryDigest(BoundaryDigest):
    """Keyed clock facts. Inactive fields stay off the original wire."""

    version: int = 2
    options: tuple = ()
    intervals: tuple = ()
    preempted: tuple[str, ...] = ()


def check(expected, current):
    """Reject stale work before any input is consumed or randomness drawn."""
    fields = ("version", "revision", "cutoff", "tick", "episode", "episode_tick")
    if not isinstance(expected, BoundaryDigest) or any(
        type(getattr(expected, key)) is not type(getattr(current, key))
        or getattr(expected, key) != getattr(current, key) for key in fields
    ):
        raise ValueError("stale or incompatible boundary revision or evidence cutoff")


def outcome(result):
    if result is None:
        return None, None
    status = result.status
    failure = getattr(result, "failure", None)
    if status is RunStatus.VARIATIONAL_COLLAPSE:
        return "lost_support", failure
    if status is RunStatus.INFEASIBLE:
        witness = getattr(result, "support_witness", None)
        if witness is not None:
            return ("lost_support" if witness.kind == "trajectory" else "proven_impossible"), failure
        if getattr(getattr(result, "map_certificate", None), "empty_support", False):
            return "proven_impossible", failure
        return "unproven_infeasible", failure
    return status.value, failure


def digest(engine, cursor, *, identity, cutoff, beliefs, applied, **facts):
    arena = engine.arena
    watermarks = tuple((r.id.source, r.id.sequence, r.capture, r.delivery) for r in cursor.receipts)
    capacity = (("categorical", int(arena.n_slots)), ("gaussian", int(arena.n_gslots)),
                ("ef", int(arena.n_efslots)), ("sources", len(arena.clock.sources) if arena.clock else 0))
    values = tuple((name, _value(value)) for name, value in sorted(beliefs.items()))
    clock = arena.clock or ClockSpec()
    record = cursor.checkpoint(clock)
    revision = _digest((identity, record["sha256"], capacity, values, cutoff))
    schema = BoundaryDigest
    if record["version"] == 3:
        schema = NestedBoundaryDigest
        actions = cursor.execution.resolve(clock) if cursor.execution else {}
        intervals = cursor.phase.intervals
        if cursor.phase.interval:
            intervals = ((clock.gates[0][0], cursor.phase.interval),)
        facts.update(options=tuple(sorted(actions.items())), intervals=intervals,
                     preempted=cursor.phase.preempted)
    return schema(revision, cutoff, cursor.tick, cursor.episode, cursor.episode_tick,
                  watermarks, capacity, values, _value(applied), **facts)


@dataclass(frozen=True)
class ProjectedEvidence:
    """One projected step. Each live branch stores log q, log p and its solve."""

    transition: str
    branches: tuple[tuple[float, float, RunResult], ...]
    counts: np.ndarray | None = None

    def owners(self, engine):
        # -log sum(p exp(-F)) = sum(q F) + KL(q || p) on this input boundary.
        terms, tilt = {}, []
        for log_q, log_p, solve in self.branches:
            weight = exp(log_q)
            tilt.append(weight * (log_q - log_p))
            for kind, name, total, direction in ledger(engine, solve):
                terms.setdefault((kind, name, direction), []).append(weight * total)
        return (*((kind, name, fsum(values), direction)
                  for (kind, name, direction), values in terms.items()),
                ("regime_kl", self.transition, fsum(tilt), None))


def ledger(engine, result):
    if isinstance(result, ProjectedEvidence):
        return result.owners(engine)
    report = engine.fe_breakdown(result.state)
    return tuple((row.owner_kind, row.owner_name, float(row.total), row.bound_direction)
                 for row in report.entries)


def _reading(row):
    return _value(row) if np.isfinite(row).all() else "unknown"


def _data(engine, state):
    """Only the external segments are evidence. Exclude the applied command."""
    arena = engine.arena
    controls = set(arena.clock.control_ports) if arena.clock else set()
    values = {}
    messages, clamped = np.asarray(state.messages), np.asarray(state.clamp_mask)
    for port, rows in engine._state_lifecycle.categorical_segments.items():
        if port not in controls:
            start = rows.start
            row = messages[start:rows.stop]
            values[port] = None if clamped[start] or missing_category(row) else int(np.argmax(row))
    for port, rows in engine._state_lifecycle.gaussian_segments.items():
        if port not in controls:
            i = arena.gauss_data[port][0]
            row = np.asarray(state.g_obs[rows.start:rows.stop])
            values[port] = _reading(row) if state.g_mask[i] else None
    for port, (i, _) in arena.ef_data.items():
        if port not in controls:
            values[port] = _reading(state.ef_obs[i]) if state.ef_mask[i] else None
    return values


def graph_evidence(engine, result, observed, *, data=None, details=True):
    """Summarize only the accepted graph solve. Signed owners may be read lazily."""
    if engine.arena.semiring != "sum":
        return None
    if data is None:
        data = _data(engine, result.state)
    mask = tuple((k, None if v == "unknown" else v is not None) for k, v in sorted(data.items()))
    counts = tuple((k, None if present is None else int(present)) for k, present in mask)
    return Evidence("graph", "gfe" if engine.has_gfe else "bfe", result.free_energies[-1],
                    mask, counts, ledger(engine, result) if details else (), observed)


def boundary(engine, state, cursor=None, *, learner=None):
    """Inspect a TickResult or its committed (state, cursor, learner) triple."""
    step = state if isinstance(state, TickResult) else None
    if step is not None:
        if cursor is not None or learner is not None:
            raise ValueError("a TickResult already owns its cursor and learner")
        state, cursor, learner = step.state, step.cursor, step.learner
    if cursor is None:
        raise ValueError("a boundary needs its committed cursor")
    arena = engine.arena
    arrays = {jax.tree_util.keystr(path): leaf for path, leaf in jax.tree_util.tree_leaves_with_path(state)}
    if learner is not None:
        arrays.update({f"learn:{k}": v for k, v in learner.state_dict().items()})
    identity = (arena.template_name, arena.semiring, dict(arena.endpoints),
                {k: asdict(v) for k, v in arena.ports.items()},
                {k: asdict(v) for k, v in arena.member_of.items()}, array_digest(arrays))
    if arena.hybrid_regions:
        identity += (tuple(asdict(r) for r in arena.hybrid_regions),)
    data = _data(engine, state)
    cutoff = _digest(([asdict(r) for r in cursor.receipts], data))
    edges = {name for component in (arena.clock.components if arena.clock else ())
             for name in (*component.outputs, component.command) if name}
    if not edges:
        edges = {p.variable for p in arena.ports.values()
                 if not ((e := arena.edges[p.variable]).dim or e.ef or e.param_shape)}
    beliefs = engine.marginals(state, sorted(edges)) if edges else {}
    # Preserve unknown marginals after support loss. The exact state bytes
    # still identify the boundary even if its messages contain NaNs.
    beliefs = {key: q if np.isfinite(q).all() else None for key, q in beliefs.items()}
    result = step.result if step else None
    status, failure = outcome(result)
    evidence, ties = None, ()
    if result is not None and result.status is RunStatus.CONVERGED:
        evidence = graph_evidence(engine, result, step.phases.observed, data=data)
        if arena.clock:
            renewing = set(step.phases.renew)
            ties = tuple((c.command, tuple(map(int, np.flatnonzero(q == q.max()))))
                         for c in arena.clock.components if c.command and c.name in renewing
                         for q in (np.asarray(beliefs[c.command]),))
    return digest(engine, cursor, identity=identity, cutoff=cutoff, beliefs=beliefs,
                  applied=cursor.execution.applied if cursor.execution else None,
                  primitive=cursor.execution.primitive if cursor.execution else None,
                  command=cursor.phase.commands, action_ties=ties, evidence=evidence,
                  status=status, failure=failure)
