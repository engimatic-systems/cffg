"""Transactional host phases for Engine. Solves and posterior updates keep their native owners."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
import json

import numpy as np

from cffg.core.clock import ClockSpec
from cffg.vm.carry import install_boundary, stage_boundary
from cffg.vm.runtime_types import RunStatus, TickResult, _replace


def factor_components(endpoints):
    """A repeat within a connected component closes a cycle, including parallel edges."""
    parents, cyclic = {}, False

    def root(key):
        while key in parents:
            parent = parents[key]
            parents[key] = parents.get(parent, parent)
            key = parents[key]
        return key

    for edge, ends in endpoints.items():
        for name, _ in ends:
            factor_root = root(("factor", name))
            edge_root = root(("edge", edge))
            if edge_root == factor_root:
                cyclic = True
                continue
            parents[edge_root] = factor_root
    return cyclic, {k: root(("factor", k)) for ends in endpoints.values() for k, _ in ends}


def unobserved(engine, clock, phases, *, controlled=False):
    """Keep an unrelated reading or control from charging a disconnected learner."""
    components = engine._factor_components[1]
    observed = set(phases.observed)
    ports = {s.port for s in clock.sources if s.port and s.name in observed}
    if controlled and clock.action_port:
        ports.add(clock.action_port)
    live = {components[f] for port in ports
            for f, _ in engine.arena.endpoints[engine.arena.ports[port].variable]}
    return {f for f, key in components.items() if key not in live}


def observation_sources(model):
    """Map DATA ports to their generating factors through equality wires."""
    from cffg.core.ir import PortRole, Template

    if isinstance(model, Template):
        endpoints = defaultdict(list)
        for factor in model.factors.values():
            for role, edge in factor.edges.items():
                endpoints[edge].append((factor.name, role))
        equality = {f.name for f in model.factors.values() if f.type == "equality"}
    else:
        endpoints = model.endpoints
        equality = {name for g in (*model.groups, *model.gauss_groups)
                    if g.type == "equality" for name in g.members}
    branches = defaultdict(list)
    for edge, ends in endpoints.items():
        for name, _ in ends:
            if name in equality:
                branches[name].append(edge)

    def owners(edge):
        pending, seen, sources = [edge], set(), set()
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            for name, role in endpoints[current]:
                if name in equality:
                    pending.extend(branches[name])
                elif role == "out":
                    sources.add(name)
        return frozenset(sources)

    return {key: owners(port.variable) for key, port in model.ports.items()
            if port.role == PortRole.DATA}


def _identity(params):
    digest = sha256()
    for name, value in sorted(params.items()):
        digest.update(json.dumps([name, value.dtype.str, value.shape]).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def _encode(base, candidate):
    return json.dumps([_identity(base), {k: [v.dtype.str, v.tolist()] for k, v in candidate.items()}],
                      allow_nan=False, sort_keys=True, separators=(",", ":"))


def _decode(base, record):
    identity, arrays = json.loads(record)
    if identity != _identity(base) or arrays.keys() != base.keys():
        raise ValueError("deferred statistics disagree with the frozen parameter version")
    result = {}
    for key, (dtype, values) in arrays.items():
        data = np.asarray(values)
        if data.dtype.kind not in "iuf" or data.shape != base[key].shape or np.dtype(dtype).kind != "f":
            raise ValueError("invalid deferred parameter field")
        result[key] = np.asarray(values, dtype=dtype)
    return result


def resume_learning(learner, cursor):
    """Check the identity, layout and numerical domain of every staged owner."""
    candidate = learner.copy()
    if cursor.phase.deferred:
        try:
            for name, record in cursor.phase.deferred:
                candidate.params[name] = _decode(learner.params[name], record)
        except (TypeError, KeyError, AttributeError, OverflowError) as exc:
            raise ValueError("invalid pending learner state") from exc
        return candidate.copy()
    return candidate


def stage_learning(learner, engine, result, cursor, phases, *, only, exclude_sources):
    """Accumulate once at inference, publish selected owners at their own boundaries."""
    candidate = resume_learning(learner, cursor)
    if result is not None and (only is None or only):
        candidate.accumulate(engine, result, only=only, exclude_sources=exclude_sources)
    return publish_learning(learner, candidate, engine.arena.clock, cursor, phases)


def publish_learning(learner, candidate, clock, cursor, phases):
    """Install due owners and carry the rest relative to their frozen versions."""
    pending = {}
    due = set(phases.learn)
    for c in clock.components:
        for name in c.parameters:
            if c.name in due:
                continue
            base, updated = learner.params[name], candidate.params[name]
            if _identity(base) != _identity(updated):
                pending[name] = _encode(base, updated)
            candidate.params[name] = {k: v.copy() for k, v in base.items()}
    phase = replace(cursor.phase, deferred=tuple(sorted(pending.items())))
    return candidate, replace(cursor, phase=phase)


def _excluded(engine, clock, delivery):
    sources = engine._observation_sources
    eligible = {s for p in engine.arena.learn_plans for s in p.sources}
    sensors = set().union(*(f for port, f in sources.items() if port != clock.action_port))
    observed = set(delivery.phases.observed)
    seen = set().union(*(sources[s.port] for s in clock.sources if s.name in observed))
    if not delivery.elapsed or delivery.cursor.execution is None:
        return eligible - seen
    return sensors - seen | unobserved(engine, clock, delivery.phases, controlled=True)


def run_tick(engine, state, cursor, n_iters, events, execution, elapsed, learner, options):
    """One staged delivery. Co-firing components share a single signed graph ledger."""
    if elapsed not in (0, 1):
        raise ValueError("bind each transition separately")
    clock = engine.arena.clock or ClockSpec()
    if bool(clock.parameters) != (learner is not None):
        raise ValueError("a scheduled learner must match the declared learning phases")
    delivery = cursor.stage(clock, events, execution=execution, elapsed=elapsed)
    if delivery.retry:
        return TickResult(state, cursor, (), None, learner=learner)
    next_cursor, phases = delivery.cursor, delivery.phases
    result, outputs = None, {}
    if next_cursor.phase.buffered:
        pending = dict(next_cursor.phase.buffered)
        check = {s.port: pending[s.name] for s in clock.sources if s.name in pending}
        engine.bind_data(state, check)  # Reject invalid samples before consuming their identities.
    solve = not clock.components or phases.infer or phases.renew or clock.action_port
    if not elapsed and not delivery.writes:
        solve = bool(phases.infer or phases.renew)
    if solve:
        candidate = state
        if learner is not None:
            missing = (port for port, value in delivery.writes.items() if value is None)
            params = learner.write(engine, state.params, only=clock.parameters, missing_ports=missing)
            candidate = _replace(state, params=params)
        if cursor.carries and elapsed:
            params = install_boundary(engine, candidate.params, cursor.carries)
            candidate = _replace(candidate, params=params)
        if delivery.writes:
            candidate = engine.bind_data(candidate, delivery.writes)
        result = engine.run(candidate, n_iters, **options)
        if result.status is not RunStatus.CONVERGED:
            return TickResult(state, cursor, (), result, learner=learner)
        # Same-slice evidence can revise a pending boundary without applying
        # the transition a second time. Pure renewals leave it untouched.
        if engine.arena.carries and (elapsed or delivery.events):
            next_cursor = replace(next_cursor, carries=stage_boundary(engine, result.state))
        state = result.state
        inferring = set(phases.infer)
        edges = {edge for c in clock.components if c.name in inferring for edge in c.outputs}
        commands = {c.name: c.command for c in clock.components if c.command}
        renew = tuple(commands[k] for k in phases.renew if k in commands)
        if edges or renew:
            beliefs = engine.marginals(state, edges=sorted(edges.union(renew)))
            outputs = {key: beliefs[key] for key in sorted(edges)}
            commands = dict(next_cursor.phase.commands)
            commands.update((key, int(np.argmax(beliefs[key]))) for key in renew)
            next_cursor = replace(next_cursor, phase=replace(next_cursor.phase,
                                  commands=tuple(sorted(commands.items()))))
    if learner is not None:
        learner, next_cursor = stage_learning(learner, engine, result, next_cursor, phases,
                                             only=clock.parameters,
                                             exclude_sources=_excluded(engine, clock, delivery))
    return TickResult(state, next_cursor, delivery.events, result, phases, outputs, learner)
