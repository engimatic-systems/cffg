"""The rolling lifecycle over one compiled, clocked factor graph."""

from collections.abc import Mapping
from dataclasses import asdict, is_dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np

from cffg.agents import _boundary
from cffg.agents._rolling import RollingDecision, _Pending, _synchronized
from cffg.agents.agent import RollingAgent
from cffg.core.clock import Execution, TickCursor, _digest
from cffg.core.phases import count
from cffg.kernels.neural_artifacts import array_digest, read_artifact, write_artifact
from cffg.vm.boundary import _data, graph_evidence
from cffg.vm.carry import install_boundary
from cffg.vm.ticks import resume_learning


def _arrays(state, learner):
    values = {f"state:{i}": v for i, v in enumerate(jax.tree_util.tree_leaves(state))}
    if learner is not None:
        values.update({f"learn:{k}": v for k, v in learner.state_dict().items()})
    return values


def _proposal(pending):
    if pending is None:
        return None
    decision = pending.decision
    return dict(command=decision.command, options=dict(decision.options),
                held=decision.held, execution=pending.execution)


class GraphWindow(RollingAgent):
    """Keep the same state, cursor and learner triple used by direct callers."""

    _legacy_draw = False
    _progress = _last_progress = None

    def __init__(self, engine, command, learner, n_iters, tol, carry_budget):
        clock = engine.arena.clock
        if clock is None:
            raise ValueError("a graph window needs a declared clock")
        if bool(clock.parameters) != (learner is not None):
            raise ValueError("a scheduled learner must match the declared learning phases")
        self.filter = engine
        self.state = engine.init_state()
        self.learnables = learner.copy() if learner is not None else None
        self._start_clock(tuple(_data(engine, self.state)), clock.action_port, graph=True)
        self._n_iters = count(n_iters, "solver budget")
        self._tol = float(tol)
        if not np.isfinite(self._tol) or self._tol < 0:
            raise ValueError("invalid solver tolerance")
        self._carry_budget = carry_budget
        self._commands = {c.command: c for c in clock.components if c.command}
        if command is None and len(self._commands) == 1:
            command = next(iter(self._commands))
        if command is not None and command not in self._commands:
            raise ValueError("select a declared categorical command edge")
        if command is not None and clock.action_port:
            actuator = engine.arena.ports[clock.action_port].variable
            if engine.arena.edges[command].domain_key != engine.arena.edges[actuator].domain_key:
                raise ValueError("command and primitive port must have matching domains")
        self._command = command
        base = engine.boundary(self.state, self.cursor, learner=self.learnables)
        self._identity = _digest((
            base.revision, engine.schedule.fingerprint, engine.stage_unroll_limit,
            engine.cut_observed_data, tuple(map(asdict, engine.arena.carries)),
            command, self._n_iters, self._tol,
            asdict(carry_budget) if is_dataclass(carry_budget) else carry_budget,
        ))

    @_synchronized
    def boundary(self):
        current = self.filter.boundary(self.state, self.cursor, learner=self.learnables)
        record = _boundary._record(self)
        revision = _digest((self._identity, current.revision, record.generation, _proposal(self._pending)))
        command = self._pending.decision.command if self._pending else current.command
        return replace(current, revision=revision, command=command, evidence=record.evidence,
                       status=record.status, failure=record.failure)

    @property
    def decision_due(self):
        owner = self._commands.get(self._command)
        return bool(owner and self.cursor.can_renew(self._clock, owner.name))

    @staticmethod
    def _preview(preview):
        if not isinstance(preview, Mapping) or preview:
            raise ValueError("supply graph inputs through clock events")
        return "", None

    def _tick(self, state, cursor, learner, **inputs):
        return self.filter.run_tick(state, cursor, self._n_iters, learner=learner, tol=self._tol,
                                    carry_budget=self._carry_budget, **inputs)

    def _decision(self, state, cursor, learner):
        if self._command is None or any(c.gate and not c.command for c in self._clock.components):
            raise ValueError("declare a command per gate and select the physical command edge")
        commands = dict(cursor.phase.commands)
        if not commands and not cursor.episode_tick:
            preview = self._tick(state, cursor, learner, elapsed=0)
            preview.result.require_converged()
            commands = preview.commands
        mode = self._commands[self._command]
        if self._command not in commands:
            raise ValueError("no command has been issued at this boundary")
        options = tuple((c.name, commands[c.command]) for c in self._clock.lineage if c.gate)
        return RollingDecision(cursor.tick, commands[self._command], None, options=options,
                               held=not cursor.can_renew(self._clock, mode.name), planner="graph")

    def _choose(self, key, data):
        return _Pending(key, self._decision(self.state, self.cursor, self.learnables))

    @_synchronized
    def forecast(self, execution, *, expected=None):
        """Preview one physical transition with no sensor sample or publication."""
        self._accept(expected)
        if self._pending and self._pending.execution:
            raise ValueError("reconcile execution before forecasting")
        return self._tick(self.state, self.cursor, self.learnables, execution=execution)

    @_synchronized
    def run_tick(self, *, events=(), execution=None, elapsed=1, expected=None):
        """Publish one accepted engine transaction. A refusal leaves the triple intact."""
        self._accept(expected)
        step = self._tick(self.state, self.cursor, self.learnables, events=events,
                          execution=execution, elapsed=elapsed)
        if step.cursor is self.cursor:
            return step
        applied = step.cursor.execution
        evidence = (graph_evidence(self.filter, step.result, step.phases.observed, details=False)
                    if step.result is not None else None)
        self._boundary_result = step.result if evidence else None
        self.state, self._cursor, self.learnables = step.state, step.cursor, step.learner
        self._receipt = self._receipt.advance(
            applied=applied.applied if applied else None, primitive=applied.primitive if applied else None,
            evidence=evidence, status=step.result.status.value if step.result else None, failure=None,
        )
        self._pending = None
        return step

    @_synchronized
    def observe(self, applied, *, events, expected=None):
        """Apply a proposal or an override, retaining the common failure contract."""
        self._accept(expected)
        if applied is None:
            self.abandon(executed=None)
        execution = applied if isinstance(applied, Execution) else Execution(applied, applied)
        old, pending = self.cursor, self._pending
        if pending:
            self._pending = replace(pending, execution="applied")
        step = self.run_tick(execution=execution, events=events)
        if step.result is None and old is step.cursor:
            self._pending = pending  # A retry cannot consume a newer proposal.
        if step.result is not None:
            step.result.require_converged()
        return step

    def _reset(self, baseline):
        if baseline is not None:
            raise ValueError("a graph window resets to its compiled priors")
        cursor = self.cursor.reset()
        self.state, self._cursor = self.filter.init_state(), cursor

    def _save(self, path):
        data = _arrays(self.state, self.learnables)
        record = dict(format="clocked_graph", version=1, identity=self._identity,
                      cursor=self.cursor.checkpoint(self._clock), receipt=_boundary.checkpoint(self),
                      proposal=_proposal(self._pending))
        record["digest"] = _digest((record, array_digest(data)))
        write_artifact(path, record, data)

    def _load(self, path):
        layout = _arrays(self.state, self.learnables)
        record, data = read_artifact(path, format_name="clocked_graph", fields=layout)
        checksum = record.pop("digest", None)
        if (checksum != _digest((record, array_digest(data)))
                or record.get("identity") != self._identity
                or set(record) != {"format", "version", "identity", "cursor", "receipt", "proposal"}):
            raise ValueError("incompatible graph checkpoint")
        if not isinstance(record["receipt"], dict):
            raise ValueError("missing graph boundary receipt")
        cursor = TickCursor.restore(self._clock, record["cursor"])
        cursor, receipt = _boundary.restore(self, cursor, record["receipt"], graph=True)
        leaves, tree = jax.tree_util.tree_flatten(self.state)
        staged = []
        for index, ref in enumerate(leaves):
            raw = data[f"state:{index}"]
            if raw.shape != ref.shape or raw.dtype != ref.dtype or not np.isfinite(raw).all():
                raise ValueError("invalid graph checkpoint state")
            value = jnp.asarray(raw)
            if value.dtype != raw.dtype:
                raise ValueError("incompatible checkpoint precision")
            staged.append(value)
        state = jax.tree_util.tree_unflatten(tree, staged)
        if cursor.episode_tick and self._clock.control_ports and self.filter.arena.carries and not cursor.carries:
            raise ValueError("missing graph checkpoint carry")
        if cursor.carries:
            install_boundary(self.filter, state.params, cursor.carries)
        for key, value in cursor.phase.commands:
            if value >= self.filter.arena.edges[key].card:
                raise ValueError("invalid checkpoint command")
        learner = None
        if self.learnables is not None:
            learner = self.learnables.copy()
            learner.load_state_dict({k[6:]: v for k, v in data.items() if k.startswith("learn:")}, exact=True)
            resume_learning(learner, cursor)
        proposal, pending = record["proposal"], None
        if proposal is not None:
            if not isinstance(proposal, dict):
                raise ValueError("invalid graph checkpoint proposal")
            decision = self._decision(state, cursor, learner)
            pending = _Pending("", decision, execution=proposal.get("execution"))
            if _proposal(pending) != proposal:
                raise ValueError("inconsistent checkpoint proposal")
        self.state, self._cursor, self.learnables = state, cursor, learner
        self._pending, self._receipt, self._boundary_result = pending, receipt, None
