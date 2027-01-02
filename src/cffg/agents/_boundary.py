"""One bounded receipt per rolling window, shared by all checkpoint formats."""

from dataclasses import asdict, dataclass, replace

import jax
import numpy as np

from cffg.agents.rollout_planning import map_indices
from cffg.core.clock import _digest, _value
from cffg.kernels.neural_artifacts import array_digest
from cffg.vm.boundary import Evidence, ProjectedEvidence, digest, ledger, outcome
from cffg.vm.runtime_types import FailureDiagnostic, RunStatus


@dataclass(frozen=True)
class Receipt:
    generation: int = 0
    history: str | None = None
    applied: object = None
    primitive: object = None
    evidence: Evidence | None = None
    complete: bool = False
    status: str | None = None
    failure: FailureDiagnostic | None = None

    def advance(self, **fields):
        return replace(self, generation=self.generation + 1, **fields)


def commit(agent, applied, readings, result, phases):
    """Retain one mask and an input digest. A period ledger covers several fast ticks."""
    old = agent._receipt
    values = {port: _value(readings.get(port)) for port in sorted(agent._input_fields)}
    mask = tuple((k, v is not None) for k, v in values.items())
    primitive = _value(applied)
    option = agent.cursor.execution.applied if agent.cursor.execution else primitive
    history = _digest((old.history, option, primitive, values))
    previous, rows, credits = {}, (), ()
    period = hasattr(agent, "_period")
    if period:
        if not old.complete:
            if old.evidence:
                previous = dict(old.evidence.counts)
            elif old.history == "legacy":
                # An old mid-period snapshot has no count for its prefix.
                previous = dict.fromkeys(values)
        rows = tuple(("region", k, float(v), None) for k, v in vars(result.ledger).items())
        credits = tuple((r.owner, int(r.due), int(r.cutoff), r.status, float(np.sum(r.contribution)))
                        for r in result.credit)
    counts = tuple((k, None if previous.get(k, 0) is None else previous.get(k, 0) + int(present))
                   for k, present in mask)
    objective = "gfe" if agent.filter.has_gfe else "bfe"
    if result is None or isinstance(result, ProjectedEvidence):
        objective = "projected"
    evidence = Evidence("period" if period else "filter", objective, agent.filter_energy,
                        mask, counts, rows, phases.observed, credits)
    agent._receipt = old.advance(history=history, applied=option, primitive=primitive,
                                 evidence=evidence, complete=period and result.period_complete,
                                 status=RunStatus.CONVERGED.value, failure=None)
    # Materialize optional detailed rows only for inspection or checkpointing.
    agent._boundary_result = None if period else result


def _record(agent):
    receipt = agent._receipt
    if agent._boundary_result is not None:
        owners = ledger(agent.filter, agent._boundary_result)
        receipt = replace(receipt, evidence=replace(receipt.evidence, owners=owners))
    return receipt


def _goals(progress):
    if progress is None:
        return ()
    due = []
    for name, row in sorted(progress.records.items()):
        if not row["closed"]:
            goal = progress.declaration(name)
            deadline = goal.step or goal.over.length
            due.append((name, None if deadline is None else max(0, deadline - row["ticks"])))
    return tuple(due)


def _identity(agent):
    progress = agent._progress.state_dict()["sha256"] if agent._progress is not None else None
    if hasattr(agent, "_identity"):
        rng = None if agent._legacy else agent._rng.bit_generator.state
        regime = array_digest(agent._regime.current.arrays()) if agent._regime is not None else None
        return agent._identity, rng, regime, progress, _value(agent._applied)
    goals = agent._goal_counts
    common = (agent.select, agent.n_sweeps, agent.rng.bit_generator.state, progress,
              array_digest(goals.priors), array_digest(goals.pending or {}))
    if hasattr(agent, "_period"):
        return common, agent._period.artifact_hash
    key = agent.planning_key_cursor
    planning = (agent._planning.refresh_policy, agent._planning.epoch,
                _value(jax.random.key_data(key))) if key is not None else None
    return (common, agent._plan_structure_hash, agent._filter_structure_hash,
            agent._plan_parameter_hash, agent._filter_parameter_hash, agent.damp, planning)


def inspect(agent):
    receipt, pending, cursor = _record(agent), agent._pending, agent.cursor
    if hasattr(agent, "_period"):
        beliefs = {"joint": agent.current_joint}
        params = agent.concentrations
    else:
        beliefs = (agent.beliefs if hasattr(agent, "beliefs") else
                   dict(zip(("mean", "covariance"), agent.belief, strict=True)))
        if getattr(agent, "_other", None):
            beliefs.update({f"carry:{name}": value for name, value in agent._other.items()})
        params = agent.learnables.state_dict()
    phase = None
    ties = ()
    status, failure = receipt.status, receipt.failure
    if pending is not None:
        d = pending.decision
        phase = (pending.preview, pending.execution, _value(d.command), d.held,
                 array_digest(pending.goals or {}))
        if d.option is not None:
            phase += (d.option, d.option_held, d.option_scores)
            if d.option_scores:
                indices = (agent._options.gate.index(name) for name, cost in d.option_scores
                           if cost == d.free_energy)
                ties = (("option", tuple(indices)),)
        if not d.held and d.probabilities is not None:
            ties = (("action", tuple(map(int, map_indices(d.probabilities)))),)
        if pending.feedback is None:
            status, failure = outcome(d)
    cutoff = _digest((receipt.history, [asdict(r) for r in cursor.receipts],
                      pending.feedback if pending else None))
    goals = _goals(agent._progress)
    identity = (_identity(agent), receipt.generation, phase, goals, array_digest(params))
    return digest(agent.filter, cursor, identity=identity, cutoff=cutoff, beliefs=beliefs,
                  applied=cursor.execution.applied if cursor.execution else receipt.applied,
                  primitive=cursor.execution.primitive if cursor.execution else receipt.primitive,
                  evidence=receipt.evidence, goals_due=goals,
                  planning_score=pending.decision.free_energy if pending else None,
                  held=bool(pending and pending.decision.held),
                  action_ties=ties, command=_value(agent._request), status=status, failure=failure)


def checkpoint(agent):
    payload = dict(version=1, tick=agent.tick, episode=agent.cursor.episode, **asdict(_record(agent)))
    return dict(payload, digest=_digest(payload))


def restore(agent, cursor, document, *, graph=False):
    """Stage extensions before publishing any native checkpoint fields."""
    if document is None:
        return cursor, Receipt(history="legacy", complete=not cursor.tick)
    try:
        if not isinstance(document, dict):
            raise ValueError
        fields = dict(document)
        checksum = fields.pop("digest")
        if checksum != _digest(fields):
            raise ValueError
        episode = fields.pop("episode")
        if (type(episode) is not int or episode < 0
                or type(fields["version"]) is not int or fields.pop("version") != 1
                or type(fields["tick"]) is not int or fields.pop("tick") != cursor.tick
                or (agent._clock is not None and episode != cursor.episode)
                or type(fields["generation"]) is not int or fields["generation"] < 0
                or type(fields["complete"]) is not bool
                or fields["status"] not in {None, "proven_impossible", "lost_support",
                                           "unproven_infeasible", *RunStatus}
                or (fields["history"] not in (None, "legacy")
                    and (not isinstance(fields["history"], str) or len(fields["history"]) != 64))):
            raise ValueError
        if fields["failure"] is not None:
            fields["failure"] = FailureDiagnostic(**fields["failure"])
        fields["applied"] = _value(fields["applied"])
        fields["primitive"] = _value(fields["primitive"])
        if cursor.execution and fields["evidence"] is not None and (
                fields["applied"] != cursor.execution.applied
                or fields["primitive"] != cursor.execution.primitive):
            raise ValueError
        if fields["evidence"] is not None:
            data = {k: _value(v) for k, v in fields["evidence"].items()}
            evidence = Evidence(**data)
            scope = "graph" if graph else "period" if hasattr(agent, "_period") else "filter"
            if (evidence.scope != scope
                    or evidence.objective not in ("gfe", "bfe", "projected")
                    or (evidence.total is not None and type(evidence.total) not in (int, float))
                    or tuple(k for k, _ in evidence.mask) != tuple(sorted(agent._input_fields))
                    or any(type(v) is not bool and not (graph and v is None) for _, v in evidence.mask)
                    or tuple(k for k, _ in evidence.counts) != tuple(k for k, _ in evidence.mask)
                    or any(not (evidence.scope in ("period", "graph") and n is None)
                           and (type(n) is not int or not 0 <= n <= (1 if graph else cursor.tick))
                           for _, n in evidence.counts)
                    or (evidence.scope in ("filter", "graph")
                        and dict(evidence.counts) != dict(evidence.mask))
                    or any(type(v) is not float for _, _, v, _ in evidence.owners)
                    or any(type(v) is not float for _, _, _, _, v in evidence.credits)):
                raise ValueError
            fields["evidence"] = evidence
        return replace(cursor, episode=episode), Receipt(**fields)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("incompatible rolling boundary record") from exc
