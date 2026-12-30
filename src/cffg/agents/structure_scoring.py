"""Compare candidates by independent graph ledgers or by causal predictive log loss."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
import math
import operator

import numpy as np

from cffg.agents.colony import Colony
from cffg.compiler import compile_template
from cffg.core import ConstraintKind, PortRole, Template, expand_plates
from cffg.core.clock import ClockSpec, TickCursor, _digest, _value
from cffg.core.gaussian_agent import FILTER_SPECS, GaussianFilterSpec, range_ports
from cffg.core.serialize import structure_hash
from cffg.vm import ticks
from cffg.vm.params import set_params, with_log_priors
from cffg.vm.readouts.predictive import log_marginal, log_predictive, validate_log_prior
from cffg.vm.engine import Engine
from cffg.vm.learn import Learnables
from cffg.kernels.neural_artifacts import array_digest
from cffg.vm.runtime_types import RunResult, RunStatus, State, _replace


@dataclass(frozen=True)
class Measurement:
    """Observation semantics shared across models. Labels follow category order."""

    units: str
    calibration: str
    base_measure: str
    normalizer_known: bool
    labels: tuple[str, ...] = ()


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    template: Template
    arrays: dict[str, np.ndarray]
    priors: dict[str, object] | None = None
    measurements: Mapping[str, Measurement] = field(default_factory=dict)
    carry: Mapping[str, str] = field(default_factory=dict)
    posterior: Mapping[str, np.ndarray] | None = None


@dataclass(frozen=True)
class Partition:
    """Stable IDs of original artifacts, each with ordered independent graph bindings."""

    partition_id: str
    artifacts: Mapping[str, Sequence[dict[str, object]]]

    def events(self):
        for artifact, events in self.artifacts.items():
            for index, observations in enumerate(events):
                yield artifact, index, observations


@dataclass(frozen=True)
class EventScore:
    artifact: str
    index: int
    status: RunStatus
    inner_status: RunStatus
    energies: tuple[float, ...]
    iterations: int

    @property
    def usable(self):
        return (self.status is RunStatus.CONVERGED and self.inner_status is RunStatus.CONVERGED
                and bool(self.energies) and math.isfinite(self.energies[-1]))


@dataclass
class CandidateScore:
    candidate_id: str
    fit_partition: str
    evaluation_partition: str
    fit_artifacts: tuple[str, ...]
    evaluation_artifacts: tuple[str, ...]
    template_hash: str
    fitted_params_sha256: str | None = None
    schedule: str | None = None
    dtype: str | None = None
    approximation: str | None = None
    data_domains: dict[str, tuple[str, int]] = field(default_factory=dict)
    fit_events: list[EventScore] = field(default_factory=list)
    evaluation_events: list[EventScore] = field(default_factory=list)
    status: str = "pending"
    error: str | None = None
    total_bfe: float | None = None
    rank: int | None = None


def _components(template):
    """A repeat within a connected component closes a cycle, including parallel edges."""
    parents, cyclic = {}, False

    def root(key):
        while key in parents:
            parent = parents[key]
            parents[key] = parents.get(parent, parent)
            key = parents[key]
        return key

    for name, factor in template.factors.items():
        factor_root = root(("factor", name))
        for edge in factor.all_edges().values():
            edge_root = root(("edge", edge))
            if edge_root == factor_root:
                cyclic = True
                continue
            parents[edge_root] = factor_root
    return cyclic, {k: root(("factor", k)) for k in template.factors}


def _record(artifact, index, result: RunResult):
    return EventScore(artifact, index, result.status, result.inner_status,
                      tuple(result.free_energies), result.iterations)


def _unusable(event):
    if event.status is not RunStatus.CONVERGED:
        return event.status.value
    if event.inner_status is not RunStatus.CONVERGED:
        return event.inner_status.value
    return "undefined_energy"


def _learner(engine, base, candidate):
    learner = Learnables(engine, candidate.priors, compiled_params=base.params)
    if candidate.posterior is not None:
        learner.load_state_dict(dict(candidate.posterior), exact=True)
    return learner


def _fit(engine, base, candidate, partition, row, n_iters, tol):
    learner = _learner(engine, base, candidate)
    if learner.plans:
        for artifact, index, observations in partition.events():
            params = learner.write(engine, base.params)
            observed = engine.bind_data(_replace(base, params=params), observations)
            result = engine.run(observed, n_iters, tol=tol, harden_last=n_iters)
            event = _record(artifact, index, result)
            row.fit_events.append(event)
            if not event.usable:
                row.status = _unusable(event)
                return None
            learner.accumulate(engine, result)
        base = _replace(base, params=learner.write(engine, base.params))
    row.fitted_params_sha256 = array_digest(base.params)
    return base


def _validate_candidates(candidates, n_iters, tol):
    ids = [c.candidate_id for c in candidates]
    if not ids or len(set(ids)) != len(ids) or any(not isinstance(name, str) or not name for name in ids):
        raise ValueError("supply candidates with distinct nonempty IDs")
    if n_iters < 0 or (tol is not None and (not math.isfinite(tol) or tol < 0)):
        raise ValueError("n_iters and tolerance must be nonnegative, with finite tolerance")


def _validate_round(candidates, fit, heldout, n_iters, tol):
    _validate_candidates(candidates, n_iters, tol)
    if not fit.partition_id or not heldout.partition_id or fit.partition_id == heldout.partition_id:
        raise ValueError("fit and evaluation require distinct nonempty partition IDs")
    for partition in (fit, heldout):
        if any(not isinstance(key, str) or not key for key in partition.artifacts):
            raise ValueError("every retained artifact requires a nonempty string ID")
        for events in partition.artifacts.values():
            if (not isinstance(events, Sequence) or isinstance(events, (str, bytes))
                    or any(not isinstance(event, Mapping) for event in events)):
                raise ValueError("each artifact must contain a replayable sequence of observation bindings")
    if fit.artifacts.keys() & heldout.artifacts.keys():
        raise ValueError("an original artifact cannot occur in both partitions")


def _spawn(candidate, colony, index, schedule):
    flat = expand_plates(candidate.template)
    if (any(c.kind is ConstraintKind.P_SUBSTITUTION for c in flat.constraints)
            or any(p.role is PortRole.GOAL for p in flat.ports.values())):
        raise ValueError("model evidence requires an ordinary evaluation graph without goals or P-substitution")
    if colony is None:
        engine = Engine(compile_template(flat, arrays=candidate.arrays), schedule=schedule)
        return index, flat, engine, engine.init_state()
    iid = colony.spawn(candidate.template, candidate.arrays)
    instance = colony.instances[iid]
    return iid, flat, colony.engines[instance.key], instance.state


def compare_candidates(candidates: Sequence[Candidate], fit: Partition, heldout: Partition, *,
                       n_iters=100, tol=1e-6, grouped=True, schedule="auto") -> dict[str, CandidateScore]:
    """Learn in artifact/event order, freeze parameters and sum final held-out ledger values.

    Bindings use the same public DATA port names and measurement units for every
    candidate. Each event starts from fresh messages. A candidate without declared
    learnables has fixed parameters. Caller-supplied artifact IDs identify the
    original data across partitions, independently of the values observed.
    """
    n_iters = operator.index(n_iters)
    _validate_round(candidates, fit, heldout, n_iters, tol)
    if schedule not in ("auto", "two_pass", "flood"):
        raise ValueError("expected schedule auto, two_pass or flood")
    colony = Colony(schedule=schedule) if grouped else None
    scores = {}
    ready: dict[int, tuple[CandidateScore, Engine, State]] = {}
    for index, candidate in enumerate(candidates):
        key = structure_hash(candidate.template)
        row = CandidateScore(candidate.candidate_id, fit.partition_id, heldout.partition_id,
                             tuple(fit.artifacts), tuple(heldout.artifacts), key)
        scores[candidate.candidate_id] = row
        iid = None
        try:
            iid, flat, engine, base = _spawn(candidate, colony, index, schedule)
            if engine.arena.mix_groups:
                raise ValueError(
                    "Moment-collapsed Gaussian mixtures have no evidence bound. "
                    "Use causal prequential predictive scoring instead of batch BFE."
                )
            if engine.requires_outer:
                raise ValueError("adaptive surrogate and generalized energies are ineligible for Bethe evidence")
            row.data_domains = {p.name: flat.variables[p.variable].domain_key
                                for p in flat.ports.values() if p.role is PortRole.DATA}
            if _components(flat)[0]:
                row.approximation = "Loopy Bethe approximation to negative log evidence."
            row.schedule = engine.schedule.kind
            row.dtype = base.messages.dtype.name
            trained = _fit(engine, base, candidate, fit, row, n_iters, tol)
            if trained is not None:
                ready[iid] = row, engine, trained
                continue
        except (ValueError, TypeError, LookupError, OSError, ArithmeticError) as exc:
            row.status, row.error = "invalid", str(exc)
        if iid is not None and colony is not None:
            colony.kill(iid)

    observed_ports = set()
    for artifact, index, observations in heldout.events():
        observed_ports.update(observations)
        singles = {}
        for iid, (row, engine, base) in list(ready.items()):
            try:
                state = engine.bind_data(base, observations)
            except (TypeError, LookupError, ValueError) as exc:
                row.status, row.error = "invalid", f"{artifact}[{index}] {exc}"
                del ready[iid]
                if colony is not None:
                    colony.kill(iid)
                continue
            if colony is None:
                singles[iid] = engine.run(state, n_iters, tol=tol, harden_last=n_iters)
            else:
                colony.instances[iid].state = state
        results = singles if colony is None else colony.run(n_iters, tol=tol, harden_last=n_iters)
        for iid, result in results.items():
            row = ready[iid][0]
            row.evaluation_events.append(_record(artifact, index, result))

    _rank((row for row, _, _ in ready.values()), observed_ports)
    return scores


def _rank(rows, observed_ports):
    eligible = []
    for row in rows:
        failed = next((e for e in row.evaluation_events if not e.usable), None)
        if failed is not None:
            row.status = _unusable(failed)
        elif not row.evaluation_events:
            row.status = "empty_evaluation"
        else:
            try:
                row.total_bfe = math.fsum(e.energies[-1] for e in row.evaluation_events)
            except OverflowError:
                row.status = "total_out_of_range"
                continue
            row.status = "converged"
            eligible.append(row)
    for port in observed_ports:
        if len({row.data_domains[port] for row in eligible}) > 1:
            raise ValueError(f"held-out DATA port {port!r} has incomparable observation domains")
    # Anchor each tie at the group's lowest raw total. Summation and state-label
    # reordering can differ by a few working-precision ulps per event.
    anchor = None
    for index, row in enumerate(sorted(eligible, key=lambda r: r.total_bfe), start=1):
        eps = float(np.finfo(row.dtype).eps)
        allowance = math.fsum(8 * eps * max(1.0, abs(e.energies[-1])) for e in row.evaluation_events)
        if anchor is None or row.total_bfe - anchor.total_bfe > allowance + anchor_allowance:
            anchor, anchor_allowance = row, allowance
            anchor.rank = index
        row.rank = anchor.rank


@dataclass(frozen=True)
class LogScore:
    tick: int
    source: str
    nll: float | None
    copy: bool = False


@dataclass
class PredictionScore:
    """Only committed readings contribute to the score. A zero forecast has infinite loss."""

    candidate_id: str
    approximation: tuple[str, ...]
    terms: list[LogScore] = field(default_factory=list)
    status: str = "converged"
    error: str | None = None
    checkpoint: dict = field(default_factory=dict)

    @property
    def total_nll(self):
        if self.status == "zero_probability":
            return math.inf
        if self.status != "converged":
            return None
        return math.fsum(row.nll for row in self.terms if row.nll is not None)


def _measurements(candidate, template, clock):
    sensors = {s.port for s in clock.sources if s.port}
    data = {p.name for p in template.ports.values() if p.role == PortRole.DATA}
    if (not sensors or sensors != candidate.measurements.keys() or set(clock.ports) != data
            or any(not s.port and not s.copy_of for s in clock.sources)):
        raise ValueError("declare one measurement for every likelihood including revealing stops")
    if range_ports(template) & sensors:
        raise ValueError("range evidence needs interval probabilities, not a point density")
    spec = template.agent
    for role in ("action_port", "selector_port", "control_port"):
        action = getattr(spec, role, None)
        if action is not None and action != clock.action_port:
            raise ValueError("applied control differs from the agent binding")
    for s in clock.sources:
        if s.port and (s.kind == "stop" or (clock.gate and clock.gate.observed == s.name)):
            if template.variables[template.ports[s.port].variable].domain_key != ("discrete", 2):
                raise ValueError("a stop requires binary support")
    signature = {}
    for port, measure in candidate.measurements.items():
        variable = template.variables[template.ports[port].variable]
        if not isinstance(measure, Measurement) or measure.normalizer_known is not True:
            raise ValueError("unknown data-dependent normalizer")
        base = {"discrete": "counting", "gaussian": "lebesgue"}.get(variable.family)
        if (not base or measure.base_measure != base
                or not all(isinstance(x, str) and x.strip() for x in (measure.units, measure.calibration))
                or (measure.labels and (len(measure.labels) != variable.cardinality
                                        or len(set(measure.labels)) != len(measure.labels)))):
            raise ValueError(f"invalid base measure or support for {port!r}")
        signature[port] = (variable.domain_key, measure)
    if clock.action_port:
        signature[clock.action_port] = template.variables[template.ports[clock.action_port].variable].domain_key
    return signature


def _bindings(candidate, template):
    spec = template.agent
    if candidate.carry:
        return dict(candidate.carry)
    if isinstance(spec, FILTER_SPECS):
        carry = {spec.prior: spec.posterior}
        regime = getattr(spec, "regime", None)
        if regime:
            carry[regime.prior] = template.factors[regime.transition].edges["out"]
        return carry
    return {b.prior: b.posterior for b in getattr(spec, "beliefs", ()) if b.posterior}


def _approximation(template, engine, carry, learner, cyclic):
    reasons = []
    if cyclic:
        reasons.append("loopy messages")
    if template.constraints or engine.requires_outer:
        reasons.append("constrained inference")
    if engine.arena.mix_groups:
        reasons.append("mixture cavities with moment projection inside the graph")
    if any(f.type == "gaussian_nonlinear" for f in template.factors.values()):
        reasons.append("projected Gaussian moments")
    if len(carry) > 1:
        reasons.append("factorized boundary")
    if learner.plans:
        reasons.append("plug-in parameter messages")
    return tuple(reasons)


@dataclass
class _Branch:
    engine: Engine
    base: State
    model: Candidate
    identity: str
    bindings: dict
    learner: Learnables
    score: PredictionScore
    components: dict
    cursor: TickCursor = TickCursor()
    history: str = ""
    prior: dict = field(default_factory=dict)
    retained: dict = field(default_factory=dict)

    def _install(self, params, updates):
        categorical = {k: v["log"] for k, v in updates.items() if "log" in v}
        other = {k: v for k, v in updates.items() if k not in categorical}
        if other:
            params = set_params(self.engine, params, other)
        if categorical:
            params = with_log_priors(self.engine, params, categorical)
        return params

    def start(self, delivery):
        """A fresh slice. The current applied primitive is the only new input."""
        params = self.learner.write(self.engine, self.base.params)
        updates = dict(self.prior)
        spec = self.model.template.agent
        if isinstance(spec, GaussianFilterSpec) and spec.control_matrix is not None:
            if delivery.cursor.execution is None:
                raise ValueError("missing affine control")
            offset = self.model.template.factors[spec.transition].param_blobs["offset"]
            control = np.atleast_1d(delivery.cursor.execution.primitive)
            arrays = self.model.arrays
            updates[spec.transition] = {"offset": arrays[offset] + arrays[spec.control_matrix] @ control}
        return _replace(self.base, params=self._install(params, updates))

    def commit(self, clock, delivery, result, adapt, terms, history, data):
        state, cursor, learner = result.state, delivery.cursor, self.learner
        updates = {}
        for name, edge in self.bindings.items():
            if self.engine.arena.edges[edge].dim:
                mean, cov = self.engine.gaussian_marginal(state, edge)
                updates[name] = {"mean": mean, "cov": cov}
            else:
                updates[name] = {"log": log_marginal(self.engine, state, edge)}
        self._install(state.params, updates)
        if adapt and learner.plans:
            if clock.parameters:
                learner, cursor = ticks.stage_learning(
                    learner, self.engine, result, cursor, delivery.phases,
                    only=clock.parameters, exclude_sources=ticks._excluded(self.engine, clock, delivery),
                )
            elif delivery.phases.observed:
                owners = self.engine._observation_sources
                seen = {f for s in clock.sources if s.name in delivery.phases.observed for f in owners[s.port]}
                sensors = {f for s in clock.sources if s.port for f in owners[s.port]}
                touched = {self.components[f] for f in seen}
                excluded = sensors - seen | {f for f, k in self.components.items() if k not in touched}
                learner = learner.copy()
                learner.accumulate(self.engine, result, exclude_sources=excluded)
        # Only scheduled inputs can survive a subsequent omitted write.
        if clock.components:
            self.retained = {k: v for k, v in data.items() if k != clock.action_port and v is not None}
        self.prior, self.cursor, self.learner = updates, cursor, learner
        self.history = history
        self.score.terms.extend(terms)

    def checkpoint(self, clock):
        def pack(fields):
            return {k: [v.dtype.str, v.tolist()] for k, v in fields.items()}

        payload = dict(version=1, identity=self.identity, history=self.history,
                       prior={k: pack(v) for k, v in self.prior.items()}, retained=self.retained,
                       cursor=self.cursor.checkpoint(clock), learning=pack(self.learner.state_dict()))
        return dict(payload, digest=_digest(payload))

    def restore(self, clock, record):
        def unpack(fields):
            result = {}
            for k, (dtype, values) in fields.items():
                if np.dtype(dtype).kind == "U" and isinstance(values, str):
                    result[k] = np.asarray(values)
                elif np.dtype(dtype) in (np.dtype("float32"), np.dtype("float64")):
                    result[k] = np.asarray(values, dtype=dtype)
                else:
                    raise ValueError
            return result

        try:
            fields = dict(record)
            if (fields.pop("digest") != _digest(fields) or fields["identity"] != self.identity
                    or type(fields["version"]) is not int or fields["version"] != 1):
                raise ValueError
            self.cursor = TickCursor.restore(clock, fields["cursor"])
            self.history = fields["history"]
            self.retained = {k: _value(v) for k, v in fields["retained"].items()}
            if (self.cursor.phase.buffered or not self.retained.keys() <= self.model.measurements.keys()
                    or (self.retained and not clock.components) or not isinstance(self.history, str)
                    or (self.cursor.tick and len(self.history) != 64)):
                raise ValueError
            self.engine.bind_data(self.base, self.retained)
            self.prior = {k: unpack(v) for k, v in fields["prior"].items()}
            if set(self.prior) != (self.bindings.keys() if self.cursor.tick else set()):
                raise ValueError
            for name, values in self.prior.items():
                edge = self.engine.arena.edges[self.bindings[name]]
                if values.keys() != ({"mean", "cov"} if edge.dim else {"log"}):
                    raise ValueError
                if not edge.dim:
                    validate_log_prior(values["log"], self.base.messages.dtype, edge.card)
            self._install(self.base.params, self.prior)
            self.learner.load_state_dict(unpack(fields["learning"]), exact=True)
            if self.cursor.phase.deferred:
                ticks.resume_learning(self.learner, self.cursor)
            if self.checkpoint(clock)["digest"] != record["digest"]:
                raise ValueError
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("incompatible predictive checkpoint, replay the prefix") from exc


def _branches(candidates, clock, colony, schedule, resume):
    signature, history, branches = None, None, {}
    if resume is not None and resume.keys() != {c.candidate_id for c in candidates}:
        raise ValueError("resume every candidate from a common cutoff")
    for index, candidate in enumerate(candidates):
        iid, flat, engine, base = _spawn(candidate, colony, index, schedule)
        if flat.clock and flat.clock != clock:
            raise ValueError("prediction clock differs from the declared clock")
        measures = _measurements(candidate, flat, clock)
        if signature is not None and measures != signature:
            raise ValueError("incomparable measurement domains, units or calibration")
        signature = measures
        bindings = _bindings(candidate, flat)
        learner = _learner(engine, base, candidate)
        if clock.parameters and engine.arena.clock != clock:
            raise ValueError("scheduled learning requires a declared model clock")
        cyclic, components = _components(flat)
        label = _approximation(flat, engine, bindings, learner, cyclic)
        identity = _digest((structure_hash(candidate.template), array_digest(candidate.arrays),
                            array_digest(learner.state_dict()), bindings, base.messages.dtype.str,
                            {k: asdict(v) for k, v in candidate.measurements.items()}))
        score = PredictionScore(candidate.candidate_id, label)
        branch = _Branch(engine, base, candidate, identity, bindings, learner, score, components)
        if resume is not None:
            branch.restore(clock, resume[candidate.candidate_id])
        prefix = branch.history, branch.retained, branch.cursor.tick
        if history is not None and history != prefix:
            raise ValueError("predictive histories do not share a common cutoff")
        history = prefix
        branches[iid] = branch
    return branches


def compare_predictions(candidates: Sequence[Candidate], steps, *, clock: ClockSpec, adapt: bool,
                        resume=None, grouped=True, schedule="auto", n_iters=100, tol=1e-6):
    """Score one causal stream. Each step supplies keyword arguments to TickCursor.stage.

    Condition on the just-executed primitive. Factor a simultaneous observation
    by the chain rule in source order. Delay all learning until every conditional
    has been scored. Pass each row's checkpoint in resume to score a suffix.
    Omitting resume resets the stream. No candidate, prior or snapshot is mutated.
    """
    n_iters = operator.index(n_iters)
    _validate_candidates(candidates, n_iters, tol)
    if type(adapt) is not bool:
        raise ValueError("explicitly select frozen or adaptive scoring")
    colony = Colony(schedule=schedule) if grouped else None
    branches = _branches(candidates, clock, colony, schedule, resume)
    if not adapt and any(b.cursor.phase.deferred for b in branches.values()):
        raise ValueError("cannot freeze unpublished statistics mid-interval")
    active = dict(branches)

    def retire(iid, status, error=None):
        row = active.pop(iid).score
        row.status, row.error = status, error
        if colony is not None:
            colony.kill(iid)

    for step in steps:
        if not active:
            break
        inputs = dict(step)
        inputs["events"] = tuple(inputs.get("events", ()))
        if inputs.get("elapsed", 1) not in (0, 1):
            raise ValueError("bind each transition separately")
        deliveries = {i: branch.cursor.stage(clock, **inputs) for i, branch in active.items()}
        delivery = next(iter(deliveries.values()))
        if delivery.retry:
            continue
        if delivery.cursor.phase.buffered:
            raise ValueError("score observations at capture before buffering")
        fresh = {e.id.source for e in delivery.events}
        ordered = [s for s in clock.sources if s.name in fresh]
        if not delivery.elapsed and any(s.port for s in ordered):
            raise ValueError("submit co-firing likelihoods together at their physical boundary")
        history = _digest((next(iter(active.values())).history, [asdict(e) for e in delivery.events],
                           asdict(delivery.cursor.execution) if delivery.cursor.execution else None,
                           delivery.elapsed))
        terms = {i: [] for i in active}
        retained = next(iter(active.values())).retained
        bindings = {s.port: None if s.port in delivery.writes else retained.get(s.port)
                    for s in clock.sources if s.port}
        if clock.action_port and delivery.elapsed:
            bindings[clock.action_port] = delivery.cursor.execution.primitive
        if not delivery.elapsed:
            for i, branch in active.items():
                branch.cursor, branch.history = deliveries[i].cursor, history
                branch.score.terms.extend(LogScore(branch.cursor.tick, s.name, 0., True) for s in ordered)
            continue
        bases = {i: branch.start(deliveries[i]) for i, branch in active.items()}
        for source in [*ordered, None]:
            if not active:
                break
            if source is not None:
                value = delivery.writes.get(source.port)
                if source.copy_of or value is None:
                    for rows in terms.values():
                        rows.append(LogScore(delivery.cursor.tick, source.name,
                                             0. if source.copy_of else None, bool(source.copy_of)))
                    continue
            single = {}
            for i, branch in active.items():
                state = branch.engine.bind_data(bases[i], bindings)
                if colony is None:
                    single[i] = branch.engine.run(state, n_iters, tol=tol)
                else:
                    colony.instances[i].state = state
            results = single if colony is None else colony.run(n_iters, tol=tol)
            for i, result in results.items():
                branch = active[i]
                if result.status is not RunStatus.CONVERGED or result.inner_status is not RunStatus.CONVERGED:
                    retire(i, _unusable(result), str(result.failure))
                    continue
                try:
                    if source is None:
                        branch.commit(clock, deliveries[i], result, adapt, terms[i], history, bindings)
                    else:
                        nll = -log_predictive(branch.engine, result.state, source.port, value)
                        terms[i].append(LogScore(delivery.cursor.tick, source.name, nll))
                        if nll == math.inf:
                            branch.score.terms.extend(terms[i])
                            retire(i, "zero_probability")
                except (ValueError, TypeError, ArithmeticError, np.linalg.LinAlgError) as error:
                    retire(i, "invalid", str(error))
            if source is not None:
                bindings[source.port] = value
    for branch in branches.values():
        branch.score.checkpoint = branch.checkpoint(clock)
    return {b.score.candidate_id: b.score for b in branches.values()}
