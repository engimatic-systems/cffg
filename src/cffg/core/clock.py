"""Portable time declarations and immutable, bounded feedback ownership.

Times are integer boundaries. The world advances over [t, t + elapsed).
Delivery and one joint conditioning step happen at the right boundary.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import math
from functools import cached_property

from cffg.core.phases import (
    ActionInterval, Component, EndingOf, PhaseState, Phases, _names, components_in_order,
    count, identifier as _name, ordered, schedule,
)


def _value(value):
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return tuple(map(_value, value))
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("nonfinite event value")
    if value is not None and type(value) not in (bool, int, float, str):
        raise ValueError("expected scalar or array event value")
    return value


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class EventSource:
    """A likelihood owner, stop signal, or declared copy of another source."""

    name: str
    port: str | None = None
    kind: str = "observation"
    copy_of: str | None = None
    after: tuple[str, ...] = ()
    targets: tuple[str, ...] = ()

    def __post_init__(self):
        _name(self.name)
        if self.port is not None:
            _name(self.port)
        if self.kind not in ("observation", "stop"):
            raise ValueError("unknown event kind")
        object.__setattr__(self, "targets", _names(self.targets))
        if self.targets and self.kind != "stop":
            raise ValueError("only a stop can name targets")
        if self.copy_of is not None:
            _name(self.copy_of)
            if self.port is not None:
                raise ValueError("a copy cannot own a second likelihood")
        elif self.kind == "observation" and self.port is None:
            raise ValueError("an observation needs a DATA port")
        if not isinstance(self.after, (tuple, list)):
            raise ValueError("expected a sequence of predecessor names")
        object.__setattr__(self, "after", tuple(sorted(_name(name) for name in self.after)))

    def scoped(self, scope):
        return replace(self, name=scope(self.name), port=scope(self.port) if self.port else None,
                       copy_of=scope(self.copy_of) if self.copy_of else None,
                       after=tuple(map(scope, self.after)), targets=tuple(map(scope, self.targets)))

    def document(self):
        data = dict(asdict(self), after=list(self.after))
        if self.targets:
            data["targets"] = list(self.targets)
        else:
            del data["targets"]
        return data


@dataclass(frozen=True)
class ClockSpec:
    """One host interface. Independent sources bind different physical ports."""

    sources: tuple[EventSource, ...] = ()
    action_port: str | None = None
    components: tuple[Component, ...] = ()

    def __post_init__(self):
        if self.action_port is not None:
            _name(self.action_port)
        if not isinstance(self.sources, (tuple, list)) or not all(
            isinstance(source, EventSource) for source in self.sources
        ):
            raise ValueError("invalid clock sources")
        names = {s.name: s for s in self.sources}
        inputs = self._sensor_ports
        if len(names) != len(self.sources) or len(set(inputs)) != len(inputs):
            raise ValueError("conflicting source names or simultaneous DATA writers")
        pending = {}
        for s in self.sources:
            deps = set(s.after)
            if s.copy_of is not None:
                owner = names.get(s.copy_of)
                if owner is None or owner.port is None:
                    raise ValueError("a copy must name an independent evidence source")
                deps.add(owner.name)
            pending[s.name] = deps
        object.__setattr__(self, "sources", ordered(names, pending))
        object.__setattr__(self, "components", components_in_order(self.components, self.sources))
        names = {c.name: c for c in self.components}
        if any(n not in names for source in self.sources for n in source.targets):
            raise ValueError("unknown stop target")
        if any(c.under for c in self.components):
            pending = {n: {c.under} if c.under else set() for n, c in names.items()}
            order = ordered(names, pending)
        else:
            order = self.components
        object.__setattr__(self, "lineage", order)
        if len(set(self.ports)) != len(self.ports):
            raise ValueError("conflicting control or sensor DATA writers")

    @cached_property
    def identity(self):
        return _digest(self.document())

    @cached_property
    def gates(self):
        return tuple((c.name, c.gate) for c in self.lineage if c.gate)

    @cached_property
    def checks(self):
        return frozenset(g.observed for _, g in self.gates if g.observed)

    @cached_property
    def keyed(self):
        return (len(self.gates) > 1 or any(s.targets for s in self.sources)
                or any(c.under or c.option_port or c.start_port or isinstance(c.infer, EndingOf)
                       for c in self.components))

    @property
    def gate(self):
        if len(self.gates) > 1:
            raise ValueError("select one declared decision component")
        return self.gates[0][1] if self.gates else None

    @property
    def parameters(self):
        return tuple(n for c in self.components for n in c.parameters)

    @cached_property
    def control_ports(self):
        """Externally applied inputs, disjoint from observation likelihoods."""
        gates = tuple(p for c in self.lineage for p in (c.option_port, c.start_port) if p)
        return (self.action_port, *gates) if self.action_port else gates

    @property
    def _sensor_ports(self):
        return tuple(s.port for s in self.sources if s.port)

    @property
    def ports(self):
        return self.control_ports + self._sensor_ports

    def scoped(self, scope):
        return replace(self, sources=tuple(s.scoped(scope) for s in self.sources),
                       action_port=scope(self.action_port) if self.action_port else None,
                       components=tuple(c.scoped(scope) for c in self.components))

    def merged(self, other):
        """Join disjoint clock namespaces, preserving each local ending reference."""
        if self.action_port and other.action_port:
            raise ValueError("competing action_port bindings require one physical writer")
        components = []
        if self.components or other.components:
            for clock in (self, other):
                if not clock.components:
                    # A source-only clock consumes its input at every transition.
                    components.extend(Component(s.name, (s.name,)) for s in clock.sources if s.port)
                for c in clock.components:
                    if c.infer == "ending" and len(self.gates) + len(other.gates) > 1:
                        c = replace(c, infer=EndingOf(clock.gates[0][0]))
                    components.append(c)
        return ClockSpec(self.sources + other.sources, self.action_port or other.action_port,
                         tuple(components))

    def document(self):
        data = {"version": 1, "action_port": self.action_port,
                "sources": [s.document() for s in self.sources]}
        if self.components:
            extended = any(c.infer == "ending" or (c.gate and c.gate.observed) for c in self.components)
            version = 4 if self.keyed else 3 if extended else 2
            data.update(version=version, components=[c.document() for c in self.components])
        return data

    @classmethod
    def from_document(cls, data):
        if not isinstance(data, dict) or type(data.get("version")) is not int:
            raise ValueError("invalid clock declaration")
        keys = {"version", "action_port", "sources"}
        if data["version"] in (2, 3, 4):
            keys.add("components")
            if not isinstance(data.get("components"), list) or not data["components"]:
                raise ValueError("invalid component declaration")
        if data["version"] not in (1, 2, 3, 4) or set(data) != keys or not isinstance(data["sources"], list):
            raise ValueError("invalid clock declaration")
        try:
            clock = cls(tuple(EventSource(**s) for s in data["sources"]), data["action_port"],
                        tuple(Component.from_document(c) for c in data.get("components", ())))
            if clock.document()["version"] != data["version"]:
                raise ValueError("clock version differs from declared phases")
            return clock
        except (TypeError, KeyError) as exc:
            raise ValueError("invalid clock source or component") from exc


@dataclass(frozen=True, order=True)
class EventId:
    source: str
    episode: int
    sequence: int

    def __post_init__(self):
        _name(self.source)
        for key in ("episode", "sequence"):
            object.__setattr__(self, key, count(getattr(self, key), key))


@dataclass(frozen=True)
class Event:
    id: EventId
    capture: int
    delivery: int
    value: object
    origin: EventId | None = None

    def __post_init__(self):
        if not isinstance(self.id, EventId) or (
                self.origin is not None and not isinstance(self.origin, EventId)):
            raise ValueError("invalid event identity")
        for key in ("capture", "delivery"):
            object.__setattr__(self, key, count(getattr(self, key), key))
        if self.capture > self.delivery:
            raise ValueError("capture follows delivery")
        object.__setattr__(self, "value", _value(self.value))


@dataclass(frozen=True)
class Execution:
    """The applied option and actual primitive can both differ from the request."""

    applied: object = None
    primitive: object = None
    requested: object = None
    options: tuple[tuple[str, object], ...] = ()

    def __post_init__(self):
        for key in ("requested", "applied", "primitive"):
            object.__setattr__(self, key, _value(getattr(self, key)))
        if not isinstance(self.options, (Mapping, tuple, list)):
            raise ValueError("invalid keyed execution")
        items = self.options.items() if isinstance(self.options, Mapping) else self.options
        actions = {}
        for item in items:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError("expected a component and its applied option")
            name, value = _name(item[0]), _value(item[1])
            if name in actions or value is None:
                raise ValueError("missing or duplicate applied option")
            actions[name] = value
        object.__setattr__(self, "options", tuple(sorted(actions.items())))
        if self.applied is None and len(actions) == 1:
            object.__setattr__(self, "applied", self.options[0][1])
        if (self.applied is None and not actions) or self.primitive is None:
            raise ValueError("unknown execution requires a latent action model")

    def resolve(self, clock):
        actions = dict(self.options)
        if not actions:
            if len(clock.gates) > 1:
                raise ValueError("supply keyed execution options for each gate")
            if clock.gates:
                actions[clock.gates[0][0]] = self.applied
            return actions
        if not actions.keys() <= {c.name for c in clock.components if c.gate or c.renew}:
            raise ValueError("unknown applied option component")
        if any(k not in actions for k, _ in clock.gates):
            raise ValueError("supply keyed execution options for each gate")
        if len(clock.gates) > 1 and self.applied is not None:
            raise ValueError("ambiguous scalar applied option with several gates")
        if len(clock.gates) == 1 and self.applied is not None:
            name, gate = clock.gates[0]
            if gate.index(actions[name]) != gate.index(self.applied):
                raise ValueError("conflicting applied option")
        return actions

    def document(self):
        data = dict(applied=self.applied, primitive=self.primitive, requested=self.requested)
        if self.options:
            data["options"] = self.options
        return data


@dataclass(frozen=True)
class _Receipt:
    id: EventId
    capture: int
    delivery: int
    origin: EventId | None
    payload: str
    command: str


@dataclass(frozen=True)
class Delivery:
    """Staged successor. Publish it only with the successful model update."""

    cursor: TickCursor
    writes: dict
    events: tuple[Event, ...]
    repeated: tuple[EventId, ...]
    elapsed: int
    phases: Phases = Phases()

    @property
    def retry(self):
        return bool(self.repeated) and not self.events


@dataclass(frozen=True)
class TickCursor:
    """Committed world boundary with one high-water receipt per source."""

    tick: int = 0
    episode_tick: int = 0
    episode: int = 0
    receipts: tuple[_Receipt, ...] = ()
    execution: Execution | None = None
    clock_id: str | None = None
    phase: PhaseState = PhaseState()
    # Name, prior, posterior, dtype and normalized log mass or [mean | covariance].
    carries: tuple[tuple[str, str, str, str, tuple], ...] = ()

    def __post_init__(self):
        for key in ("tick", "episode_tick", "episode"):
            object.__setattr__(self, key, count(getattr(self, key), key))
        if self.episode_tick > self.tick:
            raise ValueError("episode tick exceeds lifetime tick")
        if (not isinstance(self.receipts, tuple)
                or any(not isinstance(r, _Receipt) for r in self.receipts)
                or len({r.id.source for r in self.receipts}) != len(self.receipts)):
            raise ValueError("invalid clock receipts")
        if self.execution is not None and not isinstance(self.execution, Execution):
            raise ValueError("invalid execution")
        if self.carries:
            names = set()
            for name, prior, posterior, dtype, values in self.carries:
                if name in names or not all(isinstance(s, str) and s for s in (name, prior, posterior, dtype)):
                    raise ValueError("invalid carry declaration")
                names.add(name)
                if not isinstance(values, tuple) or not values:
                    raise ValueError("invalid boundary belief")

    def reset(self):
        if self.phase.buffered:
            raise ValueError("consume pending input before resetting the clock")
        return TickCursor(self.tick, 0, self.episode + 1, clock_id=self.clock_id,
                          phase=PhaseState(deferred=self.phase.deferred))

    @property
    def remaining(self):
        """Physical transitions left before the next option decision."""
        return self.remaining_for()

    def remaining_for(self, component=None):
        current = self.phase.interval_for(component)
        return current.deadline - self.tick if current and current.end is None else 0

    def can_renew(self, clock, name=None):
        """At the left boundary, an initial decision or an interrupt is always due."""
        if clock is None:
            return True
        candidates = [c for c in clock.components if (c.renew or c.gate) and (name is None or c.name == name)]
        if (name is not None and not candidates) or len(candidates) > 1:
            raise ValueError("select one declared decision component")
        return not candidates or self.episode_tick == 0 or candidates[0].due(self.tick, self.phase)

    def advance(self, elapsed=1):
        elapsed = count(elapsed, "elapsed")
        if elapsed and (self.phase.interval is not None or self.phase.intervals):
            raise ValueError("an applied option requires stage()")
        return replace(self, tick=self.tick + elapsed, episode_tick=self.episode_tick + elapsed)

    def stage(self, clock: ClockSpec, events=(), *, elapsed=1, execution=None) -> Delivery:
        """Validate one simultaneous delivery without mutating state or consuming keys."""
        if not isinstance(clock, ClockSpec):
            raise ValueError("events require a declared clock")
        identity = clock.identity
        if self.clock_id is not None and self.clock_id != identity:
            raise ValueError("cursor belongs to a different clock")
        elapsed = count(elapsed, "elapsed")
        if execution is not None and not isinstance(execution, Execution):
            raise ValueError("invalid execution")
        if clock.action_port and elapsed and execution is None:
            raise ValueError("missing applied primitive")
        if execution is not None and elapsed != 1:
            raise ValueError("one applied primitive requires one transition")
        batch = {}
        for item in events:
            if not isinstance(item, Event) or item.id.episode != self.episode:
                raise ValueError("invalid or expired event episode")
            if item.id.source in batch and _digest(asdict(batch[item.id.source])) != _digest(asdict(item)):
                raise ValueError("conflicting simultaneous writes")
            batch[item.id.source] = item
        history = {r.id.source: r for r in self.receipts}
        command = _digest(execution.document() if execution else None)
        writes, fresh, repeats = {}, [], []
        for source in clock.sources:
            item = batch.pop(source.name, None)
            if source.port:
                writes[source.port] = None
            if item is None:
                continue
            previous = history.get(source.name)
            receipt = _Receipt(item.id, item.capture, item.delivery, item.origin,
                               _digest(item.value), command)
            if previous is not None and previous.id.sequence >= item.id.sequence:
                if previous.id != item.id:
                    raise ValueError("expired or out-of-order sequence")
                if previous != receipt:
                    raise ValueError("conflicting duplicate delivery")
                repeats.append(item.id)
                continue
            if item.delivery != self.tick + elapsed:
                raise ValueError("delivery outside this tick")
            if source.kind == "stop" and (type(item.value) not in (int, bool)
                                          or item.value not in (0, 1)):
                raise ValueError("a stop must be an observed binary event")
            if source.copy_of is not None:
                owner = history.get(source.copy_of)
                if (owner is None or item.origin != owner.id or item.capture != owner.capture
                        or receipt.payload != owner.payload):
                    raise ValueError("unmatched or expired evidence lineage")
            elif item.origin is not None:
                raise ValueError("undeclared evidence coupling")
            elif item.capture != item.delivery:
                raise ValueError("stale reading needs delayed inference")
            history[source.name] = receipt
            fresh.append(item)
            if source.port:
                binary = source.kind == "stop" or source.name in clock.checks
                writes[source.port] = int(item.value) if binary and type(item.value) is bool else item.value
        if batch:
            raise ValueError(f"undeclared event sources {sorted(batch)}")
        if repeats and not fresh:
            return Delivery(self, {}, (), tuple(repeats), 0)
        phases, phase = schedule(clock, self.phase, self.tick + elapsed, elapsed, fresh, writes, execution)
        if clock.action_port and execution is not None:
            writes[clock.action_port] = execution.primitive
        if (not elapsed and not self.episode_tick and not self.phase.commands
                and (clock.keyed or any(c.command for c in clock.components))):
            # Initial readout with no application. The first actual start
            # will bind its option and advance the model exactly once.
            due = set(phases.renew)
            initial = tuple(c.name for c in clock.lineage if c.command or c.name in due)
            phases = replace(phases, renew=initial)
            writes.update(dict.fromkeys(clock.control_ports))
            writes.update({c.start_port: 0 for c in clock.components if c.start_port})
        cursor = replace(self, tick=self.tick + elapsed, episode_tick=self.episode_tick + elapsed,
                         clock_id=identity, phase=phase,
                         receipts=tuple(sorted(history.values(), key=lambda r: r.id)),
                         execution=execution if elapsed else self.execution)
        return Delivery(cursor, writes, tuple(fresh), tuple(repeats), elapsed, phases)

    def checkpoint(self, clock):
        identity = clock.identity
        if self.clock_id not in (None, identity):
            raise ValueError("cursor belongs to a different clock")
        phase = asdict(self.phase)
        data = dict(version=1, clock=identity, tick=self.tick, episode_tick=self.episode_tick,
                    episode=self.episode, receipts=tuple(map(asdict, self.receipts)),
                    execution=self.execution.document() if self.execution else None,
                    clock_id=self.clock_id, phase=phase)
        if self.carries:
            data["carries"] = self.carries
        if clock.keyed or (self.execution and self.execution.options):
            data["version"] = 3
            interval = phase.pop("interval")
            if interval is not None:
                phase["intervals"] = ((clock.gates[0][0], interval),)
        elif self.phase == PhaseState():
            del data["phase"]
        else:
            data["version"] = 2
            del phase["preempted"], phase["intervals"]
            if self.phase.interval is None:
                del phase["interval"]
            elif not clock.gate or not clock.gate.observed:
                del phase["interval"]["checks"]
        return dict(data, sha256=_digest(data))

    @staticmethod
    def _restore_phase(clock, data, version):
        if version == 1:
            return PhaseState()
        carry = dict(data.pop("phase"))
        fields = {"buffered", "commands", "deferred", "interrupted"}
        if version == 3:
            fields.add("preempted")
            intervals = tuple((_name(n), ActionInterval(**record)) for n, record in carry.pop("intervals"))
            if tuple(sorted(dict(intervals))) != tuple(k for k, _ in intervals):
                raise ValueError("invalid or duplicate gate intervals")
            interval = None
            if intervals and not clock.keyed:
                if len(intervals) != 1 or not clock.gates or intervals[0][0] != clock.gates[0][0]:
                    raise ValueError("unknown gate interval")
                interval, intervals = intervals[0][1], ()
        else:
            record = carry.pop("interval", None)
            interval = ActionInterval(**record) if record is not None else None
            intervals = ()
        if set(carry) != fields:
            raise ValueError("invalid phase fields")
        phase = PhaseState(interval=interval, intervals=intervals,
                           **{name: _value(value) for name, value in carry.items()})
        phase.validate(clock.components)
        return phase

    def _check_intervals(self, clock):
        actions = self.execution.resolve(clock) if self.execution else {}
        previous = {r.id.source: r for r in self.receipts}
        intervals = dict(self.phase.intervals)
        if self.phase.interval:
            if not clock.gates or clock.keyed:
                raise ValueError("inconsistent applied interval")
            intervals[clock.gates[0][0]] = self.phase.interval
        gates = dict(clock.gates) if self.episode_tick else {}
        if intervals.keys() != gates.keys():
            raise ValueError("missing or unexpected applied interval")
        cuts = set(self.phase.preempted)
        if any(c.under in cuts and c.name not in cuts for c in clock.components):
            raise ValueError("incomplete subtree preemption")
        for name, gate in gates.items():
            interval = intervals[name]
            if (name not in actions
                    or (name in cuts and interval.end is None)
                    or (clock.keyed and interval.disposition == "interrupted" and name not in cuts)
                    or not self.tick - self.episode_tick <= interval.start < self.tick
                    or gate.begin(actions[name], interval.start)
                    != replace(interval, end=None, disposition=None, checks=0)
                    or interval.checks > self.tick - interval.start
                    or (interval.checks and not gate.observed)
                    or (interval.deadline <= self.tick if interval.end is None else interval.end != self.tick)):
                raise ValueError("inconsistent applied interval")
            if gate.observed:
                last = previous.get(gate.observed)
                checked = last is not None and last.capture > interval.start
                success = checked and last.payload in (_digest(True), _digest(1))
                if (success != (interval.disposition == "completed")
                        or (success and last.capture != self.tick)
                        or (checked and last.payload != _digest(None) and not interval.checks)
                        or (interval.checks and (not checked or interval.checks > last.capture - interval.start))):
                    raise ValueError("inconsistent observed ending")

    @classmethod
    def restore(cls, clock, checkpoint):
        """Check model identity, watermarks and counts before publishing a restart."""
        try:
            data = dict(checkpoint)
            checksum = data.pop("sha256")
            if (_digest(data) != checksum or data.pop("clock") != clock.identity
                    or type(data["version"]) is not int or data["version"] not in (1, 2, 3)):
                raise ValueError("clock checkpoint identity or digest mismatch")
            version = data.pop("version")
            phase = cls._restore_phase(clock, data, version)
            carries = _value(data.pop("carries", ()))
            if set(data) != {"tick", "episode_tick", "episode", "execution", "receipts", "clock_id"}:
                raise ValueError("invalid clock checkpoint fields")
            if data["clock_id"] not in (None, clock.identity) or (
                    data["clock_id"] is None and data["receipts"]):
                raise ValueError("incompatible clock identity")
            sources = {s.name: s for s in clock.sources}
            receipts = []
            if not isinstance(data["receipts"], (list, tuple)):
                raise ValueError("invalid clock checkpoint receipts")
            for row in data.pop("receipts"):
                receipt = _Receipt(**{**row, "id": EventId(**row["id"]),
                                      "origin": EventId(**row["origin"]) if row["origin"] is not None else None})
                source = sources.pop(receipt.id.source)
                if (receipt.id.episode != data["episode"]
                        or not data["tick"] - data["episode_tick"] <= count(receipt.capture)
                        <= count(receipt.delivery) <= data["tick"]
                        or (receipt.origin.source if receipt.origin else None) != source.copy_of
                        or (receipt.origin and receipt.origin.episode != data["episode"])
                        or (receipt.origin is None and receipt.capture != receipt.delivery)
                        or any(len(h) != 64 or len(bytes.fromhex(h)) != 32
                               for h in (receipt.payload, receipt.command))):
                    raise ValueError("invalid clock checkpoint receipt")
                receipts.append(receipt)
            execution = data.pop("execution")
            cursor = cls(**data, phase=phase, receipts=tuple(receipts), carries=carries,
                         execution=Execution(**execution) if execution is not None else None)
            cursor._check_intervals(clock)
            if (clock.keyed or version == 3 or (cursor.execution and cursor.execution.options)) and (
                    cursor.checkpoint(clock)["sha256"] != checksum):
                raise ValueError("inconsistent clock checkpoint version or fields")
            return cursor
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("invalid clock checkpoint") from exc
