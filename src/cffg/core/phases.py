"""Integer cadence and causal order, independent of numerical sweep order."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from operator import index
from typing import Literal


def count(value, label="tick"):
    """A portable nonnegative signed 64-bit count, excluding booleans."""
    if isinstance(value, bool) or getattr(getattr(value, "dtype", None), "kind", None) == "b":
        raise ValueError(f"invalid {label}")
    try:
        value = index(value)
    except TypeError as exc:
        raise ValueError(f"invalid {label}") from exc
    if not 0 <= value < 2**63:
        raise ValueError(f"invalid {label}")
    return value


def identifier(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected a nonempty clock identifier")
    return value


def _names(values):
    if not isinstance(values, (tuple, list)):
        raise ValueError("expected a sequence of names")
    result = tuple(sorted(identifier(n) for n in values))
    if len(set(result)) != len(result):
        raise ValueError("duplicate component field")
    return result


def ordered(names, pending):
    """Canonical topological order. A tie has no effect on the simultaneous solve."""
    result, dependents = [], {name: [] for name in names}
    ready = []
    for name, deps in pending.items():
        if not deps:
            ready.append(name)
        for parent in deps:
            if parent not in names:
                raise ValueError(f"unknown predecessor {parent!r} in clock")
            dependents[parent].append(name)
    while ready:
        level, ready = sorted(ready), []
        for name in level:
            result.append(names[name])
            for child in dependents[name]:
                pending[child].remove(name)
                if not pending[child]:
                    ready.append(child)
    if len(result) != len(names):
        raise ValueError("same-tick causal cycle")
    return tuple(result)


@dataclass(frozen=True)
class Rate:
    """Fire at boundaries offset + k * period, without enumerating a joint cycle."""

    period: int = 1
    offset: int = 0

    def __post_init__(self):
        for key in ("period", "offset"):
            object.__setattr__(self, key, count(getattr(self, key), key))
        if self.offset >= self.period:
            raise ValueError("a rate requires 0 <= offset < period")

    def due(self, tick):
        return count(tick) % self.period == self.offset


@dataclass(frozen=True)
class ActionInterval:
    """The last applied option on [start, deadline), possibly ended early."""

    action: str
    start: int
    deadline: int
    end: int | None = None
    disposition: str | None = None
    checks: int = 0

    @property
    def censored(self):
        """A closed attempt without an observed completion."""
        return self.end is not None and self.disposition != "completed"

    def __post_init__(self):
        identifier(self.action)
        if count(self.deadline) <= count(self.start):
            raise ValueError("deadline must follow the action start")
        if self.end is None:
            if self.disposition is not None:
                raise ValueError("open interval has an ending")
        elif (not self.start < count(self.end) <= self.deadline
              or self.disposition not in ("expired", "interrupted", "completed")
              or (self.disposition == "expired" and self.end != self.deadline)):
            raise ValueError("invalid interval ending")
        if (count(self.checks, "checks") > (self.end or self.deadline) - self.start
                or (self.disposition == "completed" and not self.checks)):
            raise ValueError("invalid number of observed checks")


@dataclass(frozen=True)
class TerminationGate:
    """A binary renewal gate indexed by applied option name or categorical position."""

    durations: tuple[tuple[str, int], ...]
    observed: str | None = None

    def __post_init__(self):
        if self.observed is not None:
            identifier(self.observed)
        if not isinstance(self.durations, (tuple, list)) or not self.durations:
            raise ValueError("declare at least one named option")
        options = {}
        for pair in self.durations:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError("expected (action, duration)")
            name, duration = identifier(pair[0]), count(pair[1], "duration")
            if not duration or name in options:
                raise ValueError("each action needs one positive duration")
            options[name] = duration
        object.__setattr__(self, "durations", tuple(options.items()))

    def index(self, action):
        if isinstance(action, str):
            for i, (name, _) in enumerate(self.durations):
                if name == action:
                    return i
        else:
            i = count(action, "applied option")
            if i < len(self.durations):
                return i
        raise ValueError(f"unknown applied option {action!r}")

    def begin(self, action, tick):
        name, duration = self.durations[self.index(action)]
        start = count(tick)
        return ActionInterval(name, start, count(start + duration, "deadline"))

    def prepare(self, interval, tick, elapsed, action, check):
        """Validate every active hold before resolving any preemption."""
        if interval and interval.end is None and interval.deadline <= tick - elapsed:
            raise ValueError("missed an option boundary")
        if check is not None and (not elapsed or not self.observed
                                  or type(check) not in (int, bool) or check not in (0, 1)):
            raise ValueError("a binary check requires one applied transition")
        if elapsed:
            if elapsed != 1 or action is None:
                raise ValueError("one applied execution is required per option tick")
            if interval is None or interval.end is not None:
                interval = self.begin(action, tick - 1)
            elif self.index(action) != self.index(interval.action):
                raise ValueError("changed option during a hold requires an explicit interruption")
        return interval

    def settle(self, interval, tick, interrupted, check):
        if interval is None or interval.end is not None:
            return interval, None
        if check is not None:
            interval = replace(interval, checks=interval.checks + 1)
        if check or interrupted or tick == interval.deadline:
            outcome = "completed" if check else "interrupted" if interrupted else "expired"
            closed = replace(interval, end=tick, disposition=outcome)
            return closed, closed
        return interval, None

    def advance(self, interval, tick, elapsed, execution, interrupted, check=None):
        action = execution.applied if execution is not None else None
        interval = self.prepare(interval, tick, elapsed, action, check)
        return self.settle(interval, tick, interrupted, check)

    def forecast(self, actions, horizon, *, cursor=None, component=None):
        """Yield option indices for exactly horizon transitions. Crop the final hold."""
        remaining = count(horizon, "physical horizon")
        offset = cursor.tick if cursor is not None else 0
        count(offset + remaining, "forecast deadline")
        held = cursor.remaining_for(component) if cursor is not None else 0
        if held:
            interval = cursor.phase.interval_for(component)
            if self.begin(interval.action, interval.start).deadline != interval.deadline:
                raise ValueError("incompatible forecast gate")
            span = min(remaining, held)
            i = self.index(interval.action)
            for _ in range(span):
                yield i
            remaining -= span
        proposed = iter(actions)
        while remaining:
            try:
                action = next(proposed)
            except StopIteration as exc:
                raise ValueError("actions do not cover the physical horizon") from exc
            i = self.index(action)
            span = min(remaining, self.durations[i][1])
            for _ in range(span):
                yield i
            remaining -= span


@dataclass(frozen=True)
class EndingOf:
    """Infer at the closure of this named gate, without consuming another reading."""

    child: str

    def __post_init__(self):
        identifier(self.child)


@dataclass(frozen=True)
class Component:
    """Host phases of a named model component. A command reads a categorical edge."""

    name: str
    sources: tuple[str, ...] = ()
    mode: str = "consumed"
    sense: Rate = Rate()
    infer: Rate | EndingOf | Literal["ending"] = Rate()
    outputs: tuple[str, ...] = ()
    renew: Rate | None = None
    command: str | None = None
    learn: Rate | None = None
    parameters: tuple[str, ...] = ()
    after: tuple[str, ...] = ()
    gate: TerminationGate | None = None
    under: str | None = None
    option_port: str | None = None
    start_port: str | None = None

    def __post_init__(self):
        identifier(self.name)
        if self.under is not None:
            identifier(self.under)
        for key in ("sources", "outputs", "parameters", "after"):
            object.__setattr__(self, key, _names(getattr(self, key)))
        if self.mode not in ("held", "consumed", "absent"):
            raise ValueError("unknown input disposition")
        if not isinstance(self.sense, Rate) or not (isinstance(self.infer, (Rate, EndingOf)) or self.infer == "ending"):
            raise ValueError("invalid sense or inference rate")
        if not isinstance(self.infer, Rate) and self.sources:
            raise ValueError("ending inference requires a source-free component")
        if any(r is not None and not isinstance(r, Rate) for r in (self.renew, self.learn)):
            raise ValueError("invalid renewal or learning rate")
        if self.gate is not None and (not isinstance(self.gate, TerminationGate) or self.renew):
            raise ValueError("a termination gate owns its renewal schedule")
        for port in (self.option_port, self.start_port):
            if port is not None:
                identifier(port)
                if self.gate is None:
                    raise ValueError("an applied option or start port needs a termination gate")
        if self.command is not None:
            identifier(self.command)
            if self.renew is None and self.gate is None:
                raise ValueError("a command needs a renewal rate or a termination gate")
        if bool(self.parameters) != (self.learn is not None):
            raise ValueError("a learning phase names its parameters")

    def due(self, tick, phase):
        if self.gate:
            current = phase.interval_for(self.name)
            return current is None or current.end is not None
        stopped = self.name in phase.preempted if phase.preempted else phase.interrupted
        return bool(self.renew and (stopped or self.renew.due(tick)))

    def check_filter(self):
        """Advancing latent dynamics cannot reapply a historical sensor clamp."""
        if self.sources and (self.mode == "held" or self.sense.period % self.infer.period
                             or not self.infer.due(self.sense.offset)):
            raise ValueError("a rolling sensor requires immediate single-use feedback")

    def scoped(self, scope):
        gate = self.gate
        if gate and gate.observed:
            gate = replace(gate, observed=scope(gate.observed))
        infer = EndingOf(scope(self.infer.child)) if isinstance(self.infer, EndingOf) else self.infer
        return replace(self, name=scope(self.name), sources=tuple(map(scope, self.sources)),
                       after=tuple(map(scope, self.after)), under=scope(self.under) if self.under else None,
                       option_port=scope(self.option_port) if self.option_port else None,
                       start_port=scope(self.start_port) if self.start_port else None,
                       gate=gate, infer=infer, outputs=tuple(map(scope, self.outputs)),
                       command=scope(self.command) if self.command else None,
                       parameters=tuple(map(scope, self.parameters)))

    def document(self):
        fields = asdict(self)
        for name in ("under", "option_port", "start_port"):
            if getattr(self, name) is None:
                del fields[name]
        if self.gate is None:
            del fields["gate"]
        else:
            fields["gate"] = {"durations": [list(pair) for pair in self.gate.durations]}
            if self.gate.observed is not None:
                fields["gate"]["observed"] = self.gate.observed
        return {key: list(value) if isinstance(value, tuple) else value for key, value in fields.items()}

    @classmethod
    def from_document(cls, data):
        fields = dict(data)
        if "gate" in fields:
            fields["gate"] = TerminationGate(**fields["gate"])
        for key in ("sense", "infer", "renew", "learn"):
            if key == "infer" and isinstance(fields.get(key), dict) and "child" in fields[key]:
                fields[key] = EndingOf(**fields[key])
            elif fields.get(key) is not None and (key != "infer" or fields[key] != "ending"):
                fields[key] = Rate(**fields[key])
        return cls(**fields)


def components_in_order(components, sources):
    if not isinstance(components, (tuple, list)) or any(not isinstance(c, Component) for c in components):
        raise ValueError("invalid clock components")
    if not components:
        return ()
    names = {c.name: c for c in components}
    if len(names) != len(components):
        raise ValueError("duplicate component name")
    inputs = [n for c in components for n in c.sources]
    if set(inputs) != {s.name for s in sources if s.port} or len(set(inputs)) != len(inputs):
        raise ValueError("each physical event source needs one component owner")
    gates = {c.name: c.gate for c in components if c.gate}
    owners = {s: c for c in components for s in c.sources}
    events = {s.name: s for s in sources}
    for c in components:
        if c.infer == "ending" and len(gates) != 1:
            raise ValueError("ending inference requires a termination gate and is ambiguous with several")
        if isinstance(c.infer, EndingOf) and c.infer.child not in gates:
            raise ValueError(f"unknown ending gate {c.infer.child!r}")
        if c.gate and c.gate.observed:
            source = events.get(c.gate.observed)
            if not source or source.kind != "observation" or not source.port:
                raise ValueError("observed completion requires an independent observation DATA owner")
            if owners[source.name].mode == "held":
                raise ValueError("observed completion cannot reuse a held reading")
    commands = [c.command for c in components if c.command]
    parameters = [n for c in components for n in c.parameters]
    if len(set(commands)) != len(commands) or len(set(parameters)) != len(parameters):
        raise ValueError("conflicting component command or parameter writers")
    return ordered(names, {n: set(c.after) for n, c in names.items()})


@dataclass(frozen=True)
class Phases:
    """Due work and actual input ownership at one committed boundary."""

    sense: tuple[str, ...] = ()
    infer: tuple[str, ...] = ()
    renew: tuple[str, ...] = ()
    learn: tuple[str, ...] = ()
    observed: tuple[str, ...] = ()
    interrupted: bool = False
    ending: ActionInterval | None = None
    endings: tuple[tuple[str, ActionInterval], ...] = ()
    preempted: tuple[str, ...] = ()


@dataclass(frozen=True)
class PhaseState:
    """One bounded input slot per source and one command per controlled output."""

    buffered: tuple[tuple[str, object], ...] = ()
    commands: tuple[tuple[str, int], ...] = ()
    deferred: tuple[tuple[str, str], ...] = ()
    interrupted: bool = False
    interval: ActionInterval | None = None
    intervals: tuple[tuple[str, ActionInterval], ...] = ()
    preempted: tuple[str, ...] = ()

    def interval_for(self, name=None):
        """Single-gate syntax remains unambiguous until two gates are active."""
        if name is not None:
            return dict(self.intervals).get(name) if self.intervals else self.interval
        if len(self.intervals) > 1:
            raise ValueError("select one declared decision component")
        return self.intervals[0][1] if self.intervals else self.interval

    def validate(self, components):
        for entries, keys in (
            (self.buffered, {s for c in components for s in c.sources}),
            (self.commands, {c.command for c in components if c.command}),
            (self.deferred, {p for c in components for p in c.parameters}),
        ):
            if len(dict(entries)) != len(entries) or not dict(entries).keys() <= keys:
                raise ValueError("invalid component carry")
        if (_names(self.preempted) != self.preempted
                or not set(self.preempted) <= {c.name for c in components}):
            raise ValueError("invalid preemption targets")
        if type(self.interrupted) is not bool:
            raise ValueError("invalid interrupt flag")
        for _, command in self.commands:
            count(command, "command")
        if any(not isinstance(record, str) for _, record in self.deferred):
            raise ValueError("invalid deferred learning record")


def _settle(clock, previous, tick, elapsed, incoming, execution, stops):
    """Freeze applications, propagate cuts downward, settle once from the leaves."""
    intervals = dict(previous.intervals)
    if previous.interval is not None:
        intervals[clock.gates[0][0]] = previous.interval
    actions = execution.resolve(clock) if execution is not None else {}
    checks, due, cuts, cascade = {}, [], set(), set()
    targets = {name for stop in stops for name in stop.targets}
    global_stop = any(not stop.targets for stop in stops)
    for c in clock.lineage:
        name = c.name
        cut = global_stop or name in targets or c.under in cascade
        if cut:
            cuts.add(name)
        if c.gate:
            event = incoming.get(c.gate.observed)
            if event is not None and not elapsed:
                raise ValueError("a gate report requires one applied transition")
            check = checks[name] = event.value if event else None
            interval = c.gate.prepare(intervals.get(name), tick, elapsed, actions.get(name), check)
            if interval is not None:
                intervals[name] = interval
            closing = (interval is not None and interval.end is None
                       and (cut or check or tick == interval.deadline))
        else:
            closing = c.renew and (cut or (elapsed and c.renew.due(tick)))
        if closing:
            due.append(name)
        if closing or cut:
            cascade.add(name)

    endings = {}
    for c in reversed(clock.lineage):
        if c.gate and c.name in intervals:
            intervals[c.name], end = c.gate.settle(
                intervals[c.name], tick, c.name in cuts, checks[c.name]
            )
            if end:
                endings[c.name] = end
    return intervals, endings, tuple(due), cuts


def schedule(clock, previous, tick, elapsed, fresh, writes, execution):
    """Route a validated packet set. Omitted bindings preserve the engine's DATA."""
    sources = {s.name: s for s in clock.sources}
    incoming = {e.id.source: e for e in fresh}
    # A delayed copy is a receipt for an earlier action, never a new interrupt.
    stops = {name for name, e in incoming.items()
             if sources[name].kind == "stop" and e.capture == tick}
    active = [sources[name] for name in stops if incoming[name].value]
    immediate = {sources[name].copy_of or name for name in stops} | clock.checks
    sense, infer, learn, observed = [], [], [], []
    buffered, commands = dict(previous.buffered), dict(previous.commands)
    intervals, endings, renew, cuts = _settle(clock, previous, tick, elapsed, incoming, execution, active)
    renewing = set(renew)
    for c in clock.components:
        arrivals = incoming.keys() & set(c.sources)
        forced = bool(arrivals & immediate)
        reading = c.sense.due(tick) if elapsed else bool(arrivals)
        if isinstance(c.infer, EndingOf):
            solving = c.infer.child in endings
        elif c.infer == "ending":
            solving = bool(endings)
        else:
            solving = c.infer.due(tick) if elapsed else bool(arrivals)
        if forced:
            reading = solving = True
        if arrivals and not reading:
            raise ValueError(f"off-phase sensor delivery for {c.name!r}")
        if reading:
            sense.append(c.name)
        if solving:
            infer.append(c.name)
        if c.gate and elapsed:
            # These inputs are known on the left, before any current report.
            # Even an interrupted interval owns the transition it just took.
            if c.option_port:
                writes[c.option_port] = c.gate.index(intervals[c.name].action)
            if c.start_port:
                writes[c.start_port] = int(intervals[c.name].start == tick - 1)
        if c.gate and c.command and c.name not in renewing:
            interval = intervals.get(c.name)
            if interval and interval.end is None:
                commands[c.command] = c.gate.index(interval.action)
        if c.learn and c.learn.due(tick) and (elapsed or fresh):
            learn.append(c.name)
        for name in c.sources:
            port = sources[name].port
            value = writes.pop(port)
            if name in arrivals:
                if name in buffered:
                    raise ValueError("unconsumed observation would be overwritten")
                if not solving and c.mode == "absent":
                    raise ValueError("absent input cannot be buffered")
                buffered[name] = value
            if not solving:
                # An absent check is never a new clamp, even if another
                # component solves the graph while this owner is off phase.
                if elapsed and name in clock.checks:
                    writes[port] = None
                continue
            if name in buffered:
                writes[port] = buffered.pop(name)
                if writes[port] is not None:
                    observed.append(name)
            elif c.mode != "held" and elapsed:
                writes[port] = None
    if not clock.components:
        if not elapsed:
            for s in clock.sources:
                if s.port and s.name not in incoming:
                    writes.pop(s.port)
        observed = [s.name for s in clock.sources if s.port and writes.get(s.port) is not None]
    phases = Phases(tuple(sense), tuple(infer), renew, tuple(learn),
                    tuple(observed), bool(active),
                    next(iter(endings.values()), None) if len(clock.gates) <= 1 else None,
                    tuple(endings.items()), tuple(sorted(cuts)))
    if not elapsed:
        cuts.update(previous.preempted)
    state = replace(previous, buffered=tuple(sorted(buffered.items())),
                    commands=tuple(sorted(commands.items())),
                    interrupted=bool(active) or (previous.interrupted and not elapsed),
                    preempted=tuple(sorted(cuts)) if clock.keyed else (),
                    intervals=tuple(sorted(intervals.items())) if clock.keyed else (),
                    interval=None if clock.keyed else next(iter(intervals.values()), None))
    return phases, state
