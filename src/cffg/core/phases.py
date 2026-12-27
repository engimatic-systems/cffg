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
    result = []
    if any(not deps <= names.keys() for deps in pending.values()):
        raise ValueError("unknown predecessor in clock")
    while pending:
        ready = sorted(name for name, deps in pending.items() if not deps & pending.keys())
        if not ready:
            raise ValueError("same-tick causal cycle")
        for name in ready:
            result.append(names[name])
            del pending[name]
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
        options = []
        for pair in self.durations:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError("expected (action, duration)")
            name, duration = identifier(pair[0]), count(pair[1], "duration")
            if not duration or any(key == name for key, _ in options):
                raise ValueError("each action needs one positive duration")
            options.append((name, duration))
        object.__setattr__(self, "durations", tuple(options))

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

    def advance(self, interval, tick, elapsed, execution, interrupted, check=None):
        """Resolve the applied option before admitting a single transition."""
        if check is not None and (not elapsed or not self.observed
                                  or type(check) not in (int, bool) or check not in (0, 1)):
            raise ValueError("a binary check requires one applied transition")
        if elapsed:
            if elapsed != 1 or execution is None:
                raise ValueError("one applied execution is required per option tick")
            if interval is None or interval.end is not None:
                interval = self.begin(execution.applied, tick - 1)
            elif self.index(execution.applied) != self.index(interval.action):
                raise ValueError("changed option during a hold requires an explicit interruption")
        if interval is None or interval.end is not None:
            return interval, None
        if tick > interval.deadline:
            raise ValueError("missed an option boundary")
        if check is not None:
            interval = replace(interval, checks=interval.checks + 1)
        if check or interrupted or tick == interval.deadline:
            outcome = "completed" if check else "interrupted" if interrupted else "expired"
            closed = replace(interval, end=tick, disposition=outcome)
            return closed, closed
        return interval, None

    def forecast(self, actions, horizon, *, cursor=None):
        """Yield option indices for exactly horizon transitions. Crop the final hold."""
        remaining = count(horizon, "physical horizon")
        offset = cursor.tick if cursor is not None else 0
        count(offset + remaining, "forecast deadline")
        if cursor is not None and cursor.remaining:
            interval = cursor.phase.interval
            if self.begin(interval.action, interval.start).deadline != interval.deadline:
                raise ValueError("incompatible forecast gate")
            span = min(remaining, cursor.remaining)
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
class Component:
    """Host phases of a named model component. A command reads a categorical edge."""

    name: str
    sources: tuple[str, ...] = ()
    mode: str = "consumed"
    sense: Rate = Rate()
    infer: Rate | Literal["ending"] = Rate()
    outputs: tuple[str, ...] = ()
    renew: Rate | None = None
    command: str | None = None
    learn: Rate | None = None
    parameters: tuple[str, ...] = ()
    after: tuple[str, ...] = ()
    gate: TerminationGate | None = None

    def __post_init__(self):
        identifier(self.name)
        for key in ("sources", "outputs", "parameters", "after"):
            object.__setattr__(self, key, _names(getattr(self, key)))
        if self.mode not in ("held", "consumed", "absent"):
            raise ValueError("unknown input disposition")
        if not isinstance(self.sense, Rate) or not (isinstance(self.infer, Rate) or self.infer == "ending"):
            raise ValueError("invalid sense or inference rate")
        if self.infer == "ending" and self.sources:
            raise ValueError("ending inference requires a source-free component")
        if any(r is not None and not isinstance(r, Rate) for r in (self.renew, self.learn)):
            raise ValueError("invalid renewal or learning rate")
        if self.gate is not None and (not isinstance(self.gate, TerminationGate) or self.renew):
            raise ValueError("a termination gate owns its renewal schedule")
        if self.command is not None:
            identifier(self.command)
            if self.renew is None and self.gate is None:
                raise ValueError("a command needs a renewal rate or a termination gate")
        if bool(self.parameters) != (self.learn is not None):
            raise ValueError("a learning phase names its parameters")

    def due(self, tick, phase):
        if self.gate:
            return phase.interval is None or phase.interval.end is not None
        return bool(self.renew and (phase.interrupted or self.renew.due(tick)))

    def check_filter(self):
        """Advancing latent dynamics cannot reapply a historical sensor clamp."""
        if self.sources and (self.mode == "held" or self.sense.period % self.infer.period
                             or not self.infer.due(self.sense.offset)):
            raise ValueError("a rolling sensor requires immediate single-use feedback")

    def scoped(self, scope):
        return replace(self, outputs=tuple(map(scope, self.outputs)),
                       command=scope(self.command) if self.command else None,
                       parameters=tuple(map(scope, self.parameters)))

    def document(self):
        fields = asdict(self)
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
            if fields.get(key) is not None and (key != "infer" or fields[key] != "ending"):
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
    if sum(c.gate is not None for c in components) > 1:
        raise ValueError("one applied option can drive only one termination gate")
    gate = next((c.gate for c in components if c.gate), None)
    if gate is None and any(c.infer == "ending" for c in components):
        raise ValueError("ending inference requires a termination gate")
    if gate and gate.observed:
        source = next((s for s in sources if s.name == gate.observed), None)
        if not source or source.kind != "observation" or not source.port:
            raise ValueError("observed completion requires an independent observation DATA owner")
        if any(c.mode == "held" and gate.observed in c.sources for c in components):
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


@dataclass(frozen=True)
class PhaseState:
    """One bounded input slot per source and one command per controlled output."""

    buffered: tuple[tuple[str, object], ...] = ()
    commands: tuple[tuple[str, int], ...] = ()
    deferred: tuple[tuple[str, str], ...] = ()
    interrupted: bool = False
    interval: ActionInterval | None = None

    def validate(self, components):
        for entries, keys in (
            (self.buffered, {s for c in components for s in c.sources}),
            (self.commands, {c.command for c in components if c.command}),
            (self.deferred, {p for c in components for p in c.parameters}),
        ):
            if len(dict(entries)) != len(entries) or not dict(entries).keys() <= keys:
                raise ValueError("invalid component carry")
        if type(self.interrupted) is not bool:
            raise ValueError("invalid interrupt flag")
        for _, command in self.commands:
            count(command, "command")
        if any(not isinstance(record, str) for _, record in self.deferred):
            raise ValueError("invalid deferred learning record")


def schedule(clock, previous, tick, elapsed, fresh, writes, execution):
    """Route a validated packet set. Omitted bindings preserve the engine's DATA."""
    sources = {s.name: s for s in clock.sources}
    incoming = {e.id.source: e for e in fresh}
    # A delayed copy is a receipt for an earlier action, never a new interrupt.
    stops = {name for name, e in incoming.items()
             if sources[name].kind == "stop" and e.capture == tick}
    stop = any(incoming[name].value for name in stops)
    immediate = {sources[name].copy_of or name for name in stops}
    sense, infer, renew, learn, observed = [], [], [], [], []
    buffered, commands = dict(previous.buffered), dict(previous.commands)
    interval, ending = previous.interval, None
    if clock.gate:
        check = incoming.get(clock.gate.observed)
        if check is not None:
            if not elapsed:
                raise ValueError("a gate report requires one applied transition")
            immediate.add(check.id.source)
        interval, ending = clock.gate.advance(interval, tick, elapsed, execution, stop,
                                               None if check is None else check.value)
    boundary = replace(previous, interval=interval, interrupted=stop)
    for c in clock.components:
        arrivals = incoming.keys() & set(c.sources)
        forced = bool(arrivals & immediate)
        reading = c.sense.due(tick) if elapsed else bool(arrivals)
        if c.infer == "ending":
            solving = ending is not None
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
        renew_now = ending is not None if c.gate else (elapsed or stop) and c.due(tick, boundary)
        if renew_now:
            renew.append(c.name)
        elif c.gate and c.command and interval and interval.end is None:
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
                if elapsed and clock.gate and name == clock.gate.observed:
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
    phases = Phases(tuple(sense), tuple(infer), tuple(renew), tuple(learn),
                    tuple(observed), stop, ending)
    state = replace(boundary, buffered=tuple(sorted(buffered.items())),
                    commands=tuple(sorted(commands.items())),
                    interrupted=stop or (previous.interrupted and not elapsed))
    return phases, state
