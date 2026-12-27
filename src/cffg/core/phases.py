"""Integer cadence and causal order, independent of numerical sweep order."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from operator import index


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
class Component:
    """Host phases of a named model component. A command reads a categorical edge."""

    name: str
    sources: tuple[str, ...] = ()
    mode: str = "consumed"
    sense: Rate = Rate()
    infer: Rate = Rate()
    outputs: tuple[str, ...] = ()
    renew: Rate | None = None
    command: str | None = None
    learn: Rate | None = None
    parameters: tuple[str, ...] = ()
    after: tuple[str, ...] = ()

    def __post_init__(self):
        identifier(self.name)
        for key in ("sources", "outputs", "parameters", "after"):
            object.__setattr__(self, key, _names(getattr(self, key)))
        if self.mode not in ("held", "consumed", "absent"):
            raise ValueError("unknown input disposition")
        if not isinstance(self.sense, Rate) or not isinstance(self.infer, Rate):
            raise ValueError("invalid sense or inference rate")
        if any(r is not None and not isinstance(r, Rate) for r in (self.renew, self.learn)):
            raise ValueError("invalid renewal or learning rate")
        if self.command is not None:
            identifier(self.command)
            if self.renew is None:
                raise ValueError("a command needs a renewal rate")
        if bool(self.parameters) != (self.learn is not None):
            raise ValueError("a learning phase names its parameters")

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
        return {key: list(value) if isinstance(value, tuple) else value
                for key, value in asdict(self).items()}

    @classmethod
    def from_document(cls, data):
        fields = dict(data)
        for key in ("sense", "infer", "renew", "learn"):
            if fields.get(key) is not None:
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


@dataclass(frozen=True)
class PhaseState:
    """One bounded input slot per source and one command per controlled output."""

    buffered: tuple[tuple[str, object], ...] = ()
    commands: tuple[tuple[str, int], ...] = ()
    deferred: tuple[tuple[str, str], ...] = ()
    interrupted: bool = False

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


def schedule(clock, previous, tick, elapsed, fresh, writes):
    """Route a validated packet set. Omitted bindings preserve the engine's DATA."""
    sources = {s.name: s for s in clock.sources}
    incoming = {e.id.source: e for e in fresh}
    stop = any(sources[name].kind == "stop" and bool(e.value) for name, e in incoming.items())
    sense, infer, renew, learn, observed = [], [], [], [], []
    buffered = dict(previous.buffered)
    for c in clock.components:
        arrivals = incoming.keys() & set(c.sources)
        forced = any(sources[s].kind == "stop" for s in arrivals)
        reading = c.sense.due(tick) if elapsed else bool(arrivals)
        solving = c.infer.due(tick) if elapsed else bool(arrivals)
        if forced:
            reading = solving = True
        if arrivals and not reading:
            raise ValueError(f"off-phase sensor delivery for {c.name!r}")
        if reading:
            sense.append(c.name)
        if solving:
            infer.append(c.name)
        if c.renew and (stop or (elapsed and c.renew.due(tick))):
            renew.append(c.name)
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
                    tuple(observed), stop)
    state = replace(previous, buffered=tuple(sorted(buffered.items())),
                    interrupted=stop or (previous.interrupted and not elapsed))
    return phases, state
