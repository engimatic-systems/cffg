"""Step windows and progress inferred from committed observations."""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from fractions import Fraction
from hashlib import sha256
from operator import index

import numpy as np

from cffg.core.clock import TickCursor


def _positive(value, field):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{field} must be a positive integer")
    try:
        value = index(value)
    except TypeError as exc:
        raise ValueError(f"{field} must be a positive integer") from exc
    if value < 1:
        raise ValueError(f"{field} must be a positive integer")
    return value


@dataclass(frozen=True, slots=True)
class Window:
    length: int | None = None

    def __post_init__(self):
        if self.length is not None:
            object.__setattr__(self, "length", _positive(self.length, "window length"))


def episode():
    """Follow committed ticks up to the next episode boundary."""
    return Window()


def next_steps(n):
    """Start a fixed window at activation and close on the nth committed tick."""
    return Window(_positive(n, "window length"))


@dataclass(frozen=True, slots=True)
class TimedGoal:
    rule: object
    method: str
    over: Window
    step: int | None = None
    count: object = None

    def __post_init__(self):
        if not isinstance(self.over, Window):
            raise ValueError("over must be an episode() or next_steps(n) window")
        if self.step is not None:
            k = _positive(self.step, "step")
            if self.over.length is not None and k > self.over.length:
                raise ValueError("step falls outside this window")
            object.__setattr__(self, "step", k)
        if self.method in ("always", "eventually", "enter_and_hold"):
            if self.rule.region is None or self.rule.truth_scores is None:
                raise ValueError(
                    f"{self.method} requires a region with two fixed truth scores"
                )

    @property
    def names(self):
        return self.count.region.names if self.count is not None else self.rule.names


class SampleRuleTiming:
    __slots__ = ()

    def each_step(self, *, over):
        return TimedGoal(self, "each_step", over)

    def at_step(self, k, *, over):
        return TimedGoal(self, "at_step", over, _positive(k, "step"))

    def eventually(self, *, over):
        return TimedGoal(self, "eventually", over)

    def always(self, *, over):
        return TimedGoal(self, "always", over)

    def enter_and_hold(self, *, by_step, over):
        return TimedGoal(self, "enter_and_hold", over, _positive(by_step, "by_step"))


class SampleRegionTiming:
    __slots__ = ()

    def count(self, *, by="sample"):
        if by not in ("sample", "entry"):
            raise ValueError("count by must be 'sample' or 'entry'")
        return CountValue(self, by)


@dataclass(frozen=True, slots=True)
class _WindowRule:
    count: object
    rule: object

    def per_window(self, *, over):
        return TimedGoal(self.rule, "per_window", over, count=self.count)


@dataclass(frozen=True, slots=True)
class _CountRegion:
    count: object
    region: object

    def allow(self, **kwargs):
        return _WindowRule(self.count, self.region.allow(**kwargs))

    def prefer(self, **kwargs):
        return _WindowRule(self.count, self.region.prefer(**kwargs))

    def penalize(self, **kwargs):
        return _WindowRule(self.count, self.region.penalize(**kwargs))


@dataclass(frozen=True, slots=True)
class CountValue:
    region: object
    by: str

    @property
    def _value(self):
        from . import var

        return var("__count__")

    def between(self, lo, hi, *, closed="left"):
        return _CountRegion(self, self._value.between(lo, hi, closed=closed))

    def near(self, target):
        if np.ndim(target) != 0:
            raise ValueError("a count has a scalar target")
        return _CountRegion(self, self._value.near(target))

    def at_least(self, bound):
        return _CountRegion(self, self._value.at_least(bound))

    def at_most(self, bound):
        return _CountRegion(self, self._value.at_most(bound))

    def minimize(self, *, nats_per_unit, objective=None):
        return _WindowRule(
            self, self._value.minimize(nats_per_unit=nats_per_unit, objective=objective)
        )

    def maximize(self, *, nats_per_unit, objective=None):
        return _WindowRule(
            self, self._value.maximize(nats_per_unit=nats_per_unit, objective=objective)
        )


@dataclass(frozen=True, slots=True)
class _Record:
    ticks: int = 0
    status: str = "pending"
    log_weight: int | float | None = None
    attainable: frozenset = frozenset()
    previous_truth: bool | None = None
    closed: bool = False


def _start(goal, baseline):
    possible = ()
    previous = None
    if goal.method == "per_window":
        previous = goal.count.region.truth(baseline)
        possible = ((0, previous),)
    elif goal.method == "eventually":
        possible = (False,)
    elif goal.method == "always":
        possible = (True,)
    elif goal.method == "enter_and_hold":
        possible = ("waiting",)
    return _Record(attainable=frozenset(possible), previous_truth=previous)


def _same(values):
    values = set(values)
    return values.pop() if len(values) == 1 else None


def _status(truth, closed):
    if truth is not None:
        return "fulfilled" if truth else "violated"
    return "unknown" if closed else "pending"


def _truth_weight(rule, truth):
    yes, no = rule.truth_scores
    if truth is None:
        return yes if yes == no else None
    return yes if truth else no


def _entry_phase(phase, truth, tick, deadline):
    if phase == "failed":
        return phase
    if truth:
        return "holding"
    return "failed" if phase == "holding" or tick >= deadline else "waiting"


def _count_summary(goal, states, remaining):
    rule = goal.rule
    region = rule.region
    # Between consecutive cuts the score is constant or monotone. Endpoints
    # and their neighbours suffice even for a billion-step deadline.
    knots = [] if region is None else [region.target, region.lo, region.hi]
    breaks = set()
    for point in knots:
        if point is not None and abs(point) != math.inf:
            base = math.floor(point)
            breaks.update((base - 1, base, base + 1, base + 2))
    counts = set()
    for value, last in states:
        if remaining is None:
            # Test a second sample beyond the final cut to identify sloping tails.
            high = max(value, max(breaks, default=value)) + 1
        elif goal.count.by == "sample":
            high = value + remaining
        else:
            high = value + (remaining + (last is False)) // 2
        counts.update((value, high))
        counts.update(k for k in breaks if value <= k <= high)
    if region is None:
        return None, (
            rule.log_weight({"__count__": min(counts)}) if len(counts) == 1 else None
        )
    truth = _same(region.truth({"__count__": n}) for n in counts)
    if rule.truth_scores is not None:
        return truth, _truth_weight(rule, truth)
    # Compare distances before squaring or converting a hypothetical count to
    # float. Only an identified score needs to be representable in the ledger.
    lo = hi = region.target
    if lo is None:
        lo, hi = region.lo, region.hi

    def scaled_distance(n):
        if n < lo:
            distance = Fraction(lo) - n
            side = 0
        elif n > hi:
            distance = n - Fraction(hi)
            side = 1
        else:
            return 0
        if rule.kind == "asymmetric":
            distance /= Fraction(rule.parameter[side])
        return distance

    distance = _same(scaled_distance(n) for n in counts)
    weight = None if distance is None else rule.log_weight({"__count__": min(counts)})
    return truth, weight


def _verdict(goal, record, *, ended):
    states = record.attainable
    complete = ended and (goal.over.length is None or record.ticks >= goal.over.length)
    method = goal.method
    if method == "per_window":
        remaining = (
            0
            if complete
            else None
            if goal.over.length is None
            else goal.over.length - record.ticks
        )
        truth, weight = _count_summary(goal, states, remaining)
        status = _status(truth, ended)
        if goal.rule.region is None and weight is not None and complete:
            status = "fulfilled"
    else:
        if method == "always":
            truth = False if states == {False} else _same(states) if complete else None
        elif method == "eventually":
            truth = True if states == {True} else _same(states) if complete else None
        else:
            truth = (
                False
                if states == {"failed"}
                else (_same(v == "holding" for v in states) if complete else None)
            )
        weight = _truth_weight(goal.rule, truth)
        status = _status(truth, ended)
    return replace(record, status=status, log_weight=weight, closed=ended)


def _advance(goal, record, sample, previous, tick):
    if record.closed:
        return record
    ended = tick == goal.over.length
    method = goal.method
    record = replace(record, ticks=tick)
    if method in ("at_step", "each_step"):
        if method == "at_step" and tick != goal.step:
            return record
        weight = goal.rule.log_weight(sample, previous=previous)
        truth = (
            goal.rule.region.truth(sample, previous=previous)
            if goal.rule.region is not None
            else None
        )
        if method == "at_step":
            status = (
                "fulfilled"
                if goal.rule.region is None and weight is not None
                else _status(truth, True)
            )
            return replace(record, log_weight=weight, status=status, closed=True)
        total = 0 if tick == 1 else record.log_weight
        if weight == -math.inf or total == -math.inf:
            total = -math.inf
        elif total is not None and weight is not None:
            total += weight
            if type(total) is float and not math.isfinite(total):
                raise FloatingPointError("nonfinite accumulated goal weight")
        else:
            total = None
        status = record.status
        if truth is False or status == "violated":
            status = "violated"
        elif (
            truth is None
            and goal.rule.region is not None
            or weight is None
            or status == "unknown"
        ):
            status = "unknown"
        elif ended:
            status = "fulfilled"
        return replace(record, log_weight=total, status=status, closed=ended)

    region = goal.count.region if method == "per_window" else goal.rule.region
    truth = region.truth(sample, previous=previous)
    choices = (False, True) if truth is None else (truth,)
    if method == "per_window":
        states = frozenset(
            (n + int(now and (goal.count.by == "sample" or old is False)), now)
            for n, old in record.attainable
            for now in choices
        )
    elif method == "enter_and_hold":
        states = frozenset(
            _entry_phase(old, now, tick, goal.step)
            for old in record.attainable
            for now in choices
        )
    elif method == "eventually":
        states = frozenset(old or now for old in record.attainable for now in choices)
    else:
        states = frozenset(old and now for old in record.attainable for now in choices)
    return _verdict(
        goal, replace(record, attainable=states, previous_truth=truth), ended=ended
    )


def _json_value(value):
    """Copy a logical reading into portable scalar/list form."""
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, (tuple, list)):
        return [_json_value(v) for v in value]
    if type(value) in (int, str, bool) or value is None:
        return value
    if type(value) is float and math.isfinite(value):
        return value
    raise ValueError("goal feedback must contain finite logical readings or None")


def _identity(value):
    if is_dataclass(value):
        return [
            type(value).__module__,
            type(value).__qualname__,
            [[f.name, _identity(getattr(value, f.name))] for f in fields(value)],
        ]
    if isinstance(value, Mapping):
        return sorted(
            [[_identity(k), _identity(v)] for k, v in value.items()], key=repr
        )
    if isinstance(value, (tuple, list)):
        return [_identity(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_identity(item) for item in value), key=repr)
    if isinstance(value, (float, np.floating)) and not math.isfinite(value):
        return ["nonfinite", float(value).hex()]
    return _json_value(value)


def _digest(value):
    return sha256(
        json.dumps(
            value, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def _public_record(record):
    return {
        "status": record.status,
        "log_weight": record.log_weight,
        "ticks": record.ticks,
        "closed": record.closed,
    }


def _check_restored(goal, record, ticks, closed):
    expected = min(ticks, goal.over.length or ticks)
    if goal.method == "at_step":
        expected = min(expected, goal.step)
    ended = (
        closed
        or expected == goal.over.length
        or (goal.method == "at_step" and expected == goal.step)
    )
    if (
        record.ticks != expected
        or type(record.closed) is not bool
        or record.closed != ended
    ):
        raise ValueError("inconsistent progress clock or closure")
    if record.previous_truth is not None and type(record.previous_truth) is not bool:
        raise ValueError("invalid previous predicate")
    w = record.log_weight
    if w is not None and (type(w) not in (int, float) or not w < math.inf):
        raise ValueError("invalid goal log weight")
    states = record.attainable
    if goal.method in ("at_step", "each_step"):
        if states or record.previous_truth is not None:
            raise ValueError("unexpected predicate state on a sample schedule")
        if (
            goal.method == "at_step"
            and expected < goal.step
            and (w is not None or record.status != ("unknown" if closed else "pending"))
        ):
            raise ValueError("unexpected result for an unreached step")
        return
    if not states:
        raise ValueError("empty attainable progress")
    if goal.method == "per_window":
        limit = expected if goal.count.by == "sample" else (expected + 1) // 2
        for value in states:
            if not isinstance(value, tuple) or len(value) != 2:
                raise ValueError("invalid count progress")
            count, last = value
            if (
                type(count) is not int
                or not 0 <= count <= limit
                or (type(last) is not bool and (last is not None or expected))
            ):
                raise ValueError("unreachable count or previous predicate")
            if (
                expected
                and goal.count.by == "sample"
                and ((count == 0 and last) or (count == expected and not last))
            ):
                raise ValueError("inconsistent count and last predicate")
        if _same(v[1] for v in states) is not record.previous_truth:
            raise ValueError("inconsistent previous predicate")
    elif goal.method == "enter_and_hold":
        if (
            not states <= {"waiting", "holding", "failed"}
            or ("waiting" in states and expected >= goal.step)
            or (expected == 0 and states != {"waiting"})
        ):
            raise ValueError("unreachable hold progress")
    elif not all(type(v) is bool for v in states) or (
        expected == 0 and states != {goal.method == "always"}
    ):
        raise ValueError("invalid Boolean window progress")
    if expected or ended:
        scored = _verdict(goal, record, ended=ended)
        if scored.status != record.status or scored.log_weight != record.log_weight:
            raise ValueError("window verdict disagrees with attainable progress")
    elif record.status != "pending" or w is not None:
        raise ValueError("unadvanced goal carries a verdict")


class GoalProgress:
    """Execution evidence for named windows. Updates return independent successors."""

    def __init__(self, declarations, *, baseline=None, cursor=None):
        if not isinstance(declarations, Mapping) or not all(
            isinstance(key, str) and key and isinstance(goal, TimedGoal)
            for key, goal in declarations.items()
        ):
            raise ValueError("progress needs named timed goal declarations")
        self._goals = dict(declarations)
        self._names = frozenset(
            name for goal in declarations.values() for name in goal.names
        )
        self._identity = _digest(_identity(self._goals))
        self._previous = self._sample({} if baseline is None else baseline)
        self._records = {
            k: _start(goal, self._previous) for k, goal in declarations.items()
        }
        self._cursor = cursor or TickCursor()
        self._activation = self._cursor.tick
        self._closed = False

    def _sample(self, sample):
        if not isinstance(sample, Mapping):
            raise ValueError("goal feedback must map logical names to readings")
        return {
            name: _json_value(sample[name])
            for name in self._names
            if sample.get(name) is not None
        }

    @property
    def ticks(self):
        """Number of committed successor samples in this episode."""
        return self._cursor.tick - self._activation

    @property
    def cursor(self):
        return self._cursor

    @property
    def closed(self):
        """Whether the host has closed the current episode."""
        return self._closed

    @property
    def records(self):
        """Current predicate verdicts and identified log weights in nats."""
        return {k: _public_record(v) for k, v in self._records.items()}

    def declaration(self, name):
        """Return the declaration whose evidence is recorded under this name."""
        return self._goals[name]

    def prefix(self, name):
        """Return sufficient monitor state for forecasting from a committed boundary."""
        record = self._records[name]
        return dict(
            _public_record(record),
            previous_truth=record.previous_truth,
            attainable=tuple(sorted(record.attainable, key=repr)),
        )

    def _successor(self, cursor, previous, records, closed):
        other = object.__new__(type(self))
        other._goals, other._names, other._identity = (
            self._goals,
            self._names,
            self._identity,
        )
        other._activation = self._activation
        other._cursor, other._previous, other._records, other._closed = (
            cursor,
            previous,
            records,
            closed,
        )
        return other

    def at_boundary(self, cursor):
        """Attach the final phase state after a successful learning commit."""
        if (cursor.tick, cursor.episode_tick, cursor.episode) != (
            self.cursor.tick, self.cursor.episode_tick, self.cursor.episode
        ):
            raise ValueError("goal boundary differs from the committed sample")
        return self._successor(cursor, self._previous, self._records, self._closed)

    def advance(self, sample, *, cursor=None):
        """Commit one real successor, including a tick with all readings missing."""
        if self._closed:
            raise ValueError("reset the closed episode before advancing goal progress")
        cursor = self._cursor.advance() if cursor is None else cursor
        if (cursor.tick != self._cursor.tick + 1 or cursor.episode != self._cursor.episode
                or cursor.episode_tick != self._cursor.episode_tick + 1):
            raise ValueError("goal sample must describe the next committed tick")
        current = self._sample(sample)
        records = {
            name: _advance(goal, self._records[name], current, self._previous, cursor.tick - self._activation)
            for name, goal in self._goals.items()
        }
        return self._successor(cursor, current, records, False)

    def close(self):
        """Close the episode. A fixed deadline beyond this boundary is censored."""
        if self._closed:
            return self
        records = {}
        for name, goal in self._goals.items():
            record = self._records[name]
            if record.closed:
                records[name] = record
            elif goal.method == "at_step":
                records[name] = replace(record, status="unknown", closed=True)
            elif goal.method == "each_step":
                complete = goal.over.length is None
                status = record.status
                if status == "pending":
                    status = "fulfilled" if complete else "unknown"
                records[name] = replace(
                    record,
                    closed=True,
                    status=status,
                    log_weight=record.log_weight if record.ticks else 0,
                )
            else:
                records[name] = _verdict(goal, record, ended=True)
        return self._successor(self._cursor, self._previous, records, True)

    def reset(self, baseline=None):
        """Open a fresh episode. A supplied boundary reading can establish an entry."""
        return type(self)(self._goals, baseline=baseline, cursor=self._cursor.reset())

    def state_dict(self):
        records = {}
        for name in self._goals:
            record = self.prefix(name)
            if record["log_weight"] == -math.inf:
                record["log_weight"] = "-inf"
            record["attainable"] = _json_value(record["attainable"])
            records[name] = record
        data = dict(
            version=1,
            declaration=self._identity,
            ticks=self.ticks,
            previous=self._sample(self._previous),
            records=records,
            closed=self._closed,
        )
        return dict(data, sha256=_digest(data))

    def restored(self, state, *, cursor=None):
        """Validate declaration identity and restore the last committed sample atomically."""
        if not isinstance(state, Mapping):
            raise ValueError("invalid goal progress checkpoint")
        data = dict(state)
        digest = data.pop("sha256", None)
        if digest != _digest(data) or data.get("declaration") != self._identity:
            raise ValueError("goal progress checkpoint identity or content differs")
        if set(data) != {
            "version",
            "declaration",
            "ticks",
            "previous",
            "records",
            "closed",
        }:
            raise ValueError("invalid goal progress checkpoint fields")
        if (
            type(data["version"]) is not int
            or data["version"] != 1
            or not isinstance(data["records"], dict)
            or data["records"].keys() != self._goals.keys()
        ):
            raise ValueError("goal progress checkpoint version or IDs differ")
        ticks, closed = data["ticks"], data["closed"]
        if type(ticks) is not int or ticks < 0 or type(closed) is not bool:
            raise ValueError("invalid goal progress clock")
        records = {}
        for name, entry in data["records"].items():
            if not isinstance(entry, Mapping) or set(entry) != {
                f.name for f in fields(_Record)
            }:
                raise ValueError(f"invalid progress record on {name!r}")
            row = dict(entry)
            if row["status"] not in ("pending", "fulfilled", "violated", "unknown"):
                raise ValueError(f"invalid goal progress status on {name!r}")
            if type(row["ticks"]) is not int or not 0 <= row["ticks"] <= ticks:
                raise ValueError(f"invalid goal progress clock on {name!r}")
            if row["log_weight"] == "-inf":
                row["log_weight"] = -math.inf
            row["attainable"] = frozenset(
                tuple(v) if isinstance(v, list) else v for v in row["attainable"]
            )
            records[name] = _Record(**row)
            _check_restored(self._goals[name], records[name], ticks, closed)
        if (
            not isinstance(data["previous"], dict)
            or not data["previous"].keys() <= self._names
        ):
            raise ValueError("invalid previous feedback fields")
        cursor = TickCursor(ticks, ticks) if cursor is None else cursor
        if ticks > cursor.tick:
            raise ValueError("goal activation predates the clock origin")
        other = self._successor(cursor, self._sample(data["previous"]), records, closed)
        other._activation = cursor.tick - ticks
        return other
