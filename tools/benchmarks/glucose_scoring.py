"""Score recorded eight-hour simglucose episodes without running a controller.

Provide one ``RecordedEpisode`` for every start, including starts with no
intervals. Use post-step interval-average model glucose (``step.info["bg"]``)
and the corresponding ``step.done`` flag. Choose ``legacy_bg`` explicitly
for an old archive that recorded model glucose without flags. This option
reconstructs the pinned simglucose 0.2.11 stop rule.

The glucose fractions use observed samples through the first stop, including
the terminal interval. Missing intervals contribute no glucose samples. The
episode outcomes and excursion incidence use the full started inventory.
"""

from dataclasses import dataclass
import math
from numbers import Integral, Real
from collections.abc import Iterable
from typing import Literal


__all__ = [
    "CohortScore", "EpisodeScore", "GlucoseCounts", "Interval", "RecordedEpisode",
    "TerminalStop", "score_recorded_episodes",
]

_HORIZON_MIN = 480
_NATIVE_LOW, _NATIVE_HIGH = 10., 600.
_RANGE_LOW, _RANGE_HIGH = 70., 180.
_EXCURSION_LOW, _EXCURSION_HIGH = 54., 250.

FlagSource = Literal["recorded", "legacy_bg"]


@dataclass(frozen=True)
class Interval:
    """Elapsed time, model BG in mg/dL, and native done from the same step."""

    elapsed_min: float
    bg: float
    native_done: bool | None = None


@dataclass(frozen=True)
class RecordedEpisode:
    """A started episode and its contiguous recorded prefix."""

    episode_id: str
    intervals: tuple[Interval, ...] = ()
    sample_minutes: int = 3
    flag_source: FlagSource = "recorded"


@dataclass(frozen=True)
class TerminalStop:
    step: int
    elapsed_min: float
    direction: Literal["low", "high"]
    bg: float


@dataclass(frozen=True)
class GlucoseCounts:
    below_range: int
    in_range: int
    above_range: int
    low_excursions: int
    high_excursions: int

    @property
    def observed_samples(self) -> int:
        return self.below_range + self.in_range + self.above_range

    @property
    def excursion_samples(self) -> int:
        return self.low_excursions + self.high_excursions

    @property
    def time_in_range(self) -> float | None:
        return self.in_range / self.observed_samples if self.observed_samples else None

    @property
    def time_below_range(self) -> float | None:
        return self.below_range / self.observed_samples if self.observed_samples else None

    @property
    def time_above_range(self) -> float | None:
        return self.above_range / self.observed_samples if self.observed_samples else None


@dataclass(frozen=True)
class EpisodeScore:
    episode_id: str
    outcome: Literal["complete", "native_stop", "incomplete"]
    flag_source: FlagSource
    counts: GlucoseCounts
    planned_samples: int
    stop: TerminalStop | None
    excluded_after_stop: int


@dataclass(frozen=True)
class CohortScore:
    """Episode outcomes by flag source and pooled observed-interval counts."""

    episodes: tuple[EpisodeScore, ...]
    counts: GlucoseCounts

    @property
    def started_episodes(self) -> int:
        return len(self.episodes)

    @property
    def recorded_starts(self) -> int:
        return sum(e.flag_source == "recorded" for e in self.episodes)

    @property
    def legacy_starts(self) -> int:
        return sum(e.flag_source == "legacy_bg" for e in self.episodes)

    @property
    def complete_episodes(self) -> int:
        return sum(e.outcome == "complete" for e in self.episodes)

    @property
    def incomplete_episodes(self) -> int:
        return sum(e.outcome == "incomplete" for e in self.episodes)

    @property
    def recorded_native_stops(self) -> int:
        return sum(e.stop is not None and e.flag_source == "recorded" for e in self.episodes)

    @property
    def legacy_inferred_stops(self) -> int:
        return sum(e.stop is not None and e.flag_source == "legacy_bg" for e in self.episodes)

    @property
    def excursion_episodes(self) -> int:
        return sum(e.counts.excursion_samples > 0 for e in self.episodes)


def _finite_real(value, field):
    try:
        if isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value):
            return float(value)
    except OverflowError:
        pass
    raise ValueError(f"{field} must be a finite real number")


def _score_episode(episode):
    sample_minutes = episode.sample_minutes
    if (not isinstance(sample_minutes, Integral) or isinstance(sample_minutes, bool)
            or sample_minutes <= 0 or _HORIZON_MIN % sample_minutes):
        raise ValueError("sample_minutes must be a positive integer that divides 480")
    planned = _HORIZON_MIN // sample_minutes
    legacy = episode.flag_source == "legacy_bg"
    if episode.flag_source not in ("recorded", "legacy_bg"):
        raise ValueError("flag_source must be recorded or legacy_bg")

    stop = None
    observed = []
    for step, interval in enumerate(episode.intervals, start=1):
        elapsed = _finite_real(interval.elapsed_min, "elapsed_min")
        if step > planned or elapsed != step * sample_minutes:
            raise ValueError("intervals must follow the declared cadence through 480 minutes")
        bg = _finite_real(interval.bg, "BG")
        crosses = bg < _NATIVE_LOW or bg > _NATIVE_HIGH
        if legacy:
            if interval.native_done is not None:
                raise ValueError("legacy_bg intervals may not include a recorded native_done flag")
            done = crosses
        else:
            done = interval.native_done
            if type(done) is not bool or done != crosses:
                raise ValueError("recorded native_done must be boolean and agree with the pinned model-BG rule")
        observed.append(bg)
        if done:
            stop = TerminalStop(step, elapsed, "low" if bg < _NATIVE_LOW else "high", bg)
            break

    counts = GlucoseCounts(
        sum(x < _RANGE_LOW for x in observed), sum(_RANGE_LOW <= x <= _RANGE_HIGH for x in observed),
        sum(x > _RANGE_HIGH for x in observed), sum(x < _EXCURSION_LOW for x in observed),
        sum(x > _EXCURSION_HIGH for x in observed),
    )
    if stop is not None:
        return EpisodeScore(episode.episode_id, "native_stop", episode.flag_source, counts,
                            int(planned), stop, len(episode.intervals) - stop.step)
    outcome = "complete" if len(observed) == planned else "incomplete"
    return EpisodeScore(episode.episode_id, outcome, episode.flag_source, counts, int(planned), None, 0)


def score_recorded_episodes(episodes: Iterable[RecordedEpisode]) -> CohortScore:
    """Score the explicit started inventory. Malformed scored prefixes raise ValueError."""
    ids = set()
    results = []
    for episode in episodes:
        key = episode.episode_id
        if not isinstance(key, str) or not key.strip() or key in ids:
            raise ValueError("started episodes require unique nonempty IDs")
        ids.add(key)
        try:
            results.append(_score_episode(episode))
        except ValueError as error:
            raise ValueError(f"episode {key!r}: {error}") from error

    totals = GlucoseCounts(
        sum(e.counts.below_range for e in results), sum(e.counts.in_range for e in results),
        sum(e.counts.above_range for e in results), sum(e.counts.low_excursions for e in results),
        sum(e.counts.high_excursions for e in results),
    )
    return CohortScore(tuple(results), totals)
