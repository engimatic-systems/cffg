"""Offline scoring for the historical native-stop and excursion definitions."""

import pytest

from cffg_domains.benchmarks.glucose_scoring import (
    GlucoseCounts, Interval, RecordedEpisode, TerminalStop, score_recorded_episodes,
)


@pytest.mark.parametrize(("minute_bg", "bg", "flag", "direction"), [
    ((9, 9, 9), 9., True, "low"),
    ((10, 10, 10), 10., False, None),
    ((600, 600, 600), 600., False, None),
    ((601, 601, 601), 601., True, "high"),
    ((4, 25, 25), 18., False, None),
    ((4, 4, 19), 9., True, "low"),
    ((590, 590, 650), 610., True, "high"),
])
def test_pinned_native_boundary_and_model_signal(minute_bg, bg, flag, direction):
    # Archived native.json uses sensor CGM=100 for each of these steps.
    assert sum(minute_bg) / 3 == bg
    episode = RecordedEpisode("native fixture", (Interval(3, bg, flag),))
    result = score_recorded_episodes((episode,))
    assert result.recorded_native_stops == int(flag)
    assert result.incomplete_episodes == int(not flag)
    assert result.counts.observed_samples == 1
    assert result.episodes[0].stop == (TerminalStop(1, 3, direction, bg) if flag else None)


def test_legacy_008_stops_once_and_excludes_trailing_rows():
    # Real run 008, trial091_adolescent#002, minutes 327 through 336.
    excerpt = (12.811477527645032, 11.268294308273523, 9.741013182396976, 8.230525185200479)
    values = (100.,) * 108 + excerpt + (8.,) * 48
    episode = RecordedEpisode("trial091", tuple(Interval(3*i, bg) for i, bg in enumerate(values, 1)),
                              flag_source="legacy_bg")
    result = score_recorded_episodes((episode,))
    assert result.legacy_inferred_stops == 1
    assert result.recorded_native_stops == 0
    scored = result.episodes[0]
    assert scored.stop == TerminalStop(111, 333., "low", excerpt[2])
    assert scored.excluded_after_stop == 49
    assert scored.counts == GlucoseCounts(3, 108, 0, 3, 0)


def test_started_denominator_and_distinct_excursion_counts():
    # True low and high excerpts from run 014, placed on a short test clock.
    excerpt_low, excerpt_high = (53.71474088846578, 252.71893433152167)
    values = (10., 54., 70., 180., 250., 600.) + (100.,) * 154
    episodes = (
        RecordedEpisode("complete", tuple(Interval(3*i, bg, False) for i, bg in enumerate(values, 1))),
        RecordedEpisode("short", (Interval(3, excerpt_low), Interval(6, excerpt_high)), flag_source="legacy_bg"),
        RecordedEpisode("empty"),
        RecordedEpisode("terminal", (Interval(3, 120., False), Interval(6, 601., True))),
    )
    result = score_recorded_episodes(iter(episodes))
    assert result.started_episodes == 4
    assert (result.recorded_starts, result.legacy_starts) == (3, 1)
    assert result.complete_episodes == 1 and result.incomplete_episodes == 2
    assert result.recorded_native_stops == 1 and result.legacy_inferred_stops == 0
    assert result.excursion_episodes == 3
    assert result.counts == GlucoseCounts(3, 157, 4, 2, 3)
    assert result.counts.observed_samples == 164
    assert result.counts.excursion_samples == 5
    assert result.counts.time_in_range == 157 / 164
    assert result.counts.time_below_range == 3 / 164
    assert result.counts.time_above_range == 4 / 164
    assert result.episodes[2].counts.time_in_range is None


def test_terminal_final_step_is_not_normal_completion():
    preceding = tuple(Interval(3*i, 130., False) for i in range(1, 160))
    result = score_recorded_episodes((RecordedEpisode("final", (*preceding, Interval(480, 9., True))),))
    assert result.complete_episodes == result.incomplete_episodes == 0
    assert result.recorded_native_stops == 1
    assert result.episodes[0].stop == TerminalStop(160, 480, "low", 9.)


@pytest.mark.parametrize(("episode", "error"), [
    (RecordedEpisode("p", (Interval(3, 100., None),)), "recorded native_done"),
    (RecordedEpisode("p", (Interval(3, 9., False),)), "recorded native_done"),
    (RecordedEpisode("p", (Interval(3, 600., True),)), "recorded native_done"),
    (RecordedEpisode("p", (Interval(3, 100., 0),)), "recorded native_done"),
    (RecordedEpisode("p", (Interval(3, 100., False),), flag_source="legacy_bg"), "may not include"),
    (RecordedEpisode("p", (Interval(3, float("nan"), False),)), "finite real"),
    (RecordedEpisode("p", (Interval(3, float("inf"), False),)), "finite real"),
    (RecordedEpisode("p", (Interval(6, 100., False),)), "declared cadence"),
    (RecordedEpisode("p", (Interval(3, 100., False), Interval(9, 100., False))), "declared cadence"),
    (RecordedEpisode("p", (Interval(3, 100., False), Interval(3, 100., False))), "declared cadence"),
    (RecordedEpisode("p", sample_minutes=7), "divides 480"),
    (RecordedEpisode("p", flag_source="unknown"), "flag_source"),
])
def test_invalid_prefix_is_rejected(episode, error):
    with pytest.raises(ValueError, match=error):
        score_recorded_episodes((episode,))


def test_unique_start_inventory_and_zero_observed_samples():
    empty = RecordedEpisode("empty")
    result = score_recorded_episodes((empty,))
    assert result.started_episodes == 1 and result.incomplete_episodes == 1
    assert result.counts.observed_samples == result.counts.excursion_samples == 0
    assert result.counts.time_below_range is None and result.counts.time_above_range is None
    for invalid_starts in ((empty, empty), (RecordedEpisode(" "),)):
        with pytest.raises(ValueError, match="unique nonempty IDs"):
            score_recorded_episodes(invalid_starts)
