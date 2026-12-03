"""Timing goals against completions of the committed observation history."""

from hashlib import sha256
from itertools import product
import json
from math import inf

import numpy as np
import pytest

from cffg import goals as g
from cffg.goals.timing import GoalProgress


def docked():
    return g.var("dock", labels={"away": 0, "home": 1}).one_of(("home",))


def reading(truth):
    return {} if truth is None else {"dock": "home" if truth else "away"}


def commit(progress, *observations):
    for observation in observations:
        progress = progress.advance(reading(observation))
    return progress


def declarations(window):
    dock = docked()
    sample = dock.count()
    entry = dock.count(by="entry")
    return {
        "each": dock.penalize(nats=2).each_step(over=window),
        "third": dock.prefer(miss_cost=3).at_step(3, over=window),
        "ever": dock.allow().eventually(over=window),
        "always": dock.prefer(miss_cost=5).always(over=window),
        "hold": dock.penalize(nats=7).enter_and_hold(by_step=2, over=window),
        "two_entries": entry.at_least(2).prefer(miss_cost=11).per_window(over=window),
        "at_most_two": sample.at_most(2).allow().per_window(over=window),
        "band": sample.between(1, 3, closed="right").penalize(nats=4).per_window(over=window),
        "near_two": sample.near(2).prefer(sd=2).per_window(over=window),
        "usage": sample.minimize(nats_per_unit=3).per_window(over=window),
        "entries": entry.maximize(nats_per_unit=2).per_window(over=window),
    }


def completions(history):
    return product(*((False, True) if x is None else (x,) for x in history))


def path_scores(path):
    """Evaluate one complete binary path directly, with an away baseline."""
    samples = sum(path)
    entries = sum(b and not a for a, b in zip((False,) + path, path))
    # First entry by tick two, followed by an uninterrupted stay until close.
    holds = any(not any(path[:k]) and all(path[k:]) for k in range(min(2, len(path))))
    return {
        "each": (all(path), -2 * samples),
        "third": (path[2], 0 if path[2] else -3),
        "ever": (any(path), 0 if any(path) else -inf),
        "always": (all(path), 0 if all(path) else -5),
        "hold": (holds, -7 if holds else 0),
        "two_entries": (entries >= 2, 0 if entries >= 2 else -11),
        "at_most_two": (samples <= 2, 0 if samples <= 2 else -inf),
        "band": (1 < samples <= 3, -4 if 1 < samples <= 3 else 0),
        "near_two": (samples == 2, -(samples - 2) ** 2 / 8),
        "usage": (None, -3 * samples),
        "entries": (None, 2 * entries),
    }


def common(values):
    values = set(values)
    return next(iter(values)) if len(values) == 1 else None


def verdict(truth):
    return {True: "fulfilled", False: "violated", None: "unknown"}[truth]


def test_timing_methods_on_one_committed_episode():
    progress = GoalProgress(declarations(g.episode()), baseline=reading(False))
    final = commit(progress, False, True, True, False).close()
    expected = {
        "each": -4, "third": 0, "ever": 0, "always": -5, "hold": 0,
        "two_entries": -11, "at_most_two": 0, "band": -4, "near_two": 0,
        "usage": -6, "entries": 2,
    }
    assert {k: r["log_weight"] for k, r in final.records.items()} == expected
    assert progress.ticks == 0 and final.ticks == 4
    assert final.records["third"]["ticks"] == 3


@pytest.mark.parametrize("window", [g.episode(), g.next_steps(4)], ids=["episode", "four_steps"])
def test_every_four_tick_binary_history_including_missing(window):
    start = GoalProgress(declarations(window), baseline=reading(False))
    for history in product((False, True, None), repeat=4):
        alternatives = [path_scores(path) for path in completions(history)]
        result = commit(start, *history)
        if window.length is None:
            result = result.close()
        archived = json.loads(json.dumps(result.state_dict(), allow_nan=False))
        assert start.restored(archived).records == result.records
        for name, record in result.records.items():
            truth = common(a[name][0] for a in alternatives)
            weight = common(a[name][1] for a in alternatives)
            status = verdict(truth)
            if name in ("usage", "entries") and weight is not None:
                status = "fulfilled"
            assert record == {
                "status": status, "log_weight": weight,
                "ticks": 3 if name == "third" else 4, "closed": True,
            }, (name, history)


def test_censored_deadlines_consider_every_feasible_suffix():
    start = GoalProgress(declarations(g.next_steps(4)), baseline=reading(False))
    for length in range(4):
        for prefix in product((False, True, None), repeat=length):
            alternatives = [path_scores(path) for path in completions(prefix + (None,) * (4 - length))]
            closed = commit(start, *prefix).close()
            for name in ("ever", "always", "hold", "two_entries", "at_most_two", "band", "near_two"):
                truth = common(a[name][0] for a in alternatives)
                weight = common(a[name][1] for a in alternatives)
                record = closed.records[name]
                assert (record["status"], record["log_weight"]) == (verdict(truth), weight), (prefix, name)
            if length < 3:
                assert closed.records["third"] == {
                    "status": "unknown", "log_weight": None, "ticks": length, "closed": True,
                }


def test_entry_count_and_final_membership_stay_correlated_across_restore():
    goal = docked().count(by="entry").near(1).allow().per_window(over=g.next_steps(2))
    start = GoalProgress({"arrivals": goal}, baseline=reading(False))
    pending = commit(start, None)
    assert set(pending.prefix("arrivals")["attainable"]) == {(0, False), (1, True)}
    saved = json.loads(json.dumps(pending.state_dict(), allow_nan=False))
    resumed = start.restored(saved)
    for progress in (pending, resumed):
        assert commit(progress, True).records["arrivals"] == {
            "status": "fulfilled", "log_weight": 0, "ticks": 2, "closed": True,
        }
        assert commit(progress, False).records["arrivals"]["status"] == "unknown"
    assert pending.state_dict() == saved == resumed.state_dict()
    assert commit(start.reset(reading(True)), True, True).records["arrivals"]["log_weight"] == -inf
    assert commit(start.reset(reading(False)), True, True).records["arrivals"]["log_weight"] == 0


def test_reset_reopens_a_full_window_and_keeps_old_evidence():
    window = g.next_steps(3)
    rules = {"third": docked().allow().at_step(3, over=window),
             "ever": docked().allow().eventually(over=window)}
    prefix = commit(GoalProgress(rules), True)
    closed = prefix.close()
    assert closed.records["ever"]["status"] == "fulfilled"
    assert closed.records["third"]["status"] == "unknown"
    assert closed.close().state_dict() == closed.state_dict()
    with pytest.raises(ValueError, match="closed"):
        commit(closed, False)
    next_episode = commit(closed.reset(), False, False, False)
    assert next_episode.records["ever"]["log_weight"] == next_episode.records["third"]["log_weight"] == -inf
    frozen = next_episode.records
    assert commit(next_episode, True).records == frozen
    assert prefix.ticks == closed.ticks == 1


def test_previous_reading_drives_each_step_without_bridging_missing_frames():
    speed = g.var("speed")
    goal = speed.delta().minimize(nats_per_unit=2).each_step(over=g.episode())
    start = GoalProgress({"change": goal}, baseline={"speed": 7})
    first = start.advance({"speed": 10})
    resumed = start.restored(json.loads(json.dumps(first.state_dict())))
    assert resumed.advance({"speed": 8}).close().records["change"]["log_weight"] == -2
    assert resumed.advance({}).advance({"speed": 8}).close().records["change"]["log_weight"] is None


@pytest.mark.parametrize("large", [2**60, 1 << 2048], ids=["beyond_float_mantissa", "beyond_float_range"])
def test_large_integer_costs_hard_failure_and_failed_reading_are_atomic(large):
    rules = {
        "cost": g.var("level").prefer_values({0: -large, 1: -1}, otherwise=0).each_step(over=g.episode()),
        "hard": docked().allow().each_step(over=g.episode()),
    }
    first = GoalProgress(rules).advance({"level": 0})
    with pytest.raises(ValueError, match="unknown label"):
        first.advance({"level": 1, "dock": "invalid"})
    final = first.advance({"level": 1, "dock": "away"}).close()
    assert first.ticks == 1 and first.records["cost"]["log_weight"] == -large
    assert final.records["cost"]["log_weight"] == -large - 1
    assert final.records["hard"]["log_weight"] == -inf
    saved = json.loads(json.dumps(final.state_dict(), allow_nan=False))
    assert first.restored(saved).records == final.records
    saved["ticks"] += 1
    with pytest.raises(ValueError):
        first.restored(saved)
    with pytest.raises(ValueError):
        GoalProgress({"cost": rules["cost"]}).restored(final.state_dict())


@pytest.mark.parametrize("length", [10**12 + 1, 1 << 2048], ids=["trillion", "arbitrary_integer"])
def test_long_finite_window_has_exact_count_bounds_and_graded_unknown(length, monkeypatch):
    from cffg.goals import timing

    def bounded_scan(*args):
        r = range(*args)
        if r.stop - r.start > 10_000:
            pytest.fail("count verdict enumerated the remaining window")
        return r

    monkeypatch.setattr(timing, "range", bounded_scan, raising=False)
    counts = docked().count()
    window = g.next_steps(length)
    too_many_entries = docked().count(by="entry").at_least((length - 1) // 2 + 2)
    rules = {
        "all": counts.at_least(length).allow().per_window(over=window),
        "some": counts.at_least(length - 1).allow().per_window(over=window),
        "entries": too_many_entries.allow().per_window(over=window),
        "distance": counts.near(0).prefer(sd=1).per_window(over=window),
    }
    r = commit(GoalProgress(rules, baseline=reading(False)), False).close().records
    assert r["all"]["log_weight"] == r["entries"]["log_weight"] == -inf
    assert r["some"]["log_weight"] is None and r["distance"]["log_weight"] is None


def test_unbounded_count_can_conclusively_miss_a_band_before_close():
    goal = docked().count().between(0, 1, closed="both").prefer(miss_cost=7).per_window(over=g.episode())
    progress = commit(GoalProgress({"band": goal}), True, True)
    assert progress.records["band"] == {"status": "violated", "log_weight": -7, "ticks": 2, "closed": False}


@pytest.mark.parametrize("bad", [0, -1, 1.0, True, np.bool_(True)])
def test_offsets_and_lengths_require_positive_integers(bad):
    with pytest.raises(ValueError):
        g.next_steps(bad)
    rule = docked().allow()
    for make in (lambda: rule.at_step(bad, over=g.episode()),
                 lambda: rule.enter_and_hold(by_step=bad, over=g.episode())):
        with pytest.raises(ValueError):
            make()


def test_reject_invalid_goal_chains_and_deadlines():
    window = g.next_steps(np.int64(3))
    rule = docked().allow()
    with pytest.raises(ValueError):
        rule.at_step(4, over=window)
    with pytest.raises(ValueError):
        rule.enter_and_hold(by_step=4, over=window)
    with pytest.raises(ValueError):
        rule.each_step(over=3)
    with pytest.raises(ValueError):
        docked().count(by="edge")
    with pytest.raises(ValueError):
        g.var("x").near(0).prefer(sd=1).always(over=window)
    with pytest.raises(AttributeError):
        rule.eventually(over=window).each_step(over=window)
    with pytest.raises(AttributeError):
        docked().count().near(1).allow().eventually(over=window)
    with pytest.raises(ValueError):
        GoalProgress({"unfinished": rule})


def test_empty_episode_and_interrupted_fixed_window():
    for window, complete in ((g.episode(), True), (g.next_steps(4), False)):
        start = GoalProgress(declarations(window), baseline=reading(True))
        ended = start.close()
        for key, expected in (("always", ("fulfilled", 0)), ("ever", ("violated", -inf)),
                              ("hold", ("violated", 0))):
            record = ended.records[key]
            assert (record["status"], record["log_weight"]) == (expected if complete else ("unknown", None))
        assert start.restored(ended.state_dict()).records == ended.records
        prefix = commit(start, False, True).close()
        assert prefix.records["each"]["log_weight"] == -2
        assert prefix.records["each"]["status"] == "violated"
        assert start.restored(prefix.state_dict()).records == prefix.records


def test_restore_checks_attainable_states_and_clock_beyond_checksum():
    goal = docked().count(by="sample").near(1).allow().per_window(over=g.next_steps(3))
    start = GoalProgress({"visits": goal})
    progress = commit(start, True)
    previous = progress.state_dict()
    for field, invalid in (("attainable", [[2, True]]), ("attainable", [[1, False]]),
                           ("ticks", 0), ("closed", True), ("log_weight", -13)):
        state = json.loads(json.dumps(previous))
        state.pop("sha256")
        state["records"]["visits"][field] = invalid
        data = json.dumps(state, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
        state["sha256"] = sha256(data).hexdigest()
        with pytest.raises(ValueError):
            start.restored(state)
    assert progress.state_dict() == previous
