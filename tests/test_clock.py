"""Evidence ownership must survive changes of schedule and process."""

from dataclasses import replace
import json

import numpy as np
import pytest
from test_constraint_data import cast_state, constraint_model
from test_goal_timing import declarations, reading
from test_plates import pixel_fragment

from cffg import Engine, RunStatus, compile_template, goals, load_bundle, save_bundle
from cffg.core import (
    ClockSpec, Event, EventId, EventSource, Execution, Expose, ModelError, PlateSpec,
    Template, TickCursor, validate,
)
from cffg.core.compose import ComposeError, bond, merge, scoped
from cffg.core.edits import SetPlateDims, apply_edits
from cffg.core.serialize import from_json, structure_hash, to_dict, to_json
from cffg.goals.timing import GoalProgress


def packet(source, tick, value, *, seq=None, capture=None, origin=None, episode=0):
    return Event(EventId(source, episode, tick if seq is None else seq),
                 tick if capture is None else capture, tick, value, origin)


def test_clock_declaration_scopes_hashes_and_round_trips(tmp_path):
    t, arrays = constraint_model("table", [[0, 1], [1, 0]])
    assert "clock" not in to_dict(t)
    a, b = EventSource("first", "a"), EventSource("second", "b", after=["first"])
    clock = ClockSpec([b, a])
    assert clock == ClockSpec((a, b))
    model = replace(t, clock=clock)
    assert structure_hash(from_json(to_json(model))) == structure_hash(model) != structure_hash(t)
    save_bundle(tmp_path / "sample.cffgz", model, arrays)
    loaded = load_bundle(tmp_path / "sample.cffgz")
    assert loaded.template.clock == clock
    assert compile_template(loaded.template, arrays=loaded.arrays).clock == clock
    other = scoped(model, "replica")
    assert set(other.clock.ports) == set(other.ports)
    joint = merge(model, other, "merged")
    assert {s.name for s in joint.clock.sources} == {"first", "second", "replica/first", "replica/second"}
    assert {s.name: s.after for s in joint.clock.sources}["replica/second"] == ("replica/first",)
    validate(joint)
    with pytest.raises(ComposeError, match="clock port"):
        bond(model, "a", "b")
    with pytest.raises(ModelError, match="DATA"):
        validate(replace(t, clock=ClockSpec(action_port="missing")))
    with pytest.raises(ValueError, match="cycle"):
        ClockSpec((replace(a, after=("second",)), b))
    with pytest.raises(ValueError, match="writers"):
        ClockSpec((a,), action_port="a")
    with pytest.raises(ValueError, match="writers"):
        ClockSpec((a, replace(b, port="a")))
    with pytest.raises(ValueError):
        ClockSpec.from_document(dict(clock.document(), version=True))


def test_host_owns_clock_across_plate_edits():
    clock = ClockSpec((EventSource("x", "pix/1/x"),))
    frag = pixel_fragment()
    t = Template("pixels", plates={"pix": PlateSpec(frag, (2,), (Expose(),))}, clock=clock)
    edited = apply_edits(t, [SetPlateDims("pix", (4,))])
    assert compile_template(edited).clock == clock
    with pytest.raises(ModelError, match="host Template"):
        validate(replace(t, plates={"pix": PlateSpec(replace(frag, clock=ClockSpec()), (2,), (Expose(),))}))


@pytest.mark.parametrize("schedule", ["flood", "auto"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_joint_conditioning_rolls_back_failure_and_counts_evidence_once(dtype, schedule):
    t, arrays = constraint_model("table", [[0, 1], [1, 0]])
    clock = ClockSpec((EventSource("a", "a"), EventSource("b", "b", kind="stop"),
                       EventSource("copy", copy_of="a"), EventSource("cancel", kind="stop")))
    engine = Engine(compile_template(replace(t, clock=clock), arrays=arrays), schedule=schedule)
    state = cast_state(engine.init_state(), dtype)
    start = TickCursor()
    left = packet("a", 1, 0)
    bad = engine.run_tick(state, start, 8, events=[left, packet("b", 1, 0)])
    assert bad.result.status is RunStatus.INFEASIBLE
    assert bad.cursor is start and bad.state is state and not bad.events
    right = packet("b", 1, 1)
    good = engine.run_tick(state, start, 8, events=[right, left, left])
    assert good.events == (left, right)
    assert good.result.status is RunStatus.CONVERGED
    assert np.isfinite(good.result.free_energies[-1])
    assert good.cursor.tick == 1
    expected = engine.run(engine.bind_data(state, {"a": 0, "b": 1}), 16)
    np.testing.assert_allclose(good.result.free_energies[-1], expected.free_energies[-1])
    for key, support in {"a": [1, 0], "b": [0, 1]}.items():
        np.testing.assert_array_equal(engine.marginals(good.state)[key], support)
    retry = engine.run_tick(good.state, good.cursor, 32, events=[right, left])
    assert retry.cursor is good.cursor and retry.state is good.state and retry.result is None
    copied = packet("copy", 1, 0, origin=left.id)
    stop = packet("cancel", 1, 1)
    echo = engine.run_tick(good.state, good.cursor, 8, events=[copied, stop], elapsed=0)
    assert echo.state is good.state and echo.cursor.tick == 1 and echo.result is None
    missing = engine.run_tick(echo.state, echo.cursor, 8, events=[packet("a", 2, None)])
    assert len(missing.events) == 1 and missing.cursor.tick == 2
    assert missing.result.status is RunStatus.CONVERGED
    empty = engine.run_tick(missing.state, missing.cursor, 8)
    assert not empty.events and empty.cursor.tick == 3
    np.testing.assert_allclose(engine.marginals(empty.state)["a"], [0.5, 0.5])


def test_lineage_and_expiry_check_payload_and_execution_before_commit():
    clock = ClockSpec((EventSource("signal", "x"), EventSource("copy", copy_of="signal"),
                       EventSource("other", "y")), action_port="u")
    action = Execution("override", np.array([0.1, 0.2]), requested="proposed")
    original = packet("signal", 1, 1)
    first = TickCursor().stage(clock, [original], execution=action)
    assert first.writes == {"x": 1, "y": None, "u": (0.1, 0.2)}
    delayed = packet("copy", 2, 1, capture=1, origin=original.id)
    independent = packet("other", 2, 1)
    second = first.cursor.stage(clock, [independent, delayed], execution=action)
    assert second.writes == {"x": None, "y": 1, "u": (0.1, 0.2)}
    assert second.cursor.execution == action
    restored = TickCursor.restore(clock, json.loads(json.dumps(second.cursor.checkpoint(clock))))
    assert restored == second.cursor
    assert restored.stage(clock, [delayed, independent], execution=action).retry
    for invalid in ([replace(delayed, value=0)], [replace(independent, origin=original.id)],
                    [packet("signal", 2, 1, capture=1)], [packet("other", 3, 1)],
                    [packet("other", 2, 1, origin=original.id)], [packet("absent", 2, 1)],
                    [packet("signal", 2, 1), packet("signal", 2, True)],
                    [packet("signal", 2, 1, seq=0)], [replace(original, value=0)]):
        with pytest.raises(ValueError):
            first.cursor.stage(clock, invalid, execution=action)
    with pytest.raises(ValueError, match="duplicate"):
        restored.stage(clock, [independent], execution=replace(action, primitive=0))
    with pytest.raises(ValueError, match="episode"):
        restored.reset().stage(clock, [delayed], execution=action)
    with pytest.raises(ValueError, match="missing applied"):
        restored.stage(clock)
    with pytest.raises(ValueError, match="unknown execution"):
        Execution(1, None)
    with pytest.raises(ValueError, match="clock"):
        restored.stage(ClockSpec())
    with pytest.raises(ValueError, match="identity"):
        TickCursor.restore(ClockSpec(), restored.checkpoint(clock))
    with pytest.raises(ValueError, match="digest"):
        TickCursor.restore(clock, dict(restored.checkpoint(clock), tick=3))


def test_watermark_survives_long_gaps_with_bounded_carry():
    clock = ClockSpec((EventSource("reading", "x"),))
    cursor = TickCursor().advance(2**34)
    for i in range(10_000):
        cursor = cursor.stage(clock, [packet("reading", cursor.tick + 1, i % 2, seq=i)]).cursor
    assert len(cursor.receipts) == 1 and len(json.dumps(cursor.checkpoint(clock))) < 1024
    for invalid in (-1, 1.5, True, np.bool_(True), 2**63, 2**63 - 1):
        with pytest.raises(ValueError):
            cursor.advance(invalid)
    with pytest.raises(ValueError, match="capture"):
        packet("reading", 1, 1, capture=2)


def test_relative_goals_on_a_shared_lifetime_tick():
    start = TickCursor().advance(1234).reset().advance(100)
    progress = GoalProgress(declarations(goals.next_steps(4)), cursor=start)
    with pytest.raises(ValueError, match="next committed"):
        progress.advance({}, cursor=start.advance(2))
    for i in range(1, 6):
        progress = progress.advance(reading(None), cursor=start.advance(i))
        progress = progress.restored(progress.state_dict(), cursor=start.advance(i))
        assert progress.ticks == i and progress.cursor.tick == start.tick + i
        assert progress.records["each"]["ticks"] == min(i, 4)
        assert progress.records["third"]["ticks"] == min(i, 3)
