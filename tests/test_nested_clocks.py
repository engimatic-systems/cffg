"""Causal clocks and committed boundaries across several independent depths."""

from dataclasses import asdict, replace
from hashlib import sha256
import json

import jax
import pytest

from cffg import Engine, RunStatus, compile_template
from cffg.agents.structure_scoring import Candidate
from cffg.core import (
    ClockSpec, Component, EndingOf, EventSource, Execution, PortRole, Rate,
    TerminationGate, TickCursor, validate,
)
from cffg.core.compose import ComposeError, bond, compose, merge, scoped
from cffg.core.serialize import from_json, to_json

from test_clock import packet
from test_constraint_data import constraint_model
from test_goal_rolling import _windows
from test_prequential import BIT, score


def gate(duration, check=None):
    return TerminationGate((("go", duration), ("wait", 1)), check)


def forest():
    return ClockSpec((
        EventSource("report", "y"), EventSource("upper", "x"),
        EventSource("local", kind="stop", targets=("mid",)),
        EventSource("global", kind="stop"),
        EventSource("abort", copy_of="report", kind="stop", targets=("mid",), after=("upper",)),
    ), "u", (
        Component("read", ("report", "upper"), sense=Rate(5), infer=Rate(5), under="mid"),
        Component("root", gate=gate(9, "upper"), infer=EndingOf("mid")),
        Component("mid", gate=gate(3), under="root", infer=EndingOf("leaf"), after=("read",)),
        Component("leaf", gate=gate(2, "report"), under="mid"),
        Component("peer", gate=gate(7), under="root"),
    ))


def applied(spec, **changes):
    return Execution(primitive=0, options={**{k: "go" for k, _ in spec.gates}, **changes})


def restored(spec, cursor):
    record = cursor.checkpoint(spec)
    return TickCursor.restore(spec, json.loads(json.dumps(record)))


def dispositions(delivery):
    return {key: a.disposition for key, a in delivery.phases.endings}


def test_disjoint_composition_scopes_all_internals_and_rebinds_glue_readouts():
    spec = forest()
    loaded = ClockSpec.from_document(json.loads(json.dumps(spec.document())))
    assert loaded == spec and loaded.document()["version"] == 4
    other = spec.scoped(lambda n: f"two/{n}")
    gates = dict(other.gates)
    assert set(gates) == {"two/leaf", "two/mid", "two/root", "two/peer"}
    assert gates["two/leaf"].observed == "two/report"
    src = {s.name: s for s in other.sources}
    assert src["two/abort"].targets == ("two/mid",)
    assert src["two/abort"].copy_of == "two/report"
    assert src["two/abort"].after == ("two/upper",)
    mid = {c.name: c for c in other.components}["two/mid"]
    assert mid.after == ("two/read",) and mid.under == "two/root"
    assert mid.infer == EndingOf("two/leaf")
    assert other.ports == ("two/u", "two/y", "two/x")
    for c in other.components:
        c.check_filter()

    t, _ = constraint_model("table", [[0, 0], [1, 1]])
    t.clock = ClockSpec((EventSource("input", "a"),), components=(
        Component("read", ("input",)),
        Component("switch", gate=gate(2, "input"), infer="ending", outputs=("b",)),
    ))
    t.ports["b"] = replace(t.ports["b"], role=PortRole.GLUE)
    joint = compose(t, t, {"b": "b"}, name="nested")
    assert from_json(to_json(joint)).clock == joint.clock
    switches = [c for c in joint.clock.components if c.gate]
    assert all(c.outputs == ("a/b",) and c.infer == EndingOf(c.name) for c in switches)
    decision = TickCursor().stage(joint.clock, (packet("b/input", 1, 1),),
                                  execution=applied(joint.clock))
    assert decision.phases.renew == ("b/switch",)
    assert "a/switch" not in decision.phases.infer
    with pytest.raises(ComposeError, match="clock port"):
        bond(joint, "a/a", "b/a")
    t = replace(t, clock=ClockSpec(action_port="a"))
    with pytest.raises(ComposeError, match="action_port"):
        merge(t, scoped(t, "other"), "competing")


def test_bottom_up_endings_preemption_mask_and_top_down_renewal():
    spec = forest()
    ex = applied(spec)
    first = TickCursor().stage(spec, [packet("report", 1, 0)], execution=ex)
    assert first.phases.observed == ("report",)
    assert first.phases.renew == first.phases.endings == ()
    assert "read" in first.phases.infer and "mid" not in first.phases.infer
    assert first.cursor.remaining_for("leaf") == 1
    assert first.cursor.remaining_for("mid") == 2
    assert list(dict(spec.gates)["mid"].forecast([], 2, cursor=first.cursor, component="mid")) == [0, 0]
    with pytest.raises(ValueError, match="select"):
        _ = first.cursor.remaining
    live = restored(spec, first.cursor)
    second = live.stage(spec, execution=ex)
    assert dispositions(second) == {"leaf": "expired"}
    assert "mid" in second.phases.infer and "root" not in second.phases.infer
    assert second.phases.renew == ("leaf",)
    assert second.cursor.remaining_for("mid") == 1
    third = second.cursor.stage(spec, execution=ex)
    assert dispositions(third) == {"mid": "expired", "leaf": "interrupted"}
    assert third.phases.renew == ("mid", "leaf")
    assert third.cursor.remaining_for("root") == 6
    assert third.phases.ending is None
    assert restored(spec, third.cursor) == third.cursor

    # Simultaneous completions at the root and leaf beat stop and timeout.
    events = [packet("report", 2, 1), packet("upper", 2, 1), packet("local", 2, 1)]
    both = live.stage(spec, events, execution=ex)
    assert live.stage(spec, events[::-1], execution=ex) == both
    assert dispositions(both) == {"root": "completed", "mid": "interrupted",
                                  "leaf": "completed", "peer": "interrupted"}
    assert both.phases.renew == ("root", "mid", "peer", "leaf")
    assert tuple(dict(both.phases.endings)) == both.phases.renew[::-1]
    assert dict(both.phases.endings)["leaf"].checks == 2
    assert all(a.censored == (a.disposition != "completed") for _, a in both.phases.endings)
    assert restored(spec, both.cursor) == both.cursor
    assert both.cursor.stage(spec, events, execution=ex).retry
    with pytest.raises(ValueError, match="conflicting duplicate"):
        both.cursor.stage(spec, events, execution=applied(spec, peer="wait"))


def test_local_stop_copy_scheduled_parent_and_global_scope():
    spec = forest()
    ex = applied(spec)
    live = TickCursor().stage(spec, execution=ex).cursor
    local = live.stage(spec, [packet("local", 1, True)], elapsed=0)
    assert local.phases.renew == ("mid", "leaf")
    assert dispositions(local) == {"mid": "interrupted", "leaf": "interrupted"}
    assert local.cursor.can_renew(spec, "mid") and not local.cursor.can_renew(spec, "peer")
    assert local.cursor.remaining_for("root") == 8 and local.cursor.remaining_for("peer") == 6
    assert local.cursor.tick == live.tick and local.cursor.execution == ex
    assert restored(spec, local.cursor).stage(spec, local.events, elapsed=0).retry
    again = local.cursor.stage(spec, [packet("local", 1, True, seq=2)], elapsed=0)
    assert again.phases.endings == again.phases.renew == ()
    all_cut = live.stage(spec, [packet("global", 2, True)], execution=ex)
    assert list(dispositions(all_cut).values()) == ["interrupted"] * 4
    owner = packet("report", 1, 1)
    branch = TickCursor().stage(spec, [packet("abort", 1, 1, origin=owner.id), owner], execution=ex)
    assert dispositions(branch) == {"mid": "interrupted", "leaf": "completed"}
    assert branch.phases.observed == ("report",)
    delayed = TickCursor().stage(spec, [owner], execution=ex).cursor.stage(
        spec, [packet("abort", 2, 1, capture=1, origin=owner.id)], execution=ex)
    assert not delayed.phases.interrupted and not delayed.phases.endings

    # One gate plus nesting already activates both new wire versions.
    clock = ClockSpec(components=(Component("a", renew=Rate(2)),
                                  Component("b", gate=gate(2), under="a"),
                                  Component("c", renew=Rate(7), under="b")))
    assert clock.document()["version"] == 4
    assert TickCursor().checkpoint(clock)["version"] == 3
    first = TickCursor().stage(clock, execution=Execution("go", 1))
    assert first.cursor.remaining == 1
    step = restored(clock, first.cursor).stage(clock, execution=Execution("go", 0))
    assert dispositions(step) == {"b": "interrupted"}
    assert step.phases.renew == ("a", "b", "c")
    assert step.cursor.can_renew(clock, "c")


def test_invalid_structure_holds_and_inconsistent_restarts_fail_before_publication():
    a = Component("a", gate=gate(3))
    b = Component("b", gate=gate(7), under="a")
    for components in (
        (b,), (a, replace(b, under="b")), (replace(a, under="b"), b),
        (a, replace(b, infer="ending")), (a, replace(b, infer=EndingOf("nonexistent"))),
    ):
        with pytest.raises(ValueError):
            ClockSpec(components=components)
    with pytest.raises(ValueError, match="source-free"):
        Component("reading", ("x",), infer=EndingOf("a"))
    with pytest.raises(ValueError, match="target"):
        ClockSpec((EventSource("s", kind="stop", targets=("missing",)),), components=(a,))
    with pytest.raises(ValueError, match="stop"):
        EventSource("x", "x", targets=("a",))
    with pytest.raises(ValueError, match="duplicate"):
        Execution(primitive=0, options=(("a", 1), ("a", 0)))
    with pytest.raises(ValueError, match="component"):
        Execution(primitive=0, options=["ab"])
    clock = ClockSpec(components=(a, b))
    with pytest.raises(ValueError, match="ambiguous"):
        TickCursor().stage(clock, execution=replace(applied(clock), applied=1))
    for options in ({"a": 0}, {"a": 0, "b": 0, "c": 1}, {"a": 0, "b": -1}):
        with pytest.raises(ValueError):
            TickCursor().stage(clock, execution=Execution(primitive=1, options=options))
    live = TickCursor().stage(clock, execution=applied(clock)).cursor
    with pytest.raises(ValueError, match="changed option"):
        live.stage(clock, execution=applied(clock, b="wait"))
    with pytest.raises(ValueError, match="missed"):
        replace(live, tick=3).stage(clock, execution=applied(clock))
    with pytest.raises(ValueError, match="version"):
        ClockSpec.from_document({**clock.document(), "version": 3})
    for intervals in ((), live.phase.intervals[::-1], live.phase.intervals * 2,
                      (("c", live.phase.intervals[0][1]),), live.phase.intervals[:1]):
        fake = replace(live, phase=replace(live.phase, intervals=intervals))
        with pytest.raises(ValueError):
            restored(clock, fake)
    with pytest.raises(ValueError, match="interval"):
        restored(clock, replace(live, execution=applied(clock, a="wait")))
    with pytest.raises(ValueError, match="subtree"):
        restored(clock, replace(live, phase=replace(live.phase, preempted=("a",))))
    assert restored(clock, live) == live
    assert restored(clock, live.reset()) == live.reset()
    single = ClockSpec(components=(a,))
    by_name = TickCursor().stage(single, execution=applied(single)).cursor
    assert by_name.checkpoint(single)["version"] == 3
    assert restored(single, by_name) == by_name


def test_work_per_gate_in_deep_forest(monkeypatch):
    def component(i, j):
        return Component(f"{i}.{j}", gate=gate(3), under=f"{i-1}.{j}" if i else None)
    clock = ClockSpec(components=tuple(component(i, j) for i in range(10) for j in range(5)))
    calls = []
    original = TerminationGate.settle

    def count_calls(*args):
        calls.append(args[1].action)
        return original(*args)

    monkeypatch.setattr(TerminationGate, "settle", count_calls)
    cursor = TickCursor()
    for i in range(30):
        step = cursor.stage(clock, execution=applied(clock))
        cursor = step.cursor
        assert len(calls) == 50 * (i+1)
        if i % 3 == 2:
            assert tuple(dict(step.phases.endings)) == step.phases.renew[::-1]
            assert len(step.phases.renew) == 50 and len(step.phases.preempted) == 45
    assert restored(clock, cursor) == cursor


@pytest.mark.parametrize("x64,schedule", [(False, "flood"), (True, "auto")])
def test_atomic_graph_commit_and_boundary_version(x64, schedule):
    with jax.enable_x64(x64):
        t, arrays = constraint_model("table", [[0, 1], [1, 0]])
        t.clock = ClockSpec((EventSource("left", "a"), EventSource("right", "b")), components=(
            Component("top", gate=gate(2, "left"), command="a", infer=EndingOf("bottom")),
            Component("bottom", gate=gate(4, "right"), command="b", under="top"),
            Component("data", ("left", "right")),
        ))
        validate(t)
        engine = Engine(compile_template(t, arrays=arrays), schedule=schedule)
        state, cursor, ex = engine.init_state(), TickCursor(), applied(t.clock)
        start = engine.boundary(state, cursor)
        assert start.version == 2 and start.intervals == ()
        with pytest.raises(ValueError, match="stale"):
            engine.run_tick(state, cursor, 16, execution=ex, expected=replace(start, version=1))
        left = packet("left", 1, 1)
        bad = engine.run_tick(state, cursor, 16, events=[left, packet("right", 1, 1)],
                              execution=ex, expected=start)
        assert bad.result.status != RunStatus.CONVERGED
        assert bad.cursor is cursor and bad.state is state and not bad.phases.endings
        assert engine.boundary(bad).revision == start.revision
        sample = [left, packet("right", 1, 0)]
        good = engine.run_tick(state, cursor, 16, events=sample, execution=ex, expected=start)
        assert good.result.status == RunStatus.CONVERGED and good.commands == {"a": 1, "b": 0}
        receipt = engine.boundary(good)
        assert receipt.options == ex.options and receipt.preempted == ("bottom",)
        assert dict(receipt.intervals)["top"].disposition == "completed"
        assert dict(receipt.intervals)["bottom"].disposition == "interrupted"
        assert set(receipt.evidence.observed) == {"left", "right"}
        retry = engine.run_tick(good.state, restored(t.clock, good.cursor), 16, events=sample,
                                execution=ex, expected=receipt)
        assert retry.result is None and retry.cursor == good.cursor
        assert engine.boundary(retry).revision == receipt.revision
        legacy = Engine(compile_template(replace(t, clock=None), arrays=arrays))
        old = legacy.boundary(legacy.init_state(), TickCursor())
        assert old.version == 1 and not {"intervals", "options", "preempted"} & asdict(old).keys()


@pytest.mark.parametrize("version,clock_hash,cursor_hash", [
    (1, "42b89d182d182808df4b4446139b3e3ecb841c5b4c6e2880b9e406ba064ef444",
        "337ff60f768fbb77fe125901e562c3b7102f09bafa53e9996610aeab114ab8a7"),
    (2, "e955a28587d8dda6d2dc32f0aee245dd0a4619783df35498d682cc9987f22921",
        "dbfa957db3952a6435a2c212857b2bac23db07406a265bd7828214eff9892a76"),
    (3, "c6c1662d700cedd4a8dc626d21cd159d9da9bdf50ce9f9cc90886577dc1fa0bf",
        "591de278172fc13973e1996edd0fda08455cc6d0a5591e51d3b5afe7977de13c"),
])
def test_legacy_wire_bytes_and_retry_digest(version, clock_hash, cursor_hash):
    # Hash the actual JSON bytes, including order and absent defaults.
    def digest(value):
        return sha256(json.dumps(value).encode()).hexdigest()
    control = TerminationGate((("go", 2),), "s" if version == 3 else None)
    components = () if version == 1 else (Component("c", ("s",), gate=control),)
    clock = ClockSpec((EventSource("s", "x"),), "u", components)
    ex = Execution("go", 1, "wait")
    cue = packet("s", 1, 1)
    cursor = TickCursor().stage(clock, [cue], execution=ex).cursor
    assert digest(clock.document()) == clock_hash
    assert digest(cursor.checkpoint(clock)) == cursor_hash
    assert cursor.receipts[0].command == "fcfc6cd6bf2e722413e6c1c15db78897e69a19ead49693cba9d11093a71a4399"
    assert restored(clock, cursor).stage(clock, [cue], execution=ex).retry


def test_scoring_history_preserves_old_command_and_distinguishes_keyed_options():
    template, arrays = _windows(1)(past=1, steps=1)
    candidate = Candidate("track", template, arrays, measurements={"actual0": BIT})
    clock = ClockSpec((EventSource("s", "actual0"),), "applied")

    def history(clock, execution):
        tape = [dict(events=[packet("s", 1, 1)], execution=execution)]
        result = score(candidate, tape, clock, grouped=False)
        assert result.status == "converged"
        return result.checkpoint["history"]

    assert history(clock, Execution("go", 1, "wait")) == (
        "87f2d129a3f9547ef3958cceef0bbb20bb5f2339744b68168398f30709764d2b"
    )
    nested = replace(clock, components=(Component("a", ("s",), gate=gate(3)),
                                        Component("b", gate=gate(1), under="a")))
    assert history(nested, applied(nested)) != history(nested, applied(nested, b="wait"))
