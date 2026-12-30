"""Earned D16 statistics against a single history with explicit regime transitions."""

import jax
import numpy as np
import pytest

from cffg import Learnables, RunStatus
from cffg.agents.hierarchy import Hierarchy
from cffg.core import Event, EventId, Execution

from test_delayed_credit import COPY, HOLD, PROBE, enumerate_paths, problem, rollout
from test_hierarchy import tables


def packet(tick, action, observation, requested=0):
    return dict(events=[Event(EventId("reading", 0, tick), tick, tick, observation)],
                execution=Execution(action, action, requested))


def equal_snapshot(left, right):
    assert left.keys() == right.keys()
    for name in left:
        np.testing.assert_array_equal(left[name], right[name], err_msg=name)


def model(dtype):
    p, t, d, b, _ = tables(dtype)
    # Different applied commands in each regime, with a completely observed fast state.
    b = np.stack([b, b[:, ::-1, :]], axis=1)
    return p, t, d, b, np.eye(2, dtype=dtype)


def expanded(start, history, emission, schedule):
    """Every actual transition gets a separate selector, even at the same boundary."""
    r, x = start.shape
    tables, tape = [], []
    for k, y in history:
        if k.ndim == 2:
            table = np.kron(k, np.eye(x))
        else:
            table = np.einsum("rji,rs->rjsi", k, np.eye(r)).reshape(r*x, r*x)
        tape.append((0, len(tables), y))
        tables.append(table)
    q, counts, _, f = rollout(start.reshape(1, -1), np.asarray([tables], dtype=start.dtype),
                              np.tile(emission, r), tape, schedule)
    pairs = []
    for (k, _), joint in zip(history, counts[0], strict=True):
        pair = joint.reshape(r, x, r, x)
        pairs.append(np.einsum("sjrj->sr", pair) if k.ndim == 2 else np.einsum("rjri->rji", pair))
    return q.reshape(r, x), pairs, f


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
@pytest.mark.parametrize("cue", ("immediate", "later", "missing"))
def test_same_window_versions_and_realized_updates_as_explicit_unrolling(dtype, cue):
    with jax.enable_x64(dtype is np.float64):
        p, t, d, b, a = model(dtype)
        alpha, beta = 4*b.astype(float), 4*t.astype(float)
        agent = Hierarchy.from_tables(p, t, d, b, a, thickness=2, credit_lag=2,
                                      priors={"B": alpha, "T": beta})
        start = boundary = p[:, None] * d
        history, tape = [], []
        tol = 128*np.finfo(dtype).eps
        completed_fe = 0.
        tape0 = [(1, 0), (0, 1), (1, 0 if cue == "immediate" else None)]
        if cue != "immediate":
            tape0.append((1, 1 if cue == "later" else None))
        for tick, (u, y) in enumerate(tape0, 1):
            args = packet(tick, u, y, 1-u)
            saved = agent.checkpoint()
            prediction = agent.preview(**args).require_converged()
            assert not prediction.credit
            equal_snapshot(saved, agent.checkpoint())
            result = agent.step(**args).require_converged()
            np.testing.assert_array_equal(result.joint, prediction.joint)
            tape.append((1-u, u, y))
            history.append((b[:, u], y))
            reference = enumerate_paths(boundary, b, a, tape)
            np.testing.assert_allclose(list(vars(result.ledger).values()), reference[3], atol=tol)
            for schedule in ("flood", "two_pass"):
                q, pairs, cost = expanded(start, history, a, schedule)
                np.testing.assert_allclose(q, result.joint, atol=tol)
                np.testing.assert_allclose(cost, completed_fe + result.free_energy, atol=tol)
            # The full unrolling conditions each event at its first informative cutoff.
            if y is not None:
                alpha[:, u] += pairs[-1]
                if tick > 2:
                    beta += pairs[2]
                    if tick == 4:
                        alpha[:, 1] += pairs[3]
            np.testing.assert_allclose(agent.concentrations["B"].reshape(b.shape), alpha, atol=tol)
            np.testing.assert_allclose(agent.concentrations["T"], beta, atol=tol)
            if tick == 2:
                assert agent.credit_totals["T"] == (1, 0, 0)
                assert result.credit[-1].status == "pending"
                boundary = t @ q
                np.testing.assert_allclose(agent.current_joint, boundary, atol=tol)
                history.append((t, None))
                b = (alpha / alpha.sum(axis=2, keepdims=True)).astype(dtype)
                completed_fe += result.free_energy
                tape = []
            if tick > 2:
                record, = (c for c in result.credit if c.owner == "T" and c.due == 2)
                assert record.cutoff == tick and record.version == 0
                assert record.status == ("committed" if y is not None else
                                         "pending" if tick == 3 else "censored")
                np.testing.assert_allclose(record.smoothed, pairs[2], atol=tol)
                np.testing.assert_allclose(record.filtered, t * result_at_two[None], atol=tol)
            else:
                result_at_two = q.sum(1)
            assert agent.step(**args) is None
        if cue == "immediate":
            assert agent.credit_totals == {"B": (3, 3, 0), "T": (1, 1, 0)}
            assert agent.child_ticks == 3 and agent.parent_periods == 1
        elif cue == "later":
            assert agent.credit_totals == {"B": (4, 4, 0), "T": (2, 1, 0)}
        else:
            assert agent.credit_totals == {"B": (4, 2, 0), "T": (2, 0, 1)}


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_missing_destination_restarts_before_informative_copy_and_failed_sibling(dtype, tmp_path, monkeypatch):
    with jax.enable_x64(dtype is np.float64):
        start, b, a = problem(dtype)
        def build(strength=2):
            return Hierarchy.from_tables(start.sum(1), np.ones((1, 1), dtype=dtype), start[0], b, a,
                                         thickness=2, priors={"B": strength*b, "A": 10*a})
        h = build()
        first = h.step(**packet(1, PROBE, None, HOLD)).require_converged()
        assert first.credit[-1].status == "pending"
        assert h.credit_totals == {"A": (1, 0, 1), "B": (1, 0, 0)}
        np.testing.assert_array_equal(h.concentrations["A"], 10*a)
        np.testing.assert_array_equal(h.concentrations["B"], 2*b[0])
        initial = h.checkpoint()
        fresh = build()
        fresh.restore(initial)
        with pytest.raises(ValueError, match="artifact"):
            build(4).restore(initial)
        h.save_bundle(tmp_path/"learn.zip")
        loaded = Hierarchy.load_bundle(tmp_path/"learn.zip")
        args = packet(2, COPY, 1)
        for key in ("active:B", "frame0:reverse", "credit", "cursor"):
            with pytest.raises(ValueError, match="digest"):
                fresh.restore(dict(initial, **{key: np.array(0)}))
        for agent in (fresh, loaded):
            equal_snapshot(initial, agent.checkpoint())
            assert agent.step(**args, parent_budget=0).status is RunStatus.BUDGET_EXHAUSTED
            equal_snapshot(initial, agent.checkpoint())
            original = Learnables._fold
            def fail_after_sensor(self, plan, *args, **kwargs):
                if plan.name == "B":
                    raise FloatingPointError()
                return original(self, plan, *args, **kwargs)
            with monkeypatch.context() as m:
                m.setattr(Learnables, "_fold", fail_after_sensor)
                assert agent.step(**args).status is RunStatus.DIVERGED
            equal_snapshot(initial, agent.checkpoint())
        expected = h.step(**args).require_converged()
        for agent in (fresh, loaded):
            result = agent.step(**args).require_converged()
            assert result.ledger == expected.ledger
            np.testing.assert_array_equal(result.joint, expected.joint)
            assert agent.cursor == h.cursor
            assert agent.step(**args) is None
            equal_snapshot(h.checkpoint(), agent.checkpoint())
            np.testing.assert_array_equal(agent.preview(**packet(3, PROBE, 1)).joint,
                                          h.preview(**packet(3, PROBE, 1)).joint)
        earned, = (c for c in expected.credit if c.due == 1)
        assert (earned.status, earned.action, earned.cutoff) == ("committed", PROBE, 2)
        tol = 32*np.finfo(dtype).eps
        np.testing.assert_allclose(earned.filtered[0, :, 0], [.5, .5], atol=tol)
        np.testing.assert_allclose(earned.smoothed[0, :, 0], [.1, .9], atol=tol)
        delta = h.concentrations["B"] - 2*b[0]
        np.testing.assert_allclose(delta[PROBE, :, 0], [.1, .9], atol=tol)
        np.testing.assert_array_equal(delta[[HOLD, COPY]], 0.)
        np.testing.assert_allclose(h.concentrations["A"] - 10*a, [[0., 0.], [.1, .9]], atol=tol)
        assert expected.free_energy == pytest.approx(np.log(2), abs=tol)


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_correlated_source_odds_do_not_supply_destination_evidence(dtype):
    with jax.enable_x64(dtype is np.float64):
        p, t, d, b, a = model(dtype)
        b[:, 0] = np.eye(2)
        b[:, 1] = np.eye(2)[:, :, None]
        h = Hierarchy.from_tables(p, t, d, b, tables(dtype)[-1], thickness=2, priors={"T": 4*t})
        for i in (1, 2):
            h.step(**packet(i, 1, None)).require_converged()
        record, = h.step(**packet(3, 0, 1)).require_converged().credit
        assert np.max(np.abs(record.smoothed - record.filtered)) > .01
        assert record.status == "censored"
        np.testing.assert_array_equal(h.concentrations["T"], 4*t)
        np.testing.assert_array_equal(record.contribution, 0.)


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_bounded_missing_or_vacuous_history_no_training_and_impossible_rollback(dtype):
    with jax.enable_x64(dtype is np.float64):
        p, t, d, b, a = tables(dtype)
        a[:] = .5
        priors = {"T": 4*t, "B": 4*b}
        for period in (2, 20, 200):
            h = Hierarchy.from_tables(p, t, d, b, a, thickness=period, priors=priors)
            for i in range(period+2):
                result = h.step(None if i < period else 1).require_converged()
                assert len(h._state.learning.frames) <= 2
                for record in result.credit:
                    assert record.status != "committed"
            np.testing.assert_allclose(result.free_energy, 2*np.log(2), atol=128*np.finfo(dtype).eps)
            np.testing.assert_array_equal(h.concentrations["T"], 4*t)
            np.testing.assert_array_equal(h.concentrations["B"], 4*b)
            h.restore(h.checkpoint())
        start, b, _ = problem(dtype)
        h = Hierarchy.from_tables(start.sum(1), np.ones((1, 1), dtype), start[0], b, np.eye(2, dtype=dtype),
                                  thickness=2, priors={"B": b})
        before = h.checkpoint()
        assert h.step(**packet(1, COPY, 1)).status is RunStatus.INFEASIBLE
        with pytest.raises(ValueError, match="primitive"):
            h.step(**packet(1, 4, 1))
        equal_snapshot(before, h.checkpoint())


def test_frozen_active_table_and_credit_history_survive_midperiod_resume():
    p, t, d, b, a = model(np.float64)
    def build():
        return Hierarchy.from_tables(p, t, d, b, a, thickness=3, priors={"B": b, "T": t}, credit_lag=3)
    h = build()
    for i in range(1, 9):
        args = packet(i, i%2, 1 if i%3 == 1 else None)
        restored = build()
        restored.restore(h.checkpoint())
        original = h.step(**args).require_converged()
        resumed = restored.step(**args).require_converged()
        assert original.ledger == resumed.ledger
        equal_snapshot(h.checkpoint(), restored.checkpoint())
        resumed.joint.fill(0)
        for c in resumed.credit:
            c.filtered.fill(0)
        equal_snapshot(h.checkpoint(), restored.checkpoint())
    with pytest.raises(ValueError, match="means"):
        Hierarchy.from_tables(p, t, d, b, a, thickness=2, priors={"T": t[::-1]})
    with pytest.raises(ValueError, match="lag"):
        Hierarchy.from_tables(p, t, d, b, a, thickness=2, priors={"T": t}, credit_lag=-1)
