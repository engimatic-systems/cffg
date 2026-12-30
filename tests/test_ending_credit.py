"""Irregular option boundaries vs an elapsed × regime × state forward/backward graph."""

import jax
import numpy as np
import pytest
from scipy.special import rel_entr, xlogy

from cffg import Learnables, RunStatus
from cffg.agents.hierarchy import Hierarchy
from cffg.core import ClockSpec, Component, EventSource, Execution, TerminationGate
from test_clock import packet
from test_context_planning import controller, preference
from test_two_rate_credit import model


def declaration(lengths):
    gate = TerminationGate(tuple((f"u{i}", length) for i, length in enumerate(lengths)), observed="check")
    return ClockSpec((EventSource("check", "reading"), EventSource("cut", kind="stop")), "applied", (
        Component("fast", ("check",)), Component("slow", after=("fast",), infer="ending", gate=gate),
    ))


def problem(dtype, lengths):
    p, t, d, b, a = model(dtype)
    b[0, 0, :, 0] = [1., 0.]
    a[:] = [[.87, .54], [.13, .46]]
    return p, t, d, b[:, np.arange(len(lengths)) % b.shape[1]], a


def ratio(x, mass):
    return np.divide(x, mass, out=np.zeros_like(x), where=mass > 0)


def entropy(p):
    return -xlogy(p, p).sum()


class Product:
    """Explicit age positions, full path operators, no rolling messages or stored reverse kernels."""

    def __init__(self, tables, lengths):
        p, t, d, b, self.a = (v.astype(float) for v in tables)
        self.eps = np.finfo(tables[0].dtype).eps
        self.lengths = lengths
        self.distribution = np.zeros((max(lengths)+1, len(p), len(d)))
        self.distribution[0] = np.outer(p, d)
        self.start = self.distribution[0].copy()
        self.alpha, self.beta = 4*b, 4*t
        self.b, self.t = b, t
        self.history, self.path = [], []
        self.pending = set()
        self.totals = {name: [0, 0, 0] for name in ("B", "T")}
        self.periods = self.checks = 0

    def add(self, owner, tick, action, q, matrix, likelihood):
        r, x = q.shape
        if owner == "T":
            operator = np.kron(matrix, np.eye(x))
        else:
            operator = np.einsum("rji,rs->rjsi", matrix, np.eye(r)).reshape(q.size, q.size)
        self.pending.add((owner, tick))
        self.totals[owner][0] += 1
        kernel = operator * np.tile(likelihood, r)[:, None]
        self.history.append((owner, tick, self.periods, action, q, matrix, kernel))

    def move(self, tick, option, primitive, y, cut):
        before = self.distribution.sum(0)
        b = self.b[:, primitive]
        l = self.a[y] if y is not None else np.ones(before.shape[1])
        self.add("B", tick, primitive, before, b, l)
        self.checks += y is not None
        self.path.append((before, b, l, y))
        previous = self.distribution
        self.distribution = np.zeros_like(previous)
        self.distribution[1:] = np.einsum("rji,ari->arj", b, previous[:-1]) * l
        self.distribution /= self.distribution.sum()
        joint = self.distribution.sum(0)
        terms = self.ledger(joint)
        deadline = self.distribution[self.lengths[option]].sum() > 0
        outcome = "completed" if y else "interrupted" if cut else "expired" if deadline else None
        if outcome:
            self.add("T", tick, None, joint, self.t, np.ones(joint.shape[1]))
        updates = self.smooth(tick, y)
        checks = self.checks
        if outcome:
            self.start = self.t @ joint
            self.distribution[:] = 0.
            self.distribution[0] = self.start
            self.path, self.checks = [], 0
            self.periods += 1
            self.b = self.alpha / self.alpha.sum(2, keepdims=True)
            self.t = self.beta / self.beta.sum(0)
        return joint, terms, outcome, checks, updates

    def ledger(self, joint):
        """Chain rule for path entropy conditioned on the final endpoint."""
        regime = joint.sum(1)
        parent = rel_entr(regime, self.start.sum(1)).sum()
        transition = sensor = conditional = 0.
        q = joint
        for before, b, likelihood, y in reversed(self.path):
            forward = b * before[:, None, :]
            reverse = ratio(forward, forward.sum(2, keepdims=True))
            pairs = reverse*q[:, :, None]
            transition -= xlogy(pairs, b).sum()
            conditional += xlogy(pairs, reverse).sum()
            if y is None:
                latent = q.sum(0) @ (-xlogy(self.a, self.a).sum(0))
                sensor += latent
                conditional -= latent
            else:
                sensor -= xlogy(q, likelihood).sum()
            q = pairs.sum(1)
        initial = -xlogy(q, ratio(self.start, self.start.sum(1, keepdims=True))).sum()
        return [parent, initial, transition, sensor, conditional, -entropy(joint), entropy(regime)]

    def smooth(self, now, y):
        """Backward likelihoods on the product operators at each actual cutoff."""
        updates = {}
        backward = np.ones(self.start.size)
        for owner, due, version, u, before, matrix, op in reversed(self.history):
            event = owner, due
            if not self.pending:
                break
            if event in self.pending:
                def pair(weights):
                    p = op * before.ravel() * weights[:, None]
                    p = (p/p.sum()).reshape(*before.shape, *before.shape)
                    return np.einsum("rjri->rji", p) if owner == "B" else np.einsum("sjrj->sr", p)
                filtered = pair(np.ones_like(backward))
                q = pair(backward)
                mass = q.sum(-2, keepdims=True)
                informative = np.any(abs(q-matrix*mass) > 64*self.eps*mass, axis=-2, keepdims=True)
                counts = np.where(informative & (y is not None), q, 0.)
                status = "committed" if counts.any() else "censored" if now-due >= 2 else "pending"
                if owner == "B":
                    self.alpha[:, u] += counts
                else:
                    self.beta += counts
                updates[event] = (version, u, status, filtered, q, counts)
                if status != "pending":
                    self.totals[owner][1 if status == "committed" else 2] += 1
                    self.pending.remove(event)
            backward = op.T @ backward
            backward /= backward.sum()
        return updates


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_options_1_to_17_and_50_match_elapsed_product(dtype, tmp_path):
    with jax.enable_x64(dtype is np.float64):
        lengths = (*range(1, 18), 50)
        tables = problem(dtype, lengths)
        _, t, _, b, _ = tables
        clock = declaration(lengths)
        priors = {"B": 4*b, "T": 4*t}
        ref = Product(tables, lengths)
        tol = 512 * np.finfo(dtype).eps

        def make():
            return controller(tables, preference(dtype), period=7, priors=priors, clock=clock)

        agent = make()
        oracle = Hierarchy.from_tables(*tables, thickness=7, clock=clock, priors=priors, credit_lag=2)
        tick = 0
        transitions = []
        for option, length in enumerate(lengths):
            for age in range(1, length+1):
                transitions.append((option, 1 if age == length and length % 3 else
                                    None if age == 1 and length > 1 else 0, False))
        transitions += [(17, None, True), (16, 0, False), (16, 1, True), (4, 1, False)]
        for option, y, cut in transitions:
            due = ref.distribution[0].sum() > 0
            assert agent.decision_due == due
            proposal = agent.propose()
            assert proposal.held == (not due)
            if not due:
                assert proposal.command == option
            tick += 1
            primitive = (tick + 3) % len(lengths)
            action = Execution(option, primitive, proposal.command)
            events = [] if y is None else [packet("check", tick, y)]
            if cut:
                events.append(packet("cut", tick, 1))
            expected = oracle.step(events=events, execution=action).require_converged()
            agent.observe(action, events=events)
            result = agent.last_filter_result
            joint, terms, outcome, checks, updates = ref.move(tick, option, primitive, y, cut)
            assert result.status is RunStatus.CONVERGED and result.ledger == expected.ledger
            assert agent.cursor == oracle.cursor and agent.cursor.execution == action
            assert result.period_complete == (outcome is not None) == agent.decision_due
            assert agent.parent_periods == ref.periods
            assert agent.cursor.phase.interval.checks == checks
            assert agent.cursor.phase.interval.disposition == outcome
            np.testing.assert_allclose(result.joint, joint, atol=tol)
            np.testing.assert_allclose(result.parent, joint.sum(1), atol=tol)
            np.testing.assert_allclose(list(vars(result.ledger).values()), terms, atol=tol, rtol=tol)
            np.testing.assert_allclose(agent.current_joint, ref.distribution.sum(0), atol=tol)
            assert len(result.credit) == len(updates)
            for row in result.credit:
                version, applied, status, filtered, smoothed, counts = updates[row.owner, row.due]
                assert (row.version, row.action, row.status) == (version, applied, status)
                for x, target in zip((row.filtered, row.smoothed, row.contribution),
                                     (filtered, smoothed, counts), strict=True):
                    np.testing.assert_allclose(x, target, atol=tol)
            assert agent.credit_totals == {key: tuple(counts) for key, counts in ref.totals.items()}
            np.testing.assert_allclose(agent.concentrations["T"], ref.beta, atol=tol)
            np.testing.assert_allclose(agent.concentrations["B"].reshape(b.shape), ref.alpha, atol=tol)
            if option in (4, 17) and agent.cursor.remaining in (0, 1):
                path = tmp_path/"rolling.npz"
                agent.checkpoint(path)
                agent = make()
                agent.restore(path)
                oracle.restore(oracle.checkpoint())
                assert agent.cursor == oracle.cursor
        assert agent.parent_periods == len(lengths)+3 and agent.tick == sum(lengths)+4


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_aborted_final_commit_and_retry_settle_one_event(dtype, tmp_path, monkeypatch):
    with jax.enable_x64(dtype is np.float64):
        lengths = (1, 2)
        tables = problem(dtype, lengths)
        _, t, _, b, _ = tables
        spec = declaration(lengths)

        def make(seed):
            return controller(tables, preference(dtype), priors={"T": 4*t, "B": 4*b},
                              select="sample", seed=seed, clock=spec)

        h, control = make(5), make(5)
        for a in (h, control):
            a.propose()
            a.observe(0, events=[packet("check", 1, 1)])
            a.propose()
            a.observe(1, events=[])
            with pytest.raises(ValueError, match="interrupt"):
                a.reset_episode()
            assert a.propose().held
        assert h.credit_totals["T"] == (1, 0, 0)
        before = h.current_joint
        events = [packet("cut", 3, 1), packet("check", 3, 1)]
        control.observe(1, events=events)
        original = Learnables.expected

        def abort_after_folding(learner, name):
            if name == "T":
                raise FloatingPointError("aborted rollover")
            return original(learner, name)

        with monkeypatch.context() as patch:
            patch.setattr(Learnables, "expected", abort_after_folding)
            with pytest.raises(RuntimeError, match="diverged"):
                h.observe(1, events=events)
        assert h.last_filter_result.status is RunStatus.DIVERGED
        assert h.tick == 2 and h.cursor.remaining == 1 and h.parent_periods == 1
        assert h.credit_totals["T"] == (1, 0, 0)
        np.testing.assert_array_equal(h.current_joint, before)
        path = tmp_path/"failed.npz"
        h.checkpoint(path)
        h = make(10)
        h.restore(path)
        with pytest.raises(ValueError, match="feedback changed"):
            h.observe(1, events=events[:1])
        h.observe(1, events=events[::-1])
        h.observe(1, events=events)
        assert h.last_filter_result.phases.interrupted
        assert h.last_filter_result.phases.ending.disposition == "completed"
        assert h.last_filter_result.ledger == control.last_filter_result.ledger
        assert h.cursor == control.cursor and h.credit_totals == control.credit_totals
        assert h.credit_totals["T"] == (2, 1, 0)
        for key, value in control.concentrations.items():
            np.testing.assert_array_equal(h.concentrations[key], value)
        h.reset_episode()
        h.checkpoint(path)
        fresh = make(99)
        fresh.restore(path)
        assert fresh.tick == 3 and fresh.parent_periods == 2 and fresh.episode_tick == 0
        assert fresh.propose().command == control.propose().command
        assert fresh.rng.bit_generator.state == control.rng.bit_generator.state


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_hundredfold_hold_keeps_only_one_interval_and_no_false_evidence(dtype, tmp_path):
    with jax.enable_x64(dtype is np.float64):
        lengths = (1, 5000)
        spec = declaration(lengths)
        p, t, d, b, a = tables = problem(dtype, lengths)
        a[:] = [[.75], [.25]]

        def make():
            return controller(tables, preference(dtype), period=3, clock=spec)

        h = make()
        path = tmp_path/"hold.npz"
        for tick in range(1, 5001):
            h.observe(1, events=[packet("check", tick, 0)])
            assert h.parent_periods == int(tick == 5000)
            if tick in (4999, 5000):
                result = h.last_filter_result
                tol = 256*np.finfo(dtype).eps
                np.testing.assert_allclose(result.parent, p, atol=tol)
                assert h.filter_energy == pytest.approx(-tick*np.log(.75), rel=tol)
                h.checkpoint(path)
                h = make()
                h.restore(path)
                assert h.cursor.phase.interval.checks == tick
                assert h.cursor.remaining == 5000 - tick and len(h.cursor.receipts) == 1
        assert h.decision_due and h.cursor.phase.interval.censored
        np.testing.assert_allclose(h.current_joint.sum(1), t @ p, atol=tol)
