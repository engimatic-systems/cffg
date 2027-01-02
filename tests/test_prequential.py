"""Proper observation scores independent of candidate free-energy ledgers."""

from dataclasses import replace
import json
import math

import jax
import numpy as np
import pytest
from scipy.special import logsumexp
from scipy.stats import norm

from cffg.agents.structure_operators import AddRegime, PruneState
from cffg.agents.structure_scoring import Candidate, Measurement, compare_predictions
from cffg.core import ClockSpec, Component, EventSource, Execution, Rate
from cffg.core.ir import LearnableSpec
from test_clock import packet
from test_gaussian_agent import window
from test_goal_rolling import _windows
from test_structure_operators import candidate as edited, mixture
from test_structure_scoring import categorical, hidden


BIT = Measurement("bit", "factory", "counting", True, ("off", "on"))
DISTANCE = Measurement("m", "lab", "lebesgue", True)
ONE = ClockSpec((EventSource("sample", "x"),))
CONTROL = ClockSpec((EventSource("sample", "actual0"),), action_port="applied")


def sequence(values, *, start=1, commands=None):
    for i, value in enumerate(values):
        event = packet("sample", start + i, value)
        if commands is None:
            yield {"events": [event]}
        else:
            yield {"events": [event], "execution": Execution("actual", commands[i], "request")}


def score(candidate, tape, clock=ONE, *, adapt=False, **options):
    return compare_predictions([candidate], tape, clock=clock, adapt=adapt, **options)[candidate.candidate_id]


def measured(c):
    return replace(c, measurements={"x": BIT})


def losses(row):
    assert row.status == "converged", row.error
    return [r.nll for r in row.terms]


@pytest.mark.parametrize("x64,schedule", [(True, "auto"), (False, "flood")])
def test_controlled_hmm_prefix_uses_only_past_and_current_primitive(x64, schedule):
    with jax.enable_x64(x64):
        t, a = _windows(1, dtype=np.float64 if x64 else np.float32)(past=1, steps=1)
        c = Candidate("base", t, a, measurements={"actual0": BIT})
        alt = replace(c, candidate_id="alt", arrays=dict(a, A=a["A"][::-1].copy()))
        values, commands = [0, 1, None, 0, 1], [1, 1, 0, 0, 1]
        tape = list(sequence(values, commands=commands))
        scores = compare_predictions([c, alt], tape, clock=CONTROL, adapt=False, schedule=schedule)
        for model in (c, alt):
            r = scores[model.candidate_id]
            q, expected = a["d"].astype(float), []
            for y, u in zip(values, commands, strict=True):
                q = a["B"][u] @ q
                if y is None:
                    expected.append(None)
                    continue
                q *= model.arrays["A"][y]
                expected.append(-math.log(q.sum()))
                q /= q.sum()
            assert losses(r) == pytest.approx(expected, abs=2e-5)
            assert not r.approximation
            assert r.total_nll == pytest.approx(math.fsum(x for x in expected if x is not None), abs=3e-5)
            alone = score(model, tape, CONTROL, schedule=schedule, grouped=False)
            assert losses(alone) == pytest.approx(expected, abs=2e-5)
            changed = score(model, tape[:2] + list(sequence([1], start=3, commands=[1])), CONTROL)
            assert losses(changed)[:2] == pytest.approx(expected[:2], abs=2e-5)
            prefix = score(model, tape[:2], CONTROL, schedule=schedule)
            continued = score(model, tape[2:], CONTROL, schedule=schedule,
                              resume={model.candidate_id: json.loads(json.dumps(prefix.checkpoint))})
            assert losses(continued) == pytest.approx(expected[2:], abs=2e-5)
            assert continued.checkpoint == r.checkpoint


@pytest.mark.parametrize("x64", [False, True])
def test_kalman_innovation_density_through_applied_affine_control(x64):
    with jax.enable_x64(x64):
        t, a = window(False)
        c = Candidate("state", t, a, measurements={"reading": DISTANCE})
        clock = ClockSpec((EventSource("sample", "reading"),))
        commands, values = [[.3], [-.25], [1.]], [[.2], None, [.7]]
        observations = [y[0] if y is not None else None for y in values] if x64 else values
        r = score(c, sequence(observations, commands=commands), clock, grouped=False)
        m, cov = a["m"], a["P"]
        expected = []
        for u, y in zip(commands, values, strict=True):
            m = a["A"] @ m + a["b"] + a["B"] @ u
            cov = a["A"] @ cov @ a["A"].T + a["Q"]
            if y is None:
                expected.append(None)
                continue
            s = (a["H"] @ cov @ a["H"].T + a["R"]).item()
            delta = y[0] - (a["H"] @ m + a["z"]).item()
            expected.append(.5 * (math.log(2 * math.pi * s) + delta**2/s))
            gain = cov @ a["H"].T / s
            m = m + gain[:, 0] * delta
            cov = cov - gain @ a["H"] @ cov
        assert losses(r) == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("x64", [False, True])
def test_mixture_with_measurement_noise_and_zero_weight_branch(x64):
    with jax.enable_x64(x64):
        p = np.array([.25, .75, 0.])
        means = np.array([-3., 1., 6.])
        model = mixture(p, means, gaussian=True)
        c = Candidate("mix", *model, measurements={"sensor": DISTANCE})
        clock = ClockSpec((EventSource("sample", "sensor"),))
        y = [[-.25], [6.], [-3.5]]
        expected = [-logsumexp(np.log(p[:2]) + norm.logpdf(v, means[:2], np.sqrt(1.125))) for v in y]
        actual = score(c, sequence(y), clock, tol=1e-5)
        assert losses(actual) == pytest.approx(expected, rel=4e-6)
        assert "mixture" in actual.approximation[0]


def test_learn_after_the_score_and_resume_a_fresh_checkpoint():
    c = measured(categorical("p", [.5, .5], learned=True))
    fixed = score(c, sequence([1, 1]))
    np.testing.assert_allclose(losses(fixed), [np.log(2)]*2)
    prefix = score(c, sequence([1, None]), adapt=True)
    assert losses(prefix) == pytest.approx([np.log(2), None])
    checkpoint = json.loads(json.dumps(prefix.checkpoint))
    result = score(c, sequence([1], start=3), adapt=True, resume={"p": checkpoint})
    assert losses(result) == pytest.approx([np.logaddexp(0, -1.)])
    assert result.checkpoint == score(c, sequence([1, None, 1]), adapt=True).checkpoint
    np.testing.assert_array_equal(c.priors["p"], [1, 1])
    assert score(c, sequence([1])).total_nll == pytest.approx(math.log(2))


def test_finite_tail_survives_rollover_and_json_below_probability_range():
    with jax.enable_x64(False):
        t, a = _windows(1, dtype=np.float32)(past=1, steps=1)
        a["A"] = np.array([[1., 1e-10], [0., 1.]], dtype=np.float32)
        a["B"] = np.stack([np.eye(2, dtype=np.float32)]*2)
        c = Candidate("rare", t, a, measurements={"actual0": BIT})
        tape = list(sequence([0]*5 + [1], commands=[0]*6))
        prefix = score(c, tape[:-1], CONTROL, tol=1e-5)
        tail = score(c, tape[-1:], CONTROL, tol=1e-5,
                     resume={"rare": json.loads(json.dumps(prefix.checkpoint))})
        whole = score(c, tape, CONTROL, tol=1e-5)
        assert losses(tail) == losses(whole)[-1:]
        assert whole.total_nll == pytest.approx(-math.log(.4e-50), abs=2e-5)
        assert tail.checkpoint == whole.checkpoint
        from cffg.core.clock import _digest
        tampered = json.loads(json.dumps(prefix.checkpoint))
        tampered["prior"]["initial"]["log"][1][0] = 5.
        del tampered["digest"]
        tampered["digest"] = _digest(tampered)
        with pytest.raises(ValueError, match="checkpoint"):
            score(c, tape[-1:], CONTROL, resume={"rare": tampered})


def test_held_input_is_context_only_until_explicitly_removed():
    t, a = _windows(2)(past=1, steps=1)
    c = Candidate("joint", t, a, measurements=dict.fromkeys(("actual0", "actual1"), BIT))
    clock = ClockSpec((EventSource("sample", "actual0"), EventSource("slow", "actual1")), "applied",
                      (Component("fast", ("sample",), mode="absent"),
                       Component("background", ("slow",), mode="held")))
    tape = list(sequence([1, 0, 1], commands=[0, 0, 0]))
    tape[0]["events"].append(packet("slow", 1, 1))
    tape[2]["events"].append(packet("slow", 3, None))
    p, A, B = a["d"], a["A"], a["B"][0]
    expected = []
    for i, value in enumerate([1, 0, 1]):
        p = B @ p
        if i == 1:
            p *= A[1]
            p /= p.sum()
        p *= A[value]
        expected.append(-math.log(p.sum()))
        p /= p.sum()
        if i == 0:
            p *= A[1]
            expected.append(-math.log(p.sum()))
            p /= p.sum()
    r = score(c, tape, clock)
    assert losses(r) == pytest.approx([*expected, None])
    prefix = score(c, tape[:1], clock)
    suffix = score(c, tape[1:], clock, resume={"joint": json.loads(json.dumps(prefix.checkpoint))})
    assert losses(suffix) == losses(r)[2:]
    assert suffix.checkpoint == r.checkpoint


def test_hidden_prior_learns_from_an_uncontrolled_reading_but_not_its_absence():
    c = measured(hidden("p", [.5, .5], [[.8, .2], [.2, .8]]))
    c.template.learnables["p"] = LearnableSpec("p", "dirichlet", ("p",))
    c = replace(c, priors={"p": np.ones(2)})
    prefix = score(c, sequence([1]), adapt=True)
    absent = score(c, sequence([1, None]), adapt=True)
    assert prefix.checkpoint["learning"] == absent.checkpoint["learning"]
    assert losses(score(c, sequence([1, None, 1]), adapt=True))[-1] < np.log(2)


def test_pending_statistics_survive_a_cut_before_publication():
    t, a = _windows(1, learn=("A", "B"))(past=1, steps=1)
    t.clock = replace(CONTROL, components=(Component("fast", ("sample",)),
                      Component("estimator", learn=Rate(2), parameters=("A", "B"))))
    c = Candidate("learn", t, a, priors={k: 8*a[k] for k in ("A", "B")}, measurements={"actual0": BIT})
    tape = list(sequence([1, 0, 0], commands=[1, 0, 0]))
    prefix = score(c, tape[:1], t.clock, adapt=True)
    fixed = score(c, tape, t.clock)
    whole = score(c, tape, t.clock, adapt=True)
    suffix = score(c, tape[1:], t.clock, adapt=True,
                   resume={"learn": json.loads(json.dumps(prefix.checkpoint))})
    assert losses(whole)[:2] == pytest.approx(losses(fixed)[:2])
    assert losses(whole)[2] != pytest.approx(losses(fixed)[2])
    assert losses(suffix) == losses(whole)[1:]
    assert suffix.checkpoint == whole.checkpoint
    with pytest.raises(ValueError, match="unpublished"):
        score(c, tape[1:], t.clock, resume={"learn": prefix.checkpoint})


def test_joint_sensor_score_reports_the_projection_across_a_switching_boundary():
    from test_regime_control import regime_window
    t, a = regime_window(False)
    c = Candidate("sensor", t, a, measurements={"reading": DISTANCE})
    clock = ClockSpec((EventSource("sample", "reading"),), "applied")
    tape = list(sequence([[.1], [.2]], commands=[[.5], [.3]]))
    whole = score(c, tape, clock)
    assert "factorized boundary" in whole.approximation
    prefix = score(c, tape[:1], clock)
    suffix = score(c, tape[1:], clock, resume={"sensor": json.loads(json.dumps(prefix.checkpoint))})
    assert losses(suffix) == pytest.approx(losses(whole)[1:])
    assert suffix.checkpoint == whole.checkpoint


def test_revealing_stop_is_scored_once_before_its_echo():
    t, arrays = _windows(2)(past=1, steps=1)
    arrays["A"] = np.eye(2)
    c = Candidate("joint", t, arrays, measurements=dict.fromkeys(("actual0", "actual1"), BIT))
    clock = ClockSpec((EventSource("ack", "actual1", kind="stop"),
                       EventSource("sample", "actual0", after=("ack",)),
                       EventSource("echo", copy_of="sample")), action_port="applied")
    ack, sample = packet("ack", 1, True), packet("sample", 1, 1)
    echo = packet("echo", 1, 1, origin=sample.id)
    step = dict(events=[sample, ack], execution=Execution("override", 0))
    rows = score(c, [step, step, dict(events=[echo], elapsed=0)], clock)
    expected = -math.log((arrays["B"][0] @ arrays["d"])[1])
    assert losses(rows) == pytest.approx([expected, 0., 0.], abs=1e-12)
    assert [r.source for r in rows.terms] == ["ack", "sample", "echo"]
    assert rows.terms[-1].copy
    with pytest.raises(ValueError, match="lineage"):
        score(c, [step, dict(events=[replace(echo, value=0)], elapsed=0)], clock)
    with pytest.raises(ValueError, match="revealing stops"):
        score(c, [step], replace(clock, sources=(*clock.sources, EventSource("silent", kind="stop"))))


def test_fixed_add_and_prune_reverse_on_new_data():
    parent = mixture(np.array([1., 0.]), np.array([0., -2.]), gaussian=True)
    grown = edited(parent, AddRegime("z", np.array([8.]), np.array([[.5]]), .5, -4.))
    pruned = edited(grown, PruneState("z", 2))
    models = [Candidate(k, *m, measurements={"sensor": DISTANCE})
              for k, m in zip(("base", "grown", "pruned"), (parent, grown, pruned), strict=True)]
    clock = ClockSpec((EventSource("sample", "sensor"),))

    def evaluate(values):
        results = compare_predictions(models, sequence([[v] for v in values]), clock=clock, adapt=False)
        for row in results.values():
            assert row.status == "converged", row.error
        assert results["pruned"].total_nll == pytest.approx(results["base"].total_nll)
        return results["grown"].total_nll - results["pruned"].total_nll

    assert evaluate([.2, -.1, .05, .5]) > 0
    assert evaluate([.2, 8.2, .05, 7.8]) < 0


@pytest.mark.parametrize("schedule", ["auto", "flood"])
def test_loopy_normalized_law_is_labeled_and_zero_mass_is_not_a_failed_solve(schedule):
    loop = measured(hidden("loop", [.5, .5], [[.2, .7], [.8, .3]], loop=True))
    dead = measured(categorical("dead", [1., 0.]))
    rows = compare_predictions([loop, dead], sequence([1, None]), clock=ONE, adapt=False, schedule=schedule)
    assert rows["dead"].status == "zero_probability" and rows["dead"].total_nll == np.inf
    assert rows["dead"].checkpoint["cursor"]["tick"] == 0
    assert rows["loop"].approximation == ("loopy messages",)
    reverse = score(loop, sequence([0]), schedule=schedule)
    assert np.exp(-rows["loop"].total_nll) + np.exp(-reverse.total_nll) == pytest.approx(1.)
    failed = score(loop, sequence([1]), schedule="flood", n_iters=0)
    assert failed.status == "budget_exhausted" and failed.total_nll is None
    assert not failed.terms


def test_measurement_guards_and_cross_model_prefix_checks():
    c = measured(categorical("p", [.5, .5]))
    for other in (replace(BIT, units="other"), replace(BIT, labels=("on", "off")),
                  replace(BIT, calibration="changed"), replace(BIT, base_measure="lebesgue"),
                  replace(BIT, normalizer_known=False)):
        peer = replace(c, candidate_id="q", measurements={"x": other})
        with pytest.raises(ValueError, match="measure|normalizer"):
            compare_predictions([c, peer], sequence([1]), clock=ONE, adapt=False)
    with pytest.raises(ValueError, match="adaptive"):
        score(c, sequence([1]), adapt=None)
    with pytest.raises(ValueError, match="each transition"):
        score(c, [{"elapsed": 2}])
    for bad in ({}, {"version": 0}, {"digest": "bad"}):
        with pytest.raises(ValueError, match="checkpoint"):
            score(c, sequence([1]), resume={"p": bad})
    peer = replace(c, candidate_id="q")
    snapshots = {"p": score(c, sequence([1])).checkpoint, "q": score(peer, sequence([0])).checkpoint}
    with pytest.raises(ValueError, match="common cutoff"):
        compare_predictions([c, peer], sequence([1], start=2), clock=ONE, adapt=False, resume=snapshots)


def test_a_failed_update_cannot_publish_half_a_score_or_mutate_the_original(monkeypatch):
    from cffg.vm.learn import Learnables
    c = measured(categorical("p", [.5, .5], learned=True))
    prior = score(c, sequence([1]), adapt=True).checkpoint
    copy = json.dumps(prior, sort_keys=True)
    original = Learnables.accumulate

    def fail(self, *args, **kwargs):
        original(self, *args, **kwargs)
        raise ValueError("posterior rejected after staging")

    with monkeypatch.context() as fault:
        fault.setattr(Learnables, "accumulate", fail)
        row = score(c, sequence([0], start=2), adapt=True, resume={"p": prior})
    assert row.status == "invalid" and not row.terms
    assert row.total_nll is None and row.checkpoint == prior
    assert json.dumps(prior, sort_keys=True) == copy
    again = score(c, sequence([0], start=2), adapt=True, resume={"p": row.checkpoint})
    assert again.checkpoint == score(c, sequence([1, 0]), adapt=True).checkpoint


@pytest.mark.slow
@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_hundred_fold_trace_and_changed_order(dtype):
    with jax.enable_x64(dtype is np.float64):
        t, arrays = _windows(1, dtype=dtype)(past=1, steps=1)
        c = Candidate("model", t, arrays, measurements={"actual0": BIT})
        values, cmds = [1, 1, 0, 0]*100, [0, 1, 1, 0]*100
        r = score(c, sequence(values, commands=cmds), CONTROL, tol=1e-5)
        assert len(losses(r)) == 400 and np.isfinite(r.total_nll)
        swapped = values.copy()
        swapped[0], swapped[2] = swapped[2], swapped[0]
        other = score(c, sequence(swapped, commands=cmds), CONTROL, tol=1e-5, grouped=False)
        assert other.total_nll != pytest.approx(r.total_nll)
        assert len(json.dumps(other.checkpoint)) < 2048


@pytest.mark.parametrize("grouped", [True, False])
def test_remote_control_cannot_teach_an_unobserved_hidden_prior(grouped):
    from cffg import Engine, Learnables
    from cffg.core import TickCursor
    from cffg.core.compose import merge, scoped

    local = hidden("local", [.5, .5], [[.8, .2], [.2, .8]])
    local.template.learnables["p"] = LearnableSpec("p", "dirichlet", ("p",))
    motor = categorical("motor", [.5, .5], learned=True)
    t = merge(local.template, scoped(motor.template, "move"), "pair")
    t.clock = ClockSpec(ONE.sources, "move/x", (Component("read", ("sample",)),
                        Component("stats", learn=Rate(), parameters=("p", "move/p"))))
    c = Candidate("both", t, {**local.arrays, "move/p": motor.arrays["p"]},
                  {k: np.ones(2) for k in t.clock.parameters}, {"x": BIT})
    tape = list(sequence([None, 1], commands=[1, 1]))
    engine = Engine.from_template(t, arrays=c.arrays)
    learner = Learnables(engine, c.priors)
    before = engine.run_tick(engine.init_state(), TickCursor(), 10, learner=learner, **tape[0])
    np.testing.assert_array_equal(before.learner.params["p"]["alpha"], [1., 1.])
    after = engine.run_tick(before.state, before.cursor, 10, learner=before.learner, **tape[1])
    np.testing.assert_allclose(after.learner.params["p"]["alpha"], [1.2, 1.8])
    np.testing.assert_array_equal(after.learner.params["move/p"]["alpha"], [1., 3.])
    prefix = score(c, tape[:1], t.clock, adapt=True, grouped=grouped)
    suffix = score(c, tape[1:], t.clock, adapt=True, grouped=grouped, resume={"both": prefix.checkpoint})
    assert losses(suffix) == pytest.approx([math.log(2)])
    assert suffix.checkpoint["learning"] == {
        k: [v.dtype.str, v.tolist()] for k, v in after.learner.state_dict().items()
    }
