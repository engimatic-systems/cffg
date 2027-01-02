"""Two coupled causes. The oracle eliminates one observation by enumeration."""

import jax
import numpy as np
import pytest
from scipy.special import expit, softmax

from cffg import Colony, Engine, RunStatus
from cffg.core import ConstraintKind, ConstraintSpec
from cffg.models.factored import _Graph
from cffg.viz.overlay import derive_schedule_overlay
from test_interior_gfe import optimize, signed


FAMILIES = ("noisy_max", "additive_logit")


def model(family, revealed=.18, *, live=True, goal=None):
    g = _Graph("shared effect")

    def node(name, kind, edges, **params):
        g.factor(name, kind, {role: (label, 2) for role, label in edges.items()},
                 param_blobs={key: g.blob(f"{name}/{key}", table) for key, table in params.items()})

    def sensor(name, out, first, second, observed):
        edges = dict(out=out, x0=first, x1=second)
        if family == "noisy_max":
            leak, trigger = (.015, .89) if observed else (.04, .94)
            cause = np.array([.01, trigger])
            node(name, family, edges, leak=np.array([1-leak, leak]),
                 causes=np.tile([1-cause, cause], 2))
            return 1-(1-leak)*np.outer(1-cause, 1-cause)
        bias, slope = (-4.5, 4.5) if observed else (-4., 6.)
        node(name, family, edges, bias=np.array([0., bias]),
             weights=np.array([[0.]*4, [0., slope, 0., slope]]))
        x, y = np.indices((2, 2))
        return expit(bias + slope*(x+y))

    obs = sensor("seen", "effect", "first", "second", True)
    output = sensor("plan", "prediction", "second", "action", False)
    inputs = {"first": revealed, "second": .18, "action": .3, "effect": 1.}
    if live:
        inputs["context"] = .35
    priors = {name: np.array([1-p, p]) for name, p in inputs.items()}
    for name, prior in priors.items():
        node(name + "_prior", "categorical", {"out": name}, statistic=prior)
    if live:
        c = np.array([[.03, .08], [.97, .92]]) if goal is None else goal
        node("goal", "matrix_cat", {"out": "prediction", "in": "context"}, matrix=c)
    else:
        c = np.array([[.05], [.95]]) if goal is None else goal
        node("goal", "categorical", {"out": "prediction"}, statistic=c[:, 0])
    template, _ = g.materialize()
    template.constraints.append(
        ConstraintSpec(ConstraintKind.P_SUBSTITUTION, "plan", (("substituted_role", "out"),)))
    if live:
        template.constraints.append(ConstraintSpec(ConstraintKind.MEAN_FIELD, "goal"))
    a = np.stack((1-output, output)).reshape(2, 4)
    evidence = priors["second"] * (priors["first"] @ obs)
    d = np.outer(evidence/evidence.sum(), priors["action"]).ravel()
    return template, g.arrays, (a, c, d, priors.get("context", np.ones(1)), evidence.sum())


def exact(a, c, d, e, evidence):
    z, w, cost = optimize(a, c, d, e)
    state = z.reshape(2, 2)
    q = dict(second=state.sum(1), action=state.sum(0), prediction=a @ z, context=w)
    priors = d.reshape(2, 2)
    backward = [q[key] / prior for key, prior in
                zip(("second", "action"), (priors.sum(1), priors.sum(0)), strict=True)]
    return q, np.linalg.det(state), cost-np.log(evidence), signed(z, w, a, c), softmax(np.log(backward), axis=1)



def check_plan(engine, result, t, ref, tol):
    a, c, d, e, evidence = ref
    state = result.require_converged()
    g, = engine.arena.gfe_groups
    plan = t.factors["plan"]
    marginal = engine.marginals(state)
    action = marginal["action"][1]
    second = marginal[plan.edges["x0"]][1]
    r = marginal["prediction"]
    exact_m, _, physical_cost, _, _ = exact(*ref)
    assert (action > .5) == (exact_m["action"][1] > .5)
    assert result.free_energies[-1] >= physical_cost-tol

    # Use the fitted observation cavity for an independent check of the
    # predictive solve even when conditional independence costs evidence.
    slots = engine.arena.message_indices
    incoming = softmax(np.asarray(state.messages)[slots(g.gather_z, 2)][0], axis=1)
    solved_d = np.outer(*incoming).ravel()
    q, covariance, _, terms, backward = exact(a, c, solved_d, e, evidence)
    reported = next(row for row in engine.fe_breakdown(state).entries if row.owner_name == "plan")
    names = ("extrinsic", "epistemic", "state_negative_entropy", "parent_negative_entropy")
    np.testing.assert_allclose([reported.components.get(key, 0.) for key in names], terms, atol=tol)
    np.testing.assert_allclose([action, second], [q["action"][1], q["second"][1]], atol=tol)
    np.testing.assert_allclose(r, q["prediction"], atol=tol)
    if g.parent_card:
        np.testing.assert_allclose(marginal["context"], q["context"], atol=tol)
    got = np.exp(state.messages[slots(g.scatter_z, 2)])[0]
    np.testing.assert_allclose(got, backward, atol=tol)
    # Invert the physical prediction to recover the joint mass. Multiplying
    # parent marginals here would force the inferred covariance to zero.
    base, u, b, both = a[1]
    p11 = (r[1]-base-(b-base)*second-(u-base)*action)/(both-u-b+base)
    np.testing.assert_allclose(p11-action*second, covariance, atol=tol)
    assert covariance < -1.e-4
    return action, exact_m["action"][1], result.free_energies[-1] - physical_cost


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("x64", [False, True])
def test_explaining_away_reverses_the_decision_and_matches_joint_planning(family, x64):
    with jax.enable_x64(x64):
        probabilities = []
        tol = 1.e-10 if x64 else 1.e-6
        for revealed in (.18, 1., 0.):
            t, arrays, ref = model(family, revealed)
            engine = Engine.from_template(t, arrays=arrays, schedule="auto" if x64 else "flood")
            overlay = derive_schedule_overlay(t, engine)
            assert {"x0", "x1", "out"} <= {ev.source_role for ev in overlay.events
                                            if ev.source_ref == "factor:plan"}
            result = engine.run(engine.init_state(), 80, tol=tol, outer_solver="auto" if x64 else "picard")
            action, target, loss = check_plan(engine, result, t, ref, 2.e-6 if x64 else 2.e-4)
            if family == "additive_logit" and revealed == .18:
                assert abs(action-target) < .05 and 0 < loss < .26
            else:
                assert abs(action-target) < 2.e-4 and abs(loss) < 2.e-4
            probabilities.append(action)
        unseen, yes, no = probabilities
        assert no < .42 and unseen < .47 and yes > .52


@pytest.mark.parametrize("family", FAMILIES)
def test_batched_failure_does_not_change_a_neighbors_decision(monkeypatch, family):
    cases = [model(family, x, goal=c)[:2] for x, c in ((1., None), (.18, None), (0., np.eye(2)))]
    options = dict(tol=1.e-8, outer_solver="compiled_trust_region")
    references = []
    for t, arrays in cases:
        engine = Engine.from_template(t, arrays=arrays)
        references.append(engine.run(engine.init_state(), 10, **options))
    assert [r.status for r in references] == [RunStatus.CONVERGED]*2 + [RunStatus.VARIATIONAL_COLLAPSE]

    def serial(*args, **kwargs):
        pytest.fail("an individual Engine run escaped the compiled batch")

    monkeypatch.setattr(Engine, "run", serial)
    for order in [(2, 0, 1), (1, 2, 0)]:
        colony = Colony()
        mapping = {colony.spawn(*cases[i]): i for i in order}
        assert len(colony.engines) == 1
        results = colony.run(10, **options)
        for member, i in mapping.items():
            got, solo = results[member], references[i]
            assert got.status is solo.status and got.inner_status is solo.inner_status
            assert got.free_energies[-1] == pytest.approx(solo.free_energies[-1], abs=2.e-7)
            if i != 2:
                np.testing.assert_allclose(got.state.messages, solo.state.messages, atol=2.e-6)


@pytest.mark.parametrize("family", FAMILIES)
def test_terminal_preference_host_replay_reserved_inputs_and_malformed_declarations(family):
    from cffg.compiler import CompileError
    from test_compiled_iteration import host

    t, arrays, ref = model(family, 1., live=False)
    engine = Engine.from_template(t, arrays=arrays, schedule="auto", reserve=True)
    state = engine.init_state()
    result = engine.run(state, 32, tol=1.e-9, outer_solver="picard")
    check_plan(engine, result, t, ref, 2.e-6)
    replay = host(engine, state, 32, tol=1.e-9)
    np.testing.assert_allclose(result.free_energies, replay.free_energies, atol=1.e-9)
    t.constraints.append(ConstraintSpec(ConstraintKind.MEAN_FIELD, "plan"))
    with pytest.raises(CompileError, match="mean_field"):
        Engine.from_template(t, arrays=arrays)
    t.constraints.pop()
    key = next(iter(t.factors["plan"].param_blobs.values()))
    broken = {**arrays, key: np.full_like(arrays[key], np.nan)}
    with pytest.raises(CompileError, match="finite|NaN|probabilit"):
        Engine.from_template(t, arrays=broken)


def test_hard_preference_distinguishes_prediction_from_model_support():
    t, arrays, _ = model("noisy_max", 1., live=False, goal=np.array([[0.], [1.]]))
    off = np.array([1., 0.])
    for leak, causes, expected in (
        (off, np.tile(off[:, None], 4), RunStatus.INFEASIBLE),
        (off, np.tile(np.eye(2), 2), RunStatus.CONVERGED),
        (arrays["plan/leak"], arrays["plan/causes"], RunStatus.VARIATIONAL_COLLAPSE),
    ):
        data = {**arrays, "plan/leak": leak, "plan/causes": causes}
        engine = Engine.from_template(t, arrays=data, reserve=True)
        result = engine.run(engine.init_state(), 32, tol=1.e-9, outer_solver="picard")
        assert result.status is expected
        if expected is RunStatus.CONVERGED:
            np.testing.assert_array_equal(engine.marginals(result.state)["prediction"], [0., 1.])
        else:
            assert np.isposinf(engine.bfe(result.state))
