"""A single native unroll of the realized path and conditional planning regions."""

from dataclasses import replace

import jax
import numpy as np
import pytest
from scipy.special import logsumexp, rel_entr, softmax

from cffg import Engine, Learnables, RollingAgent, RunStatus, compile_template
from cffg.agents.hierarchy import Hierarchy
from cffg.agents.hierarchy_model import canonical_model, preference_window
from cffg.core import BlobRef, FactorSpec, PortRole, PortSpec, VariableSpec
from cffg.core.compose import merge, scoped
from cffg.models.rollout import build_rollout

from test_delayed_credit import enumerate_paths
from test_interior_gfe import facing
from test_two_rate_credit import model, packet


def preference(dtype):
    return np.array([[.9, .1], [.1, .9]], dtype), np.array([[.85, .12], [.15, .88]], dtype)


def controller(tables, goals, *, period=2, priors=None, clock=None, **options):
    levels = canonical_model(*tables, period, learn=priors or (), credit_lag=2, clock=clock)
    return RollingAgent.from_templates(
        slow=levels[:3], filter=levels[3:], plan=preference_window(tables[-1], *goals),
        priors=priors, **options,
    )


def unrolled(start, history, a, b, c, e):
    """Retain an untouched evidence path. Each candidate has its own copy of
    that entire path, clamped to a regime, so no planning reply trains it.
    """
    nr, x = start.shape
    size, n = start.size, len(history)
    moves = []
    data = {}
    for i, (k, y) in enumerate(history, 1):
        moves.append(np.kron(k, np.eye(x)) if k.ndim == 2 else
                     np.einsum("rji,rs->rjsi", k, np.eye(nr)).reshape(size, size))
        data.update({f"obs{i}": y, f"act{i}": i-1})
    prefix, physical = build_rollout(
        "path", steps=n, past=n, d=start.ravel(), A=np.tile(a, nr),
        c=np.full(len(a), 1/len(a)), e=np.full(n, 1/n), Bs=np.asarray(moves, dtype=start.dtype))
    prefix.agent = None
    graph = scoped(prefix, "actual")
    arrays = {"actual/"+k: v for k, v in physical.items()}
    readings = {"actual/"+k: v for k, v in data.items()}
    for r, u in np.ndindex(b.shape[:2]):
        # Branch out of the joint endpoint, observe its regime and take one
        # candidate motion. Neither the source marginal nor d[r,u] is supplied.
        name = f"r{r}u{u}"
        plan, points = facing(a, c, np.full(x, 1/x), e[:, r])
        del plan.blobs["d"], points["d"]
        points.update(project=np.repeat(np.eye(nr, dtype=a.dtype), x, axis=1),
                      motion=np.hstack(b[:, u]))
        plan.blobs.update({k: BlobRef(k, k+".npy") for k in ("project", "motion")})
        plan.variables.update({v: VariableSpec(v, card) for v, card in
                               (("source", size), ("boundary", size), ("which", nr))})
        plan.ports["context"] = PortSpec("context", "which", PortRole.DATA)
        path = scoped(prefix, "past")
        end = path.ports.pop("past/horizon").variable
        plan.factors.update(
            fork=FactorSpec("fork", "equality", {"a": end, "b": "boundary", "c": "source"}),
            clamp=FactorSpec("clamp", "matrix_cat", {"out": "which", "in": "boundary"},
                             param_blobs={"matrix": "project"}),
            state=FactorSpec("state", "matrix_cat", {"out": "z", "in": "source"},
                             param_blobs={"matrix": "motion"}),
        )
        branch = merge(path, plan, name)
        graph = merge(graph, scoped(branch, name), "conditional")
        arrays.update({name+"/past/"+k: v for k, v in physical.items()})
        arrays.update({name+"/"+k: v for k, v in points.items()})
        readings.update({name+"/past/"+k: v for k, v in data.items()})
        readings[name+"/context"] = r
    return compile_template(graph, arrays=arrays), readings


def verify_unroll(agent, history, arena, data, schedule, b, ledger, tol):
    engine = Engine(arena, schedule=schedule)
    state = engine.bind_data(engine.init_state(), data)
    result = engine.run(state, 96, tol=tol/4, outer_solver="auto" if schedule == "auto" else "picard")
    forecast = agent.forecast()
    assert result.status is forecast.status is agent.last_filter_result.status is RunStatus.CONVERGED
    m = engine.marginals(result.state)
    rows = engine.fe_breakdown(result.state).entries
    actual = sum(row.total for row in rows if row.owner_name.startswith("actual/"))
    assert actual == pytest.approx(ledger, abs=tol)
    joint = m[f"actual/zt{len(history)}"].reshape(agent.current_joint.shape)
    np.testing.assert_allclose(joint, agent.current_joint, atol=tol)
    p = joint.sum(1)
    messages = np.empty_like(forecast.log_message)
    for r, u in np.ndindex(messages.shape):
        prefix = f"r{r}u{u}/"
        branch = {row.owner_name[len(prefix):]: row for row in rows if row.owner_name.startswith(prefix)}
        z, w, y = (m[prefix+key] for key in ("z", "w", "y"))
        for value, target in zip((forecast.state, forecast.parent, forecast.prediction), (z, w, y), strict=True):
            np.testing.assert_allclose(value[r, u], target, atol=tol)
        # Subtract the clamped prefix cost -log p(history,r), not -log p(history).
        messages[r, u] = actual - np.log(p[r]) - sum(row.total for row in branch.values())
        sensor = branch["sensor"].components
        parts = [rel_entr(z, b[r, u] @ (joint[r]/p[r])).sum(), branch["prior"].total,
                 sensor["extrinsic"], sensor["epistemic"], sensor["state_negative_entropy"],
                 sensor["parent_negative_entropy"], branch["z"].total, branch["w"].total]
        np.testing.assert_allclose(forecast.terms[r, u], parts, atol=tol, rtol=tol)
    np.testing.assert_allclose(forecast.log_message, messages, atol=tol)
    weights = np.log(p[:, None]) + messages
    regime = softmax(weights, axis=0)
    scores = -logsumexp(weights, axis=0)
    q = softmax(-scores)
    np.testing.assert_allclose(forecast.scores, scores, atol=tol)
    np.testing.assert_allclose(forecast.regime, regime, atol=tol)
    np.testing.assert_allclose(forecast.regime_kl, rel_entr(regime, p[:, None]).sum(0), atol=tol)
    np.testing.assert_allclose(forecast.probabilities, q, atol=tol)
    assert forecast.action_kl == pytest.approx(rel_entr(q, 1/len(q)).sum(), abs=tol)
    assert forecast.free_energy == pytest.approx(np.log(len(q))-logsumexp(-scores), abs=tol)
    assert agent.propose().command == q.argmax()
    nodes = engine.node_beliefs(result.state)
    pairs = []
    for i, (k, _) in enumerate(history):
        pair = nodes[f"actual/tm{i+1}"][..., i].reshape(*joint.shape, *joint.shape)
        pairs.append(np.einsum("sjrj->sr", pair) if k.ndim == 2 else np.einsum("rjri->rji", pair))
    return pairs


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
@pytest.mark.parametrize("late", (False, True))
def test_full_history_in_one_template(dtype, late):
    with jax.enable_x64(dtype is np.float64):
        p, t, d, b, a = tables = model(dtype)
        c, e = preference(dtype)
        alpha, beta = 4*b.astype(float), 4*t.astype(float)
        agent = controller(tables, (c, e), priors={"B": alpha, "T": beta})
        tol = 512*np.finfo(dtype).eps
        start = boundary = p[:, None] * d
        history, tape = [], []
        completed = 0.
        overrides = []
        events = [(1, 0), (0, 1)] + ([(1, None), (1, 1)] if late else [(1, 0)])
        for tick, (u, y) in enumerate(events, 1):
            proposed = agent.propose()
            assert proposed.objective == "gfe"
            overrides.append(proposed.command != u)
            tape.append((proposed.command, u, y))
            history.append((b[:, u], y))
            args = packet(tick, u, y, proposed.command)
            agent.observe(args["execution"], events=args["events"])
            assert agent.cursor.execution == args["execution"]
            actual = agent.last_filter_result
            ref = enumerate_paths(boundary, b, a, tape)
            np.testing.assert_allclose(actual.joint, ref[0], atol=tol)
            np.testing.assert_allclose(list(vars(actual.ledger).values()), ref[3], atol=tol)
            assert agent.filter_energy == pytest.approx(ref[4], abs=tol)
            assert actual.phases.infer == (("fast",) if tick % 2 else ("fast", "slow"))
            if tick <= 2:
                # Each observed event earns its own filtering cutoff.
                alpha[:, u] += ref[1][:, u]
                np.testing.assert_allclose(agent.concentrations["B"].reshape(b.shape), alpha, atol=tol)
            if tick % 2 == 0:
                completed += ref[4]
                boundary = t @ ref[0]
                history.append((t, None))
                tape = []
                if tick == 2:
                    assert agent.credit_totals["T"] == (1, 0, 0)
                    b = (alpha / alpha.sum(axis=2, keepdims=True)).astype(dtype)
                else:
                    alpha += ref[1]
                    b = (alpha / alpha.sum(axis=2, keepdims=True)).astype(dtype)
        assert any(overrides)
        arena, data = unrolled(start, history, a, b, c, e)
        for schedule in ("auto", "flood"):
            pairs = verify_unroll(agent, history, arena, data, schedule, b,
                                  completed + (0 if late else ref[4]), tol)
            np.testing.assert_allclose(agent.concentrations["T"], beta + pairs[2], atol=tol)
            expected = alpha.copy()
            if late:
                np.testing.assert_allclose(ref[1][:, 1], pairs[3] + pairs[4], atol=tol)
            else:
                expected[:, 1] += pairs[-1]
            np.testing.assert_allclose(agent.concentrations["B"].reshape(b.shape), expected, atol=tol)


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_extrinsic_message_reuses_no_odds_and_reverses_choice(dtype):
    with jax.enable_x64(dtype is np.float64):
        _, t, d, b, a = model(dtype)
        b[0, 0], b[1, 0] = [[.92, .87], [.08, .13]], [[.71, .82], [.29, .18]]
        b[:, 1] = b[:, 0, ::-1]
        c, e = preference(dtype)
        choices = []
        messages = []
        tol = 256*np.finfo(dtype).eps
        for p in ([.95, .05], [.05, .95], [1., 0.], [0., 1.]):
            tables = (np.array(p, dtype), t, d, b, a)
            agent = controller(tables, (c, e))
            plan = agent.forecast().require_converged()
            choices.append(agent.propose().command)
            if p[0] == .95:
                with jax.disable_jit():
                    np.testing.assert_allclose(agent.forecast().terms, plan.terms, atol=tol)
            if min(p) > 0:
                messages.append(plan.log_message)
                np.testing.assert_allclose(np.log(plan.regime[0]/plan.regime[1]),
                                           np.log(p[0]/p[1])+plan.log_message[0]-plan.log_message[1],
                                           atol=tol)
            else:
                unsupported = p.index(0.)
                assert np.isneginf(plan.log_message[unsupported]).all()
                assert (plan.regime[unsupported] == 0).all()
                assert np.isfinite(plan.terms).all()
            np.testing.assert_allclose(agent.current_joint, np.outer(p, d), atol=tol)
        assert choices == [0, 1, 0, 1]
        np.testing.assert_array_equal(*messages)


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
@pytest.mark.parametrize("value", [None, 1])
def test_hundredfold_period_preserves_regime_under_vacuity(dtype, value, tmp_path):
    with jax.enable_x64(dtype is np.float64):
        p, t, d, b, a = model(dtype)
        a[:] = np.array([[.8], [.2]], dtype)
        priors = {"B": 4*b, "T": 4*t}

        def make():
            return controller((p, t, d, b, a), preference(dtype), period=200, priors=priors)

        agent = make()
        tol = 256*np.finfo(dtype).eps
        for tick in range(1, 201):
            events = [] if value is None else packet(tick, 1, value)["events"]
            agent.observe(1, events=events)
            result = agent.last_filter_result
            np.testing.assert_allclose(result.parent, p, atol=tol)
            assert result.free_energy == pytest.approx(
                0. if value is None else -tick*np.log(.2), abs=tick*tol)
            if tick == 117:
                predicted = agent.forecast()
                path = tmp_path/"mid.npz"
                agent.checkpoint(path)
                agent = make()
                agent.restore(path)
                np.testing.assert_array_equal(agent.forecast().terms, predicted.terms)
        assert agent.credit_totals["T"] == (1, 0, 0)
        np.testing.assert_allclose(agent.current_joint.sum(1), t @ p, atol=tol)
        np.testing.assert_allclose(agent.concentrations["B"].reshape(b.shape), priors["B"], atol=tol)


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_restart_with_failed_feedback_publishes_once(dtype, tmp_path, monkeypatch):
    with jax.enable_x64(dtype is np.float64):
        p, t, d, b, a = tables = model(dtype)
        priors = {"B": 4*b, "T": 4*t}
        path = tmp_path/"pending.npz"

        def make(seed):
            return controller(tables, preference(dtype), priors=priors, select="sample", seed=seed)

        agent, fresh, reference = make(1), make(2), make(1)
        events = packet(2, 0, 1)["events"]
        for h in (agent, reference):
            h.propose()
            h.observe(1, events=packet(1, 1, 0)["events"])
            h.propose()
        before = agent.current_joint
        original = Learnables._fold
        def fail(self, plan, *args, **kwargs):
            if plan.name == "B":
                raise FloatingPointError()
            return original(self, plan, *args, **kwargs)
        with monkeypatch.context() as m:
            m.setattr(Learnables, "_fold", fail)
            with pytest.raises(RuntimeError, match="diverged"):
                agent.observe(0, events=events)
        assert agent.last_filter_result.status is RunStatus.DIVERGED
        assert agent.tick == 1
        np.testing.assert_array_equal(agent.current_joint, before)
        assert agent.credit_totals == reference.credit_totals
        agent.checkpoint(path)
        fresh.restore(path)
        with pytest.raises(ValueError, match="feedback changed"):
            fresh.observe(1, events=events)
        with pytest.raises(ValueError, match="retry"):
            fresh.act()
        for h in (agent, fresh, reference):
            h.observe(0, events=events)
            h.observe(0, events=events)
            assert h.tick == 2
        for h in (agent, fresh):
            assert h.cursor == reference.cursor
            assert h.last_filter_result.ledger == reference.last_filter_result.ledger
            assert h.credit_totals == reference.credit_totals
            for name, value in reference.concentrations.items():
                np.testing.assert_array_equal(h.concentrations[name], value)
            assert h.propose().command == reference.propose().command
            assert h.rng.bit_generator.state == reference.rng.bit_generator.state
        with np.load(path, allow_pickle=False) as z:
            altered = {**z, "rolling:energy": np.array("1.5")}
        np.savez(path, **altered)
        with pytest.raises(ValueError, match="digest"):
            agent.restore(path)
        assert agent.cursor == reference.cursor


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_blocked_and_impossible_branches_have_distinct_status(dtype):
    with jax.enable_x64(dtype is np.float64):
        p, t, d, b, a = model(dtype)
        _, e = preference(dtype)
        c = np.array([[1., 1.], [0., 0.]], dtype)
        b[:, 1] = [[0., 0.], [1., 1.]]
        partial = controller((p, t, d, b, a), (c, e))
        plan = partial.forecast().require_converged()
        np.testing.assert_array_equal(plan.probabilities, [1., 0.])
        assert np.isposinf(plan.scores[1]) and np.isfinite(plan.free_energy)
        partial.propose()
        with pytest.raises(RuntimeError, match="infeasible"):
            partial.observe(1, events=packet(1, 1, 0)["events"])
        assert partial.last_filter_result.status is RunStatus.INFEASIBLE
        assert partial.tick == 0 and partial.filter_energy is None
        b[:, 0] = b[:, 1]
        agent = controller((p, t, d, b, a), (c, e))
        assert agent.forecast().status is RunStatus.INFEASIBLE
        with pytest.raises(RuntimeError, match="infeasible"):
            agent.propose()
        # Both outcomes are attainable in the joint, but any nonempty product
        # under this channel charges a forbidden outcome.
        blocked = controller((p, t, d, b, np.full_like(a, .5)), (a, e))
        assert blocked.forecast().status is RunStatus.VARIATIONAL_COLLAPSE
        with pytest.raises(RuntimeError, match="variational_collapse"):
            blocked.act()


def test_native_conditional_shapes_and_roundtrip(tmp_path):
    tables = model(float)
    a = tables[-1]
    c = np.array([[.95, .6, .1], [.05, .4, .9]])
    e = np.array([[.8, .1], [.1, .2], [.1, .7]])
    plan = preference_window(a, c, e)
    levels = canonical_model(*tables, 2)
    engine = Engine(compile_template(plan[0], arrays=plan[1]))
    reference = Hierarchy.from_tables(*tables, thickness=2, preference=(c, e))
    reference.step(**packet(1, 1, 0))
    prediction = reference.forecast()
    path = tmp_path/"declared.cffgz"
    reference.save_bundle(path)
    restored = Hierarchy.load_bundle(path)
    np.testing.assert_array_equal(restored.forecast().terms, prediction.terms)
    for r in range(2):
        state = engine.bind_data(engine.init_state(), {"regime": r})
        result = engine.run(state, 32, tol=1e-10).require_converged()
        assert np.isfinite(engine.bfe(result))
        np.testing.assert_allclose(engine.marginals(result)["regime"], np.eye(2)[r])
    agent = controller(tables, (c, e))
    agent.observe(1, events=packet(1, 1, 0)["events"])
    np.testing.assert_allclose(agent.forecast().parent, prediction.parent)
    for r, u in np.ndindex(2, 2):
        weights = e[:, r]*np.exp(prediction.prediction[r,u] @ np.log(c))
        np.testing.assert_allclose(prediction.parent[r,u], weights/weights.sum())
    exact = controller(tables, (a.astype(np.float32), a.astype(np.float32))).forecast()
    for r in range(2):
        np.testing.assert_array_equal(exact.parent[r, :, 1-r], 0.)
        np.testing.assert_array_equal(exact.state[r, :, 1-r], 0.)
    with pytest.raises(ValueError, match="sensors"):
        RollingAgent.from_templates(slow=levels[:3], filter=levels[3:],
                                    plan=preference_window(a[::-1], c, e))
    with pytest.raises(ValueError, match="slow period"):
        spec = replace(levels[0], thickness=3)
        RollingAgent.from_templates(slow=(spec,*levels[1:3]), filter=levels[3:], plan=plan)
    with pytest.raises(ValueError, match="horizon"):
        RollingAgent.from_templates(slow=levels[:3], filter=levels[3:], plan=plan, horizon=4)
