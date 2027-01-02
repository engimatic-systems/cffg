"""Region-owned beliefs, independent of lifecycle, batching and input names."""

from dataclasses import replace
import json

import jax
import numpy as np
import pytest

from cffg import Engine, RollingAgent, RunStatus, load_bundle, save_bundle
from cffg.core import (
    BlobRef, BoundaryFactorization, CarrySpec, ClockSpec, ConstraintKind, ConstraintSpec,
    EventSource, FactorSpec,
    ModelError, PlateSpec, PortRole, PortSpec, Template, TickCursor, VariableSpec,
    expand_plates, validate,
)
from cffg.core.compose import ComposeError, compose, merge, scoped
from cffg.core.serialize import from_json, structure_hash, to_dict, to_json
from test_agent_spec import _fair_pair, _two_block_builder
from test_clock import packet


def region(*, continuous=False):
    t = Template("region")
    for key in ("x", "u", "y"):
        t.variables[key] = VariableSpec(key, dim=1) if continuous else VariableSpec(key, 2)
    if continuous:
        params = {"m": np.zeros(1), "v": np.eye(1), "a": np.eye(1)}
        t.factors["start"] = FactorSpec("start", "gaussian", {"out": "x"},
                                       param_blobs={"mean": "m", "cov": "v"})
        kind, roles = "gaussian_linear", {"matrix": "a", "offset": "m", "cov": "v"}
    else:
        params = {"d": np.array([.5, .5]), "a": np.eye(2)}
        t.factors["start"] = FactorSpec("start", "categorical", {"out": "x"},
                                       param_blobs={"statistic": "d"})
        kind, roles = "matrix_cat", {"matrix": "a"}
    for name, src, dst in (("step", "x", "u"), ("read", "u", "y")):
        t.factors[name] = FactorSpec(name, kind, {"in": src, "out": dst}, param_blobs=roles)
    t.ports["read"] = PortSpec("read", "y", PortRole.DATA)
    t.carries["latent"] = CarrySpec("latent", ("block",), "start", "u")
    t.blobs = {key: BlobRef(key, key + ".npy") for key in params}
    return t, params


@pytest.mark.parametrize("continuous", [False, True])
@pytest.mark.parametrize("x64,reserve", [(True, False), (False, True)])
def test_scoped_plate_members_share_initial_data_but_never_posteriors(continuous, x64, reserve, tmp_path):
    fragment, params = region(continuous=continuous)
    n = 21
    t = Template("bank", plates={"row": PlateSpec(fragment, (n,))})
    t.clock = ClockSpec(tuple(EventSource(str(i), f"row/{i}/read") for i in range(n)))
    validate(t)
    expanded = expand_plates(t)
    assert len(expanded.carries) == n
    assert not t.carries
    assert structure_hash(t) == structure_hash(from_json(to_json(t)))
    file = tmp_path / "plate.cffgz"
    save_bundle(file, t, params)
    loaded = load_bundle(file)
    assert loaded.template.plates["row"].fragment.carries == fragment.carries
    with jax.enable_x64(x64):
        engine = Engine.from_template(t, arrays=params, reserve=reserve)
        assert set(engine.arena.carries) == set(expanded.carries.values())
        inputs = [packet(str(i), 1, [float(i)] if continuous else i % 2) for i in range(n)]
        first = engine.run_tick(engine.init_state(), TickCursor(), 16, events=inputs)
        assert first.result.status == RunStatus.CONVERGED
        saved = json.loads(json.dumps(first.cursor.checkpoint(t.clock)))
        cursor = TickCursor.restore(t.clock, saved)
        retry = engine.run_tick(first.state, cursor, 1, events=inputs)
        assert retry.cursor == cursor and retry.state is first.state and retry.result is None
        after = engine.run_tick(first.state, cursor, 16)
        assert after.result.status == RunStatus.CONVERGED
        for i in range(n):
            name = f"row/{i}/u"
            if continuous:
                mean, covariance = engine.gaussian_marginal(after.state, name)
                np.testing.assert_allclose(mean, [2 * i / 3], atol=3e-5)
                np.testing.assert_allclose(covariance, [[5 / 3]], atol=3e-5)
            else:
                np.testing.assert_array_equal(engine.marginals(after.state)[name], np.eye(2)[i % 2])
        np.testing.assert_allclose(engine.bfe(first.state), first.result.free_energies[-1], atol=3e-5)


def test_legacy_wire_and_explicit_lifecycle_share_carry_and_pending_restart(tmp_path):
    def builder(*, past, steps, **options):
        model, arrays = _two_block_builder(past=past, steps=steps, **options)
        assert "carries" not in to_dict(model)
        # Author two regions independently. Only one outer action/sensor lifecycle.
        mode, position = Template("mode"), Template("position")
        position.agent = replace(model.agent, beliefs=())
        for b in model.agent.beliefs:
            (mode if b.name == "mode" else position).carries[b.name] = b
        for name, f in model.factors.items():
            part = mode if "mode" in name else position
            part.factors[name] = f
            part.variables.update({v: model.variables[v] for v in f.edges.values()})
            part.blobs.update({v: model.blobs[v] for v in f.param_blobs.values()})
        position.ports.update(model.ports)
        return from_json(to_json(merge(position, mode, "joined"))), arrays

    old = RollingAgent(_two_block_builder, horizon=1)
    new = RollingAgent(builder, horizon=1)
    for a in (old, new):
        a.propose()
        a.observe(1, 1, tick=0)
        a.propose()
    new.checkpoint(tmp_path / "pending.npz")
    replay = RollingAgent(builder, horizon=1)
    replay.restore(tmp_path / "pending.npz")
    for a in (old, new, replay):
        a.observe(0, 0, tick=1)
        for name in ("position", "mode"):
            np.testing.assert_array_equal(a.beliefs[name], old.beliefs[name])
        with pytest.raises((ValueError, RuntimeError)):
            a.observe(0, 0, tick=1)


def test_coupled_carries_need_declared_factorization_and_surviving_glue():
    t, _ = _fair_pair(past=1, steps=1, split=True)
    t.carries = {b.name: b for b in t.agent.beliefs}
    t.agent = None
    validate(t)
    key = "mode"
    t.carries[key] = replace(t.carries[key], factorization=BoundaryFactorization.JOINT, constraints=())
    with pytest.raises(ModelError, match="coupled boundary"):
        validate(t)
    left, _ = region()
    right = Template("sink")
    right.variables["v"] = VariableSpec("v", 2)
    right.factors["sink"] = FactorSpec("sink", "categorical", {"out": "v"}, param_blobs={"statistic": "s"})
    right.blobs["s"] = BlobRef("s", "s.npy")
    right.ports["input"] = PortSpec("input", "v", PortRole.GLUE)
    left.ports["read"] = replace(left.ports["read"], role=PortRole.GLUE)
    left.carries["latent"] = replace(left.carries["latent"], posterior="y")
    joined = compose(right, left, {"input": "read"}, name="joined")
    assert joined.carries["b/latent"].posterior == "a/v"
    with pytest.raises(ComposeError, match="carries"):
        merge(left, Template("other", carries=left.carries), "bad")
    invalid = scoped(left, "p")
    invalid.carries["p/duplicate"] = replace(invalid.carries["p/latent"], name="p/duplicate")
    with pytest.raises(ModelError, match="duplicate carry"):
        validate(invalid)


def test_bond_couples_two_regions_and_requires_a_declared_product_boundary():
    def half(p):
        t, arrays = region()
        del t.factors["read"]
        t.variables["tap"] = VariableSpec("tap", 2)
        t.factors["wire"] = FactorSpec("wire", "equality", {"a": "u", "b": "tap", "c": "y"})
        t.factors["marker"] = FactorSpec("marker", "categorical", {"out": "tap"},
                                        param_blobs={"statistic": "marker"})
        t.ports["read"] = replace(t.ports["read"], role=PortRole.GLUE)
        t.carries["latent"] = replace(t.carries["latent"], posterior="tap",
                                      factorization=BoundaryFactorization.MEAN_FIELD, constraints=("marker",))
        t.constraints = [ConstraintSpec(ConstraintKind.MEAN_FIELD, "marker")]
        t.blobs["marker"] = BlobRef("marker", "marker.npy")
        return t, {**arrays, "marker": np.ones(2) / 2, "d": np.array([p, 1-p])}

    left, a = half(.8)
    right, b = half(.5)
    t = compose(left, right, {"read": "read"}, name="both")
    params = {f"{prefix}/{k}": v for prefix, data in (("a", a), ("b", b)) for k, v in data.items()}
    e = Engine.from_template(t, arrays=params)
    out = e.run_tick(e.init_state(), TickCursor(), 32)
    out.result.require_converged()
    for name, prior, posterior, dtype, q in out.cursor.carries:
        np.testing.assert_allclose(np.exp(q), [.8, .2])
    # The two marginal priors are explicitly reconditioned on equality.
    second = e.run_tick(out.state, out.cursor, 32)
    np.testing.assert_allclose(np.exp(second.cursor.carries[1][-1]), [16 / 17, 1 / 17])


@pytest.mark.parametrize("kind", ["gaussian", "hybrid", "regime"])
def test_gaussian_or_hybrid_lifecycle_with_additional_region(tmp_path, kind):
    from test_regime_control import regime_window
    from test_gaussian_agent import window
    from test_hybrid_rolling_agent import window as switching

    def build(planning):
        if kind == "regime":
            outer, values = regime_window(planning)
        else:
            outer, values = switching(planning, learning=False) if kind == "hybrid" else window(planning)
        inner, other = region(continuous=True)
        # The auxiliary process has no sensor. Keep just its transition.
        del inner.factors["read"], inner.variables["y"]
        inner.ports["read"] = PortSpec("read", "u", PortRole.GLUE)
        model = merge(outer, scoped(inner, "aux"), "composed")
        target = tmp_path / f"{planning}.cffgz"
        save_bundle(target, model, {**values, **{f"aux/{k}": v for k, v in other.items()}})
        return target

    paths = build(True), build(False)
    a = RollingAgent.from_bundles(*paths)
    preview = {{"hybrid": "goal", "regime": "reading", "gaussian": "target"}[kind]: [.2]}
    a.observe(a.propose(preview).command, [.4], tick=0)
    a.propose(preview)
    a.checkpoint(tmp_path / "state.npz")
    b = RollingAgent.from_bundles(*paths)
    b.restore(tmp_path / "state.npz")
    for item in (a, b):
        item.observe(0 if kind == "hybrid" else [.25], [.1], tick=1)
        np.testing.assert_allclose(dict(item.boundary().beliefs)["carry:aux/latent"], [[0., 3.]])
    assert a.boundary().revision == b.boundary().revision


def test_singular_carried_covariance_is_not_silently_reset():
    model, arrays = region(continuous=True)
    model.carries["latent"] = replace(model.carries["latent"], posterior="y")
    model.clock = ClockSpec((EventSource("sensor", "read"),))
    e = Engine.from_template(model, arrays=arrays)
    cursor, state = TickCursor(), e.init_state()
    with pytest.raises(ValueError, match="positive definite"):
        e.run_tick(state, cursor, 10, events=[packet("sensor", 1, [2.])])
    assert not cursor.carries and cursor.tick == 0


def test_mixed_carry_with_batched_readouts_and_zero_mass_rejection():
    from cffg.agents.colony import Colony

    left, d = region()
    right, g = region(continuous=True)
    model = merge(scoped(left, "d"), scoped(right, "g"), "mixed")
    params = {f"{p}/{k}": v for p, arrays in (("g", g), ("d", d)) for k, v in arrays.items()}
    colony = Colony()
    single = Engine.from_template(model, arrays=params)
    members = [colony.spawn(model, params, observations={"d/read": i, "g/read": [i]})
               for i in range(2)]
    results = colony.run(16, tol=1e-6)
    for i, key in enumerate(members):
        state = single.bind_data(single.init_state(), {"d/read": i, "g/read": [i]})
        result = single.run_tick(state, TickCursor(), 16)
        batched = results[key]
        batched.require_converged()
        np.testing.assert_allclose(colony.marginals(key)["d/u"], single.marginals(result.state)["d/u"])
        np.testing.assert_allclose(colony.gaussian_marginals(key)["g/u"][0],
                                   single.gaussian_marginal(result.state, "g/u")[0])
        names = dict((row[0], row[-1]) for row in result.cursor.carries)
        np.testing.assert_allclose(np.exp(names["d/latent"]), np.eye(2)[i])
        np.testing.assert_allclose(names["g/latent"], [[2*i/3, 2/3]])
        bad = replace(result.cursor, carries=((*result.cursor.carries[0][:-1], (0., 0.)),
                                               result.cursor.carries[1]))
        with pytest.raises(ValueError, match="categorical boundary"):
            single.run_tick(state, bad, 16)


def test_same_tick_evidence_revises_the_boundary_without_advancing_other_regions():
    t, values = region()
    t = Template("pair", plates={"p": PlateSpec(t, (2,))})
    t.clock = ClockSpec(tuple(EventSource(str(i), f"p/{i}/read") for i in range(2)))
    e = Engine.from_template(t, arrays=values)
    first = e.run_tick(e.init_state(), TickCursor(), 16, events=[packet("0", 1, 0)])
    other = e.run_tick(first.state, first.cursor, 16, events=[packet("1", 1, 1)], elapsed=0)
    assert other.cursor.tick == 1
    final = e.run_tick(other.state, other.cursor, 16)
    assert final.cursor.tick == 2
    np.testing.assert_array_equal(np.exp([b[-1] for b in final.cursor.carries]), np.eye(2))


def test_finite_log_tail_recovers_after_float32_checkpoint():
    model, arrays = region()
    arrays["sensor"] = np.array([[1., 1e-10], [0., 1.]], dtype=np.float32)
    model.blobs["sensor"] = BlobRef("sensor", "sensor.npy")
    model.factors["read"].param_blobs["matrix"] = "sensor"
    model.clock = ClockSpec((EventSource("s", "read"),))
    with jax.enable_x64(False):
        e = Engine.from_template(model, arrays=arrays)
        state, cursor = e.init_state(), TickCursor()
        for tick in range(1, 6):
            step = e.run_tick(state, cursor, 16, events=[packet("s", tick, 0)])
            state, cursor = step.state, step.cursor
        assert cursor.carries[0][-1][1] == pytest.approx(5 * np.log(1e-10))
        cursor = TickCursor.restore(model.clock, json.loads(json.dumps(cursor.checkpoint(model.clock))))
        revealed = e.run_tick(state, cursor, 16, events=[packet("s", 6, 1)])
        revealed.result.require_converged()
        np.testing.assert_array_equal(e.marginals(revealed.state)["u"], [0, 1])
