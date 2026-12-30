"""A room owns its shared sensor calibration and each sensor owns a separate prior."""

import itertools
from dataclasses import replace

import jax
import numpy as np
import pytest

from cffg import Engine, compile_template
from cffg.agents.colony import Colony
from cffg.core import (
    BlobRef, Broadcast, Chain, Expose, FactorSpec, PlateSpec, PortRole, PortSpec,
    Template, VariableSpec, expand_plates,
)
from cffg.core.compose import merge
from cffg.core.edits import SetPlateDims, apply_edits
from cffg.core.plates import expanded_blob_refs
from cffg.core.serialize import from_json, structure_hash, to_dict, to_json
from test_engine_contracts import assert_result_equal
from test_plate_lowering import assert_plan_equal
from test_plates import pixel_fragment, selector_fragment


def rooms(dims):
    sensor = pixel_fragment()
    sensor.blobs = {"A": BlobRef("A", "cal/{index}.npy"), "d": BlobRef("d", "prior/{index}.npy")}
    room = Template("room", plates={"sensor": PlateSpec(sensor, (2,), (Expose(),), ("d",))})
    return Template("study", plates={"room": PlateSpec(room, dims)})


def room_reference(dims, dtype):
    flat = Template("study")
    arrays, readings = {}, {}
    nll = 0.0
    for coordinates in itertools.product(*(range(n) for n in dims)):
        index = "/".join(map(str, coordinates))
        room = "room/" + index
        matrix = room + "/A"
        flat.blobs[matrix] = BlobRef(matrix, f"cal/{index}.npy")
        response = np.array([[.25, .5, 1], [.75, .5, 0]], dtype=dtype)
        arrays[matrix] = response[::-1] if sum(coordinates) % 2 else response
        for k in range(2):
            cell = f"{room}/sensor/{k}"
            z, x = cell + "/z", cell + "/x"
            prior, emission = cell + "/prior", cell + "/obs"
            d = cell + "/d"
            flat.variables.update({z: VariableSpec(z, 3), x: VariableSpec(x, 2)})
            flat.factors[prior] = FactorSpec(prior, "categorical", {"out": z}, param_blobs={"statistic": d})
            flat.factors[emission] = FactorSpec(emission, "matrix_cat", {"in": z, "out": x}, param_blobs={"matrix": matrix})
            flat.ports[x] = PortSpec(x, x, PortRole.DATA)
            flat.blobs[d] = BlobRef(d, f"prior/{index}/{k}.npy")
            arrays[d] = np.array([0, .25, .75] if k else [.5, 0, .5], dtype=dtype)
            reading = k if sum(coordinates) or k else None
            readings[x] = reading
            if reading is not None:
                nll -= np.log(arrays[matrix][reading] @ arrays[d])
    return flat, arrays, readings, nll


@pytest.mark.parametrize("x64", [False, True])
def test_room_and_sensor_identity_beliefs_and_evidence(x64, monkeypatch):
    dims = (2, 1, 2)
    template = rooms(dims)
    flat, arrays, readings, nll = room_reference(dims, np.float64 if x64 else np.float32)
    restored = from_json(to_json(template))
    assert "/sensor/0" not in to_json(restored)
    assert structure_hash(restored) == structure_hash(template)
    assert to_dict(expand_plates(restored)) == to_dict(flat)
    assert expanded_blob_refs(restored) == flat.blobs
    with jax.enable_x64(x64):
        arena = compile_template(flat, arrays=arrays)
        engine = Engine(arena)
        expected = engine.run(engine.bind_data(engine.init_state(), readings), 12, tol=1e-6)
        expected.require_converged()
        assert float(engine.bfe(expected.state)) == pytest.approx(nll, rel=2e-6 if not x64 else 1e-12)

        def no_expansion(*args, **kwargs):
            pytest.fail("compact compilation created per-copy source declarations")

        monkeypatch.setattr("cffg.core.plates._scope_copy", no_expansion)
        for spec in (VariableSpec, FactorSpec, PortSpec):
            monkeypatch.setattr(spec, "__init__", no_expansion)
        assert_plan_equal(compile_template(restored, arrays=arrays), arena)
        colony = Colony()
        for _ in range(2):
            colony.spawn(restored, arrays, observations=readings)
        assert len(colony.engines) == 1
        for result in colony.run(12, tol=1e-6).values():
            assert_result_equal(result, expected)


def test_resize_outer_and_inner_preserves_rules():
    original = rooms((1,))
    outer = apply_edits(original, [SetPlateDims("room", (2, 1, 2))])
    spec = outer.plates["room"]
    inner = apply_edits(spec.fragment, [SetPlateDims("sensor", (3,))])
    resized = replace(outer, plates={"room": replace(spec, fragment=inner)})
    assert len({structure_hash(t) for t in (original, outer, resized)}) == 3
    expected = {f"room/{i}/0/{j}/sensor/{k}/x" for i in range(2) for j in range(2) for k in range(3)}
    assert set(expand_plates(resized).ports) == expected
    assert set(expand_plates(original).ports) == {"room/0/sensor/0/x", "room/0/sensor/1/x"}


def test_outer_chain_continues_inner_chain(hmm_slice):
    block = Template("block", plates={"t": PlateSpec(hmm_slice, (2,), (Chain("tail", "head"),))})
    source = Template("sequence", plates={"block": PlateSpec(block, (2,), (Chain("t/1/tail", "t/0/head"),))})
    flat = expand_plates(source)
    times = [f"block/{b}/t/{i}" for b in range(2) for i in range(2)]
    for before, after in zip(times[:-1], times[1:], strict=True):
        assert flat.factors[after + "/trans"].edges["in"] == before + "/z_out"
    assert set(flat.ports) == {times[0] + "/head", times[-1] + "/tail", *(t + "/sense" for t in times)}
    arrays = {name: np.full((3, 3), 1 / 3) if name.endswith("/B") else np.full((2, 3), .5) for name in flat.blobs}
    assert_plan_equal(compile_template(source, arrays=arrays), compile_template(flat, arrays=arrays))


def test_two_levels_of_broadcast_preserve_one_global_hub():
    group = Template("group", plates={"vote": PlateSpec(selector_fragment(), (3,), (Broadcast("s", "choice"),))})
    source = Template("voting", plates={"group": PlateSpec(group, (2,), (Broadcast("vote/choice", "winner"),))})
    arrays = {"group/0/w": np.array([.25, .25, .5]), "group/1/w": np.array([.2, .3, .5])}
    flat = expand_plates(source)
    assert set(flat.ports) == {"group/winner"}
    arena = compile_template(source, arrays=arrays)
    assert_plan_equal(arena, compile_template(flat, arrays=arrays))
    engine = Engine(arena)
    state = engine.run(engine.init_state(), 40, tol=1e-8).require_converged()
    weights = (arrays["group/0/w"] * arrays["group/1/w"]) ** 3
    np.testing.assert_allclose(engine.marginals(state)["group/winner"], weights / weights.sum())
    assert engine.bfe(state) == pytest.approx(-np.log(weights.sum()))

def test_cyclic_source_rejected_before_hashing_and_composition():
    template = Template("cycle")
    template.plates["self"] = PlateSpec(template, (1,))
    for operation in (lambda: structure_hash(template), lambda: Colony().spawn(template, {}),
                      lambda: merge(template, Template("empty"), "joined")):
        with pytest.raises(ValueError, match="cyclic plate fragment"):
            operation()


def test_addressed_taps_and_declaration_edits_skip_siblings(monkeypatch):
    from cffg.core import ScopedAddress
    from cffg.core.edits import EditError, ObserveInterior, bundle_from_json, bundle_to_json
    from cffg.core.plate_grid import PlateGrid

    def no_grid(*args):
        pytest.fail("lookup or edit enumerated sibling copies")

    monkeypatch.setattr(PlateGrid, "__iter__", no_grid)
    model = rooms((10_000, 10_000))
    model.plates["spare"] = model.plates["room"]
    path = "room/9999/42/sensor/1"
    anchor = ScopedAddress.resolve(model, f"{path}/z", "variables")
    assert anchor.levels == (("room", (9999, 42)), ("sensor", (1,)))
    tap = ObserveInterior(anchor.local)
    edits = bundle_from_json(bundle_to_json([tap]))
    changed = apply_edits(model, edits, declaration=anchor)
    restored = from_json(to_json(changed))
    endpoint = ScopedAddress.resolve(restored, f"{path}/{tap.port}", "ports")
    assert endpoint == ScopedAddress(anchor.levels, tap.port)
    assert ScopedAddress.from_record(restored, endpoint.record(), "ports") == endpoint
    for t, address in ((model, endpoint.name), (restored, endpoint.name.replace("room", "spare"))):
        with pytest.raises(ValueError):
            ScopedAddress.resolve(t, address, "ports")
    resized = apply_edits(restored, [SetPlateDims("room", (5, 5))])
    with pytest.raises(EditError):
        apply_edits(resized, edits, declaration=anchor)
    with pytest.raises(ValueError):
        ScopedAddress.from_record(restored, {"copies": [], "local": anchor.name})
    for name in (f"{path}/missing", "room/1/-1/sensor/0/x", "room/0/01/sensor/0/x"):
        with pytest.raises(ValueError):
            ScopedAddress.resolve(restored, name)


def test_scoped_ports_follow_nested_bonds_and_hubs(hmm_slice):
    from cffg.core import ScopedAddress
    from cffg.core.scoped_address import port_origin

    row = Template("row", plates={"cell": PlateSpec(hmm_slice, (3,), (
        Chain("tail", "head"), Broadcast("sense", "all/readings")))})
    model = Template("host", plates={"bank/rooms": PlateSpec(row, (2,), (
        Chain("cell/2/tail", "cell/0/head"),))})
    flat = expand_plates(model)
    for name, port in flat.ports.items():
        role, var, addr = port_origin(model, name)
        assert addr.name == name and role == port.role
        assert var == flat.variables[port.variable]
        assert ScopedAddress.from_record(model, addr.record(), "ports") == addr
    hub = ScopedAddress.resolve(model, "bank/rooms/1/cell/all/readings", "ports")
    assert hub == ScopedAddress((("bank/rooms", (1,)),), "cell/all/readings")
    for suffix in ("1/cell/0/head", "0/cell/2/tail", "0/cell/1/sense"):
        with pytest.raises(ValueError, match="consumed"):
            ScopedAddress.resolve(model, f"bank/rooms/{suffix}", "ports")
    name = "bank/rooms/0/cell/0/head"
    model.ports[name] = replace(flat.ports[name], name=name)
    with pytest.raises(ValueError, match="ambiguous"):
        ScopedAddress.resolve(model, name, "ports")


def test_scoped_blob_owners_reject_tied_copy_aliases():
    from cffg.core import ScopedAddress

    model = rooms((2,))
    for name in expanded_blob_refs(model):
        address = ScopedAddress.resolve(model, name, "blobs")
        assert ScopedAddress.from_record(model, address.record(), "blobs") == address
        assert len(address.levels) == (1 if name.endswith("/A") else 2)
    with pytest.raises(ValueError):
        ScopedAddress.resolve(model, "room/0/sensor/1/A", "blobs")


@pytest.mark.parametrize("x64", [False, True])
def test_reserved_nested_rebind_reuses_executables_and_rejects_stale_copies(x64):
    from cffg.compiler import CapacitySpec, CompileError
    from cffg.vm.estimate import estimate_plate_storage
    from cffg.vm.resource_analysis import state_storage

    model = rooms((2,))
    _, arrays, readings, _ = room_reference((2,), np.float64 if x64 else np.float32)
    key = "room/1/sensor/0/x"
    with jax.enable_x64(x64):
        def run(engine, data):
            state = engine.bind_data(engine.init_state(), data)
            return engine.run(state, 20, tol=1e-5).require_converged()

        engine = Engine.from_template(model, arrays=arrays, reserve=True)
        initial = run(engine, readings)
        assert estimate_plate_storage(model, reserve=True)["state_bytes"] == state_storage(initial)["state_bytes"]
        with pytest.raises(CompileError, match="unknown plate blob"):
            compile_template(model, arrays={**arrays, "room/2/sensor/0/d": np.ones(3)})
        with pytest.raises(ValueError, match="smaller"):
            compile_template(model, arrays=arrays, reserve=CapacitySpec(message_values=1))
        with pytest.raises(ValueError):
            engine.bind_data(initial, {key: -1})
        corrected = {**readings, key: None}
        with jax.no_tracing():
            a = run(engine, corrected)
            rebuilt = Engine.from_template(from_json(to_json(model)), arrays=arrays, reserve=True)
            b = run(rebuilt, corrected)
        fresh = Engine.from_template(expand_plates(model), arrays=arrays)
        expected = fresh.marginals(run(fresh, corrected))
        for e, state in ((engine, a), (rebuilt, b)):
            for edge, value in e.marginals(state).items():
                np.testing.assert_allclose(value, expected[edge], atol=2e-6)
        assert not np.array_equal(engine.marginals(initial)[key], engine.marginals(a)[key])


def test_new_equality_group_rebuilds_without_mutating_cached_plate():
    from cffg.core import ScopedAddress
    from cffg.core.edits import ObserveInterior

    template = rooms((1,))
    _, arrays, readings, _ = room_reference((1,), np.float64)
    colony = Colony(reserve=True)
    before = colony.spawn(template, arrays, observations=readings)
    original = colony.instances[before]
    old = colony.engines[original.key]
    address = ScopedAddress.resolve(template, "room/0/sensor/1/z", "variables")
    tap = ObserveInterior(address.local)
    edited = apply_edits(template, [tap], declaration=address)
    port = ScopedAddress(address.levels, tap.port).name
    after = colony.spawn(edited, arrays, observations={**readings, port: 1})
    new = colony.engines[colony.instances[after].key]
    assert new is not old and port not in old.arena.data_slots
    assert {g.type for g in new.arena.groups} - {g.type for g in old.arena.groups} == {"equality"}
    assert colony.instances[before] is original
    results = colony.run(30, tol=1e-5)
    for member in (before, after):
        results[member].require_converged()
    np.testing.assert_array_equal(colony.marginals(after)[address.name], [0., 1., 0.])


def test_clock_resolves_private_and_shared_owners_at_the_declared_copy():
    from cffg.core import ClockSpec, Component, LearnableSpec, ModelError, Rate, TerminationGate, validate

    t = rooms((2,))
    cell = t.plates["room"].fragment.plates["sensor"].fragment
    cell.learnables["d"] = LearnableSpec("d", "dirichlet", ("d",))
    cell.learnables["A"] = LearnableSpec("A", "dirichlet", ("A",))
    name = "room/1/sensor/0"
    command = f"{name}/z"
    gate = TerminationGate((("small", 1), ("medium", 2), ("large", 3)))
    route = Component("route", command=command, gate=gate, outputs=("room/0/sensor/1/x",),
                      learn=Rate(), parameters=(f"{name}/d", "room/1/A"))
    t.clock = ClockSpec(components=(route,))
    validate(t)
    flat = expand_plates(t)
    validate(flat)
    assert set(t.clock.parameters) <= flat.learnables.keys()
    with pytest.raises(ModelError, match="duration per action"):
        validate(replace(t, clock=ClockSpec(components=(replace(route, command=f"{name}/x"),))))
    for key in (f"{name}/A", "room/1/d", "room/2/A"):
        with pytest.raises(ModelError, match="clock binding"):
            validate(replace(t, clock=ClockSpec(components=(replace(route, parameters=(key,)),))))
    with pytest.raises(ValueError, match="clock binding"):
        apply_edits(t, [SetPlateDims("room", (1,))])
