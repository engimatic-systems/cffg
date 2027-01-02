"""Execution reuse against independent serialized rebuilds, with no timing thresholds."""

import os
import subprocess
from contextlib import nullcontext
from dataclasses import replace
from time import perf_counter

import jax
import numpy as np
import pytest

from cffg import Colony, Engine, RunStatus
from cffg.compiler import CapacitySpec
from cffg.core import LearnableSpec, PlateSpec, Template
from cffg.core.edits import ObserveInterior, apply_edits
from cffg.core.serialize import from_json, to_json
from cffg.kernels import registry
from test_observed_hubs import shared_sensor
from test_plates import pixel_fragment
from test_schedule import unit_categorical


def test_bound_masks_and_schedule_overrides_have_distinct_lifetimes():
    template, arrays, latent = shared_sensor([[.9, .3], [.1, .7]], [[.8, .4], [.2, .6]])
    engine = Engine.from_template(template, arrays=arrays)
    hits = engine._observed_hubs.for_mask.cache_info
    bound = engine.init_state()
    for index, reading in enumerate((0, None, 1, None)):
        bound = engine.bind_data(bound, {"a/X": reading})
        for schedule in ("auto", "flood"):
            fresh = Engine.from_template(from_json(to_json(template)), arrays=arrays, schedule=schedule)
            independent = fresh.bind_data(fresh.init_state(), {"a/X": reading})
            ref = fresh.plan(independent, action_edges=latent, tol=1e-6)
            plan = engine.plan(bound, action_edges=latent, schedule=schedule, tol=1e-6)
            assert plan.solver_dispatch == ref.solver_dispatch
            assert plan.status is ref.status is RunStatus.CONVERGED
            assert plan.free_energy == pytest.approx(ref.free_energy, abs=1e-6)
            np.testing.assert_allclose(plan.action_marginals[latent], ref.action_marginals[latent], atol=1e-6)
            if schedule == "auto":
                expected = "colored" if reading is None else "two_pass"
                assert expected in plan.solver_dispatch.reason
                successor = plan.result.state
        bound = successor
        if index == 0:
            alternate = engine._alternate_engines["flood"]
        assert engine._alternate_engines == {"flood": alternate}
        assert alternate.arena is engine.arena
        assert hits().misses == min(index + 1, 2)


def test_same_version_numerical_callback_replaces_only_future_engines(monkeypatch):
    t = unit_categorical()
    arrays = {"p": np.array([.1, .2, .7])}
    population = Colony(schedule="flood")
    first = population.spawn(t, arrays)
    population.run(20, tol=1e-6)[first].require_converged()
    original = registry.KERNELS["categorical"]
    binding = original.binding

    def reversed_labels(callback):
        def call(incoming, params, *args):
            return callback(incoming, {"logf": params["logf"][:, ::-1]}, *args)
        return call

    bp = replace(binding.bp, message=reversed_labels(binding.bp.message),
                 energy=reversed_labels(binding.bp.energy))
    revised = replace(binding, bp=bp, potential=lambda params, cards: params["logf"][:, ::-1],
                      fixed_support_bound=None)
    monkeypatch.setitem(registry.KERNELS, "categorical", replace(original, binding=revised))
    second = population.spawn(from_json(to_json(t)), arrays)
    assert population.instances[first].key != population.instances[second].key
    result = population.run(20, tol=1e-6)
    fresh = Engine.from_template(from_json(to_json(t)), arrays=arrays, schedule="flood")
    expected = fresh.run(fresh.init_state(), 20, tol=1e-6).require_converged()
    assert all(r.status is RunStatus.CONVERGED for r in result.values())
    np.testing.assert_allclose(population.marginals(first)["x"], arrays["p"])
    np.testing.assert_allclose(population.marginals(second)["x"], arrays["p"][::-1])
    np.testing.assert_allclose(population.marginals(second)["x"], fresh.marginals(expected)["x"])


def _cases():
    source = pixel_fragment()
    source.learnables["calibration"] = LearnableSpec("calibration", "dirichlet", ("A",))
    changed = apply_edits(source, [ObserveInterior("z")])

    def plate(count, leaf=source):
        return Template("grid", plates={"p": PlateSpec(leaf, (count,))})

    a = {"d": np.array([.5, .5, 0.]), "A": np.array([[.9, .2, .5], [.1, .8, .5]])}
    b = {**a, "A": a["A"][::-1].copy()}
    impossible = {**a, "A": np.array([[1., 1., 1.], [0., 0., 0.]])}
    return [(plate(6), a), (plate(6), b), (plate(6), impossible),
            (plate(7), a), (plate(6, changed), b)]


def _reference(template, arrays, data):
    fresh = Engine.from_template(from_json(to_json(template)), arrays=arrays, schedule="flood")
    result = fresh.run(fresh.bind_data(fresh.init_state(), data), 30, tol=1e-5)
    if result.status is RunStatus.INFEASIBLE:
        assert result.support_witness.kind == "local"
        return fresh.arena.learn_plans, result.support_witness
    state = result.require_converged()
    return fresh.arena.learn_plans, (fresh.bfe(state), fresh.marginals(state))


def _check(engine, result, reference):
    owners, expected = reference
    assert owners and engine.arena.learn_plans == owners
    if result.status is RunStatus.INFEASIBLE:
        assert result.support_witness == expected
        return
    energy, beliefs = expected
    state = result.require_converged()
    assert result.free_energies[-1] == pytest.approx(energy, abs=3e-5)
    current = engine.marginals(state)
    assert current.keys() == beliefs.keys()
    np.testing.assert_allclose(np.concatenate(list(current.values())),
                               np.concatenate([beliefs[k] for k in current]), atol=3e-6)


def _rss():
    return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]))


@pytest.mark.slow
@pytest.mark.parametrize("x64", [False, True])
def test_rebuild_bind_and_mixed_spawn_costs(x64, caplog):
    """Retain compiled structures while varying data and destroying every member."""
    cases = _cases()
    spec = CapacitySpec(message_slots=64, message_values=256, entropy_pairs=32, stage_rows=64, stages=32)
    colony = Colony(schedule="flood", reserve=spec)
    with jax.enable_x64(x64):
        readings = (0, 1, None)
        oracle = {(i, y): _reference(t, a, {"p/0/x": y})
                  for i, (t, a) in enumerate(cases) for y in readings}
        template, arrays = cases[0]
        source = to_json(template)
        print("persistent_cache", jax.config.jax_enable_compilation_cache)
        kept = Engine.from_template(template, arrays=arrays, reserve=spec)
        state = kept.init_state()
        for mode in ("build", "bind", "mixed"):
            for count in (1, 16, 100):
                setup = latency = 0.
                caplog.clear()
                for i in range(count):
                    y = readings[i % 3]
                    data = {"p/0/x": y}
                    with jax.log_compiles(True), (jax.no_tracing() if count == 100 else nullcontext()):
                        start = perf_counter()
                        if mode == "mixed":
                            ids = [colony.spawn(t, a, observations={"p/0/x": 1} if j == 2 else data)
                                   for j, (t, a) in enumerate(cases)]
                        else:
                            e = (Engine.from_template(from_json(source), arrays=arrays, reserve=spec)
                                 if mode == "build" else kept)
                            bound = e.bind_data(e.init_state() if mode == "build" else state, data)
                        ready = perf_counter()
                        if mode == "mixed":
                            results = colony.run(30, tol=1e-5)
                        else:
                            result = e.run(bound, 30, tol=1e-5)
                        finish = perf_counter()
                    setup += ready - start
                    latency += finish - ready
                    if mode == "mixed":
                        keys = [colony.instances[k].key for k in ids]
                        assert keys[0] == keys[1] == keys[2] and len(colony.engines) == 3
                        for j, iid in enumerate(ids):
                            _check(colony.engines[keys[j]], results[iid], oracle[j, 1 if j == 2 else y])
                            colony.kill(iid)
                    else:
                        _check(e, result, oracle[0, y])
                        if mode == "bind":
                            state = result.state
                traces = sum("Finished tracing " in r.getMessage() for r in caplog.records)
                compiled = sum("Finished XLA compilation" in r.getMessage() for r in caplog.records)
                print(f"audit {x64=} {mode} n={count} setup_ms={setup*1000/count:.3f} "
                      f"run_ms={latency*1000/count:.3f} {traces=} {compiled=} rss_KiB={_rss()}")
                if count == 100:
                    assert traces == compiled == 0
