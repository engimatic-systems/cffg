"""One connected sum-product graph exercises five families across bundle reload."""

import math

import numpy as np
import pytest

from cffg import Engine, compile_template, neural_mean
from cffg.vm.bundle import load_bundle, save_bundle
from cffg.compiler import CompileError
from cffg.core import BlobRef, FactorSpec, MomentProjection, Template, VariableSpec, moment_matching


def mixed_family_model():
    # The allowed table swaps two regimes and excludes the third. The two
    # active branches have opposite slopes but equal likelihood at the goal.
    arrays = {
        "prior": np.array([.2, .3, .5]),
        "pairs": np.array([[0, 1], [1, 0]], dtype=np.int32),
        "mean": np.array([.2]), "cov": np.array([[.3]]),
        "weights": np.array([1., -.2, 1.5, .2]), "neural_noise": np.array([[.2]]),
        "gain": np.array([[[.5]], [[-.5]], [[.4]]]),
        "shift": np.array([[.3], [.5], [.9]]), "noise": np.full((3, 1, 1), .4),
        "goal_mean": np.array([.4]), "goal_cov": np.array([[1.5]]),
    }
    factors = [
        FactorSpec("input", "categorical", {"out": "a"}, param_blobs={"statistic": "prior"}),
        FactorSpec("allowed", "table", {"x0": "a", "x1": "s"}, param_blobs={"table": "pairs"}),
        FactorSpec("signal", "gaussian", {"out": "w"}, param_blobs={"mean": "mean", "cov": "cov"}),
        FactorSpec("network", "gaussian_nonlinear", {"in": "w", "out": "z"},
                   param_blobs={"parameters": "weights", "cov": "neural_noise"},
                   function=neural_mean((1, 1, 1))),
        FactorSpec("transition", "gaussian_mixture_linear", {"selector": "s", "in": "z", "out": "x"},
                   param_blobs={"matrix": "gain", "offset": "shift", "cov": "noise"}),
        FactorSpec("goal", "gaussian", {"out": "x"}, param_blobs={"mean": "goal_mean", "cov": "goal_cov"}),
    ]
    variables = {k: VariableSpec(k, cardinality=3) for k in ("a", "s")}
    variables.update({k: VariableSpec(k, dim=1) for k in ("w", "z", "x")})
    model = Template(name="constrained-neural-transition", variables=variables,
                     factors={f.name: f for f in factors},
                     constraints=[moment_matching("network", "in", MomentProjection.GAUSSIAN)],
                     blobs={k: BlobRef(k, f"blobs/{k}.npy") for k in arrays})
    return model, arrays


@pytest.mark.parametrize("schedule", ["auto", pytest.param("flood", marks=pytest.mark.slow)])
def test_serialized_mixed_family_workflow(tmp_path, schedule):
    model, arrays = mixed_family_model()
    path = tmp_path / "model.cffgz"
    save_bundle(path, model, arrays)
    loaded = load_bundle(path)
    assert loaded.template == model
    assert loaded.arrays.keys() == arrays.keys()
    for name, source in arrays.items():
        np.testing.assert_array_equal(loaded.arrays[name], source, strict=True)

    arena = compile_template(loaded.template, arrays=loaded.arrays)
    original = compile_template(model, arrays=arrays)
    assert arena.edges == original.edges
    assert arena.member_of == original.member_of
    for attr in ("message_starts", "g_eta_starts", "g_lam_starts"):
        np.testing.assert_array_equal(getattr(arena, attr), getattr(original, attr))
    assert arena.log_params.keys() == original.log_params.keys()
    for name, packed in original.log_params.items():
        np.testing.assert_array_equal(arena.log_params[name], packed, strict=True)
    groups = (*arena.groups, *arena.gauss_groups, *arena.mix_groups, *arena.constraint_groups)
    assert {factor: group.type for group in groups for factor in group.members} == {
        name: spec.type for name, spec in model.factors.items()
    }

    with pytest.raises(CompileError, match="semiring='max'.*discrete BP groups and hard constraints only.*Gaussian/hybrid"):
        compile_template(loaded.template, arrays=loaded.arrays, semiring="max")

    engine = Engine(arena, schedule=schedule)
    tolerance = 1e-8
    state = engine.run(engine.init_state(), 100, tol=tolerance).require_converged()
    discrete = engine.marginals(state)
    np.testing.assert_allclose(discrete["a"], [.4, .6, 0.], atol=tolerance, rtol=0)
    np.testing.assert_allclose(discrete["s"], [.6, .4, 0.], atol=tolerance, rtol=0)
    assert discrete["a"][2] == discrete["s"][2] == 0

    # z = 1.5 tanh(w - .2) + .2 has slope 1.5 at the input cavity mean.
    # Conditioning either allowed Gaussian on the goal leaves the same means
    # and variances: the opposite covariance signs disappear when squared.
    z_var = 1.5**2 * .3 + .2
    x_var = .5**2 * z_var + .4
    innovation_var = x_var + 1.5
    moments = engine.gaussian_marginals(state)
    for edge, mean, variance, cross in (
        ("w", .2, .3, .3 * 1.5 * .5),
        ("z", .2, z_var, z_var * .5),
        ("x", .4, x_var, x_var),
    ):
        actual_mean, actual_cov = moments[edge]
        np.testing.assert_allclose(actual_mean, [mean], atol=tolerance, rtol=0)
        np.testing.assert_allclose(actual_cov, [[variance - cross**2 / innovation_var]],
                                   atol=tolerance, rtol=0)
    # Allowed prior mass times the common predictive density at its mean.
    energy = -math.log(.2 + .3) + .5 * math.log(2 * math.pi * innovation_var)
    assert engine.bfe(state) == pytest.approx(energy, abs=tolerance, rel=0)
    assert engine.objective_metadata["network"]["objective"] == "linearization_frozen_gaussian_bethe"
