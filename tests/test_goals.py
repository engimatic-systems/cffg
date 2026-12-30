"""Calibrated categorical preferences and the fixed C consumed by native GFE."""

import subprocess
import sys

import numpy as np
import pytest

from cffg.core import GoalSpec


def test_nats_control_odds_and_equal_utilities_split_mass():
    utilities = np.array([0.0, np.log(3.0), np.log(3.0), -np.inf])
    goal = GoalSpec.from_utilities(utilities)
    utilities[:] = 99.0
    default = goal.probabilities()
    assert default.dtype == np.float32
    np.testing.assert_allclose(default, [1 / 7, 3 / 7, 3 / 7, 0], rtol=2e-7, atol=0)
    p = goal.probabilities(dtype=np.float64)
    assert p.dtype == np.float64
    np.testing.assert_allclose(p, [1 / 7, 3 / 7, 3 / 7, 0], rtol=2e-15, atol=0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_common_utility_shift_preserves_goal_at_large_offsets(dtype):
    u = np.array([-2.0, -np.inf, 1.0, 0.0])
    p = GoalSpec.from_utilities(u).probabilities(dtype=dtype)
    for offset in (2**20, -(2**20)):
        shifted = GoalSpec.from_utilities(u + offset).probabilities(dtype=dtype)
        np.testing.assert_allclose(shifted, p, rtol=8 * np.finfo(dtype).eps, atol=0)


def test_excluding_an_outcome_preserves_one_nat_gap_between_large_integers():
    base = 2**60
    reference = np.array([1.0, np.e, 0.0]) / (1 + np.e)
    full = GoalSpec.from_utilities([base, base + 1, base + 2])
    for goal in (
        full.hard_avoid([2]),
        GoalSpec.from_utilities([base, base + 1, -np.inf]),
        GoalSpec.from_utilities([float(base), base + 1, -np.inf]),
    ):
        np.testing.assert_allclose(
            goal.probabilities(dtype=np.float64), reference, atol=0, rtol=2e-15
        )


def test_large_integer_cut_distinguishes_neighboring_values():
    base = 2**60
    goal = GoalSpec.from_bands(
        [base, base + 1, 0.0], cuts=[base + 1], utilities=[0.0, np.log(2.0)]
    )
    np.testing.assert_allclose(goal.probabilities(), [0.25, 0.5, 0.25])


def test_bands_apply_upper_cut_rule_in_original_outcome_order():
    # Values are deliberately unsorted; two outcomes occupy the middle band.
    values = [2.0, np.nextafter(1.0, -np.inf), 1.0, 3.0, np.nextafter(2.0, -np.inf)]
    p = GoalSpec.from_bands(
        values, cuts=[1.0, 2.0], utilities=[-np.inf, 0.0, np.log(4.0)]
    ).probabilities(dtype=np.float64)
    np.testing.assert_allclose(p, [0.4, 0.0, 0.1, 0.4, 0.1], rtol=2e-15, atol=0)
    flat = GoalSpec.from_bands([7, 12, 500], cuts=[], utilities=[9.0])
    np.testing.assert_allclose(flat.probabilities(), [1 / 3] * 3)


def test_4096_outcomes_keep_sparse_support_and_absolute_band_mass():
    values = np.arange(-2048, 2048)
    goal = GoalSpec.from_bands(
        values, cuts=[0, 1024], utilities=[-np.inf, 0.0, np.log(3.0)]
    )
    p = goal.probabilities()
    np.testing.assert_array_equal(
        p, np.repeat([0.0, 1 / 4096, 3 / 4096], [2048, 1024, 1024])
    )
    assert p.sum(dtype=np.float64) == 1


def test_hard_avoid_is_immutable_and_renormalizes_surviving_odds():
    original = GoalSpec.from_utilities(np.log([2.0, 3.0, 5.0, 7.0]))
    masked = original.hard_avoid(np.int64(i) for i in (3, 1, 1))
    np.testing.assert_allclose(original.probabilities(), np.array([2, 3, 5, 7]) / 17)
    np.testing.assert_allclose(masked.probabilities(), np.array([2, 0, 5, 0]) / 7)
    np.testing.assert_array_equal(masked.hard_avoid([0]).probabilities(), [0, 0, 1, 0])
    np.testing.assert_allclose(masked.probabilities(), np.array([2, 0, 5, 0]) / 7)
    with pytest.raises(ValueError):
        masked.hard_avoid([0, 2]).probabilities()


@pytest.mark.parametrize("indices", [[-1], [2], [True], [np.bool_(False)], [0.5], 0])
def test_avoid_uses_nonnegative_integer_outcome_indices(indices):
    goal = GoalSpec.from_utilities([0.0, 1.0])
    with pytest.raises((ValueError, TypeError, IndexError)):
        goal.hard_avoid(indices)


@pytest.mark.parametrize(
    "utilities",
    [
        [],
        1.0,
        [[0.0, 1.0]],
        [np.nan, 0.0],
        [np.inf, -np.inf],
        [-np.inf, -np.inf],
        [1.0 + 2.0j, 0.0],
    ],
)
def test_invalid_utility_vectors_are_rejected(utilities):
    with pytest.raises((ValueError, TypeError)):
        GoalSpec.from_utilities(utilities).probabilities()


@pytest.mark.parametrize(
    "values,cuts,utilities",
    [
        ([], [], [0]),
        ([[1.0]], [], [0]),
        ([np.nan], [], [0]),
        ([np.inf], [], [0]),
        ([1], [[2]], [0, 1]),
        ([1], [np.nan], [0, 1]),
        ([1], [2, 1], [0, 1, 2]),
        ([1], [1, 1], [0, 1, 2]),
        ([1], [2], [0]),
        ([1], [0], [0, np.inf]),
    ],
)
def test_invalid_band_definitions_are_rejected(values, cuts, utilities):
    with pytest.raises((ValueError, TypeError)):
        GoalSpec.from_bands(values, cuts=cuts, utilities=utilities).probabilities()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_rejects_loss_of_positive_normal_support_in_requested_dtype(dtype):
    # A single unit-weight competitor leaves the rare probability normal.
    # A second one makes its normalized mass subnormal in the target dtype.
    rare = np.log(float(np.finfo(dtype).tiny)) + 0.2
    p = GoalSpec.from_utilities([0.0, rare]).probabilities(dtype=dtype)
    assert p[1] >= np.finfo(dtype).tiny
    np.testing.assert_allclose(p[1], np.exp(rare), rtol=8 * np.finfo(dtype).eps, atol=0)
    for tail in (rare, -1e4):
        with pytest.raises(ValueError):
            GoalSpec.from_utilities([0.0, 0.0, tail]).probabilities(dtype=dtype)
    if dtype is np.float32:
        assert (
            GoalSpec.from_utilities([0.0, 0.0, rare]).probabilities(dtype=np.float64)[2]
            > 0
        )


def test_authoring_via_public_import_needs_no_jax():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
class NoJax:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'jax', 'jaxlib', 'equinox'}:
            raise AssertionError('goal authoring imported ' + fullname)
sys.meta_path.insert(0, NoJax())
from cffg.core import GoalSpec
from cffg.core.goals import GoalSpec as GoalModuleSpec
assert GoalSpec is GoalModuleSpec
goal = GoalSpec.from_bands([2., 4., 6.], cuts=[4.], utilities=[0., 1.])
assert tuple(goal.hard_avoid([0]).probabilities()) == (0., .5, .5)
assert not {'jax', 'jaxlib', 'equinox'} & sys.modules.keys()
""",
        ],
        check=True,
    )


def test_bundle_preserves_hard_zero_in_native_fixed_goal(tmp_path):
    import jax

    from cffg import Engine, compile_template, load_bundle, save_bundle
    from cffg.compiler.compiled import NEG
    from test_gfe import make_model

    c = GoalSpec.from_utilities([0.0, 1.0]).hard_avoid([1]).probabilities()
    a = np.eye(2, dtype=np.float32)
    d = np.array([0.6, 0.4], dtype=np.float32)
    path = tmp_path / "goal.cffgz"
    save_bundle(path, make_model(a, c, d), {"A": a, "c": c, "d": d})
    restored = load_bundle(path)
    assert restored.arrays["c"].dtype == np.float32
    np.testing.assert_array_equal(restored.arrays["c"], [1.0, 0.0])
    with jax.enable_x64(False):
        engine = Engine(compile_template(restored.template, arrays=restored.arrays))
        (group,) = engine.arena.gfe_groups
        assert not group.goal_learned
        row = np.asarray(engine.init_state().params[group.name + ":c"])[0]
    assert row.dtype == np.float32
    np.testing.assert_array_equal(row, np.array([0.0, NEG], dtype=row.dtype))


def test_fixed_goal_changes_native_posterior_and_energy_by_calibrated_amount():
    from cffg import Engine, compile_template
    from test_gfe import make_model

    # With identity observations the native objective is KL(z||d) + KL(z||C).
    a = np.eye(2)
    d = np.array([0.7, 0.3])
    c = GoalSpec.from_utilities([0.0, np.log(3.0)]).probabilities(dtype=np.float64)
    engine = Engine(
        compile_template(make_model(a, c, d), arrays={"A": a, "d": d, "c": c})
    )
    result = engine.run(engine.init_state(), 12, tol=1e-10)
    state = result.require_converged()
    root = np.sqrt(d * np.array([0.25, 0.75]))
    np.testing.assert_allclose(
        engine.marginals(state)["z"], root / root.sum(), atol=1e-8, rtol=0
    )
    np.testing.assert_allclose(
        engine.bfe(state), -2 * np.log(root.sum()), atol=1e-8, rtol=0
    )
