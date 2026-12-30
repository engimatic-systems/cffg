"""Fixed assignments permit an independent exact predictive refit."""

from fractions import Fraction
import math

import numpy as np
import pytest

from cffg.kernels.bmr import fixed_count_bmr


def refit(prior, counts):
    current = [Fraction(float(a)) for a in prior]
    likelihood = Fraction(1)
    for i, n in enumerate(counts):
        for _ in range(int(n)):
            likelihood *= current[i] / sum(current)
            current[i] += 1
    return likelihood


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_exact_refit_and_nle_sign_with_widely_separated_scales(dtype):
    for scale in (1, 1e-28, 1e28):
        a = np.array([scale, scale], dtype=dtype)
        b = np.array([2*scale, scale], dtype=dtype)
        score = fixed_count_bmr(a, b, [1, 0])
        assert score.delta_log_evidence == pytest.approx(math.log(4/3), abs=4e-14)
        assert score.delta_nle == -score.delta_log_evidence
        assert fixed_count_bmr(a, b, [0, 0]).delta_log_evidence == 0.
    size = 10**6 if dtype == np.float32 else 10**14
    a = np.array([size, size], dtype=dtype)
    b = np.array([size+1, size], dtype=dtype)
    assert fixed_count_bmr(a, b, [size, 0]).delta_log_evidence == pytest.approx(
        math.log(4/3), abs=2e-14
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sparse_transition_table_matches_independent_rational_refits(dtype):
    rng = np.random.default_rng(9)
    a, b, n = (rng.integers(1, 8, size=(3, 21, 21)).astype(dtype) for _ in range(3))
    # Keep structural zeros, one deterministic column and one unobserved column.
    for x in a, b, n:
        x[:, 3::4] = 0
        x[:, 1:, 0] = 0
    n[:, :, 1] = 0
    a /= 2
    b /= 4
    expected = math.fsum(
        math.log(refit(b[u, :, j], n[u, :, j]) / refit(a[u, :, j], n[u, :, j]))
        for u in range(3) for j in range(21)
    )
    score = fixed_count_bmr(a, b, n, axis=1)
    assert score.delta_log_evidence == pytest.approx(expected, abs=2e-11)
    assert fixed_count_bmr(b, a, n, axis=-2).delta_nle == score.delta_log_evidence
    assert fixed_count_bmr(a, a, n, axis=1).delta_log_evidence == 0.


@pytest.mark.parametrize("a,b,n", [
    ([], [], []), ([1., 0], [1., 1], [1, 0]), ([0, 0], [0, 0], [0, 0]),
    ([1., 0], [2., 0], [1, 1]), ([1, 1], [1, 1], [.5, .5]),
    ([1, 1], [1, 1], [1]), ([1, 1], [2, 2], [0, -1]),
    ([-1], [2], [1]), ([1], [np.nan], [1]), ([1], [1], [np.inf]),
    ([1j], [1], [1]), ([1], [1], [True]), ([1], [1], [2**53 + 1]),
])
def test_improper_support_or_nonassignments_fail_before_scoring(a, b, n):
    with pytest.raises(ValueError):
        fixed_count_bmr(a, b, n)
