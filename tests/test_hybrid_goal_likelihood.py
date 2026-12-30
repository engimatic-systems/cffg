"""Independent observation-space checks for backward Gaussian goal likelihoods."""

import math

import numpy as np
import pytest

from cffg.vm.hybrid_goal_likelihood import log_integral, observe, pullback, unit


def log_density(error, covariance):
    """Direct normalized joint density, using the represented inputs in float64."""
    sign, logdet = np.linalg.slogdet(covariance)
    assert sign > 0
    return -0.5 * (
        len(error) * math.log(2 * math.pi)
        + logdet
        + error @ np.linalg.solve(covariance, error)
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_backward_path_matches_joint_observation_density(dtype):
    # Three destination coordinates depend on one combination of two root
    # coordinates. The root observation supplies a second direction.
    m, P, A, b, Q, H, h, R, y, G, g, S, z = [
        np.asarray(a, dtype=dtype)
        for a in (
            [1.2, -0.4],
            [[2, 0.8], [0.8, 1]],
            [[1, -2], [-0.5, 1], [2, -4]],
            [0.7, -0.45, 1.1],
            [[0.7, 0.12, -0.2], [0.12, 0.5, 0.05], [-0.2, 0.05, 0.4]],
            [[1, -0.2, 0.3], [0.15, 0.3, 1.1]],
            [-0.3, 0.6],
            [[0.4, -0.12], [-0.12, 0.25]],
            [1.8, -0.8],
            [[1, 1]],
            [0.25],
            [[0.2]],
            [-0.7],
        )
    ]
    future = pullback(observe(unit(3), H, h, R, y), A, b, Q)
    combined = observe(future, G, g, S, z)
    assert np.linalg.matrix_rank(future.matrix) == 1
    assert np.linalg.matrix_rank(combined.matrix) == 2
    actual = log_integral(combined, m, P)

    # Forward construction in the original observation coordinates. The
    # off-diagonal block accounts for the shared random root x.
    m, P, A, b, Q, H, h, R, y, G, g, S, z = [
        a.astype(np.float64) for a in (m, P, A, b, Q, H, h, R, y, G, g, S, z)
    ]
    sensor = H @ A
    cross = G @ P @ sensor.T
    covariance = np.block(
        [[G @ P @ G.T + S, cross], [cross.T, sensor @ P @ sensor.T + H @ Q @ H.T + R]]
    )
    error = np.r_[z - G @ m - g, y - H @ (A @ m + b) - h]
    assert actual == pytest.approx(log_density(error, covariance), abs=2e-12, rel=0)


def test_unit_constant_likelihood_and_normalization_under_change_of_units():
    A = np.zeros((2, 3))
    b = np.array([1.5, -0.25])
    Q = np.array([[1.0, 0.28], [0.28, 0.5]])
    H = np.array([[1.0, 0.8], [-0.5, 1.0]])
    h = np.array([0.4, -0.3])
    R = np.array([[0.5, -0.12], [-0.12, 0.8]])
    y = np.array([0.25, -1.0])
    identity = pullback(unit(2), A, b, Q)
    assert identity.matrix.shape == (0, 3)
    assert identity.target.shape == (0,)
    assert identity.log_scale == 0.0

    constant = pullback(observe(unit(2), H, h, R, y), A, b, Q)
    np.testing.assert_array_equal(constant.matrix, 0)
    expected = log_density(y - H @ b - h, H @ Q @ H.T + R)
    D = np.array([[0, 4.0], [0.5, -2.0]])  # det(D) = -2
    transformed = pullback(observe(unit(2), D @ H, D @ h, D @ R @ D.T, D @ y), A, b, Q)
    for mean, cov in [
        (np.zeros(3), np.eye(3)),
        (np.array([-1e6, 10.0, 4.0]), np.diag([1e4, 1e-4, 2.0])),
    ]:
        assert log_integral(identity, mean, cov) == 0.0
        assert log_integral(constant, mean, cov) == pytest.approx(
            expected, abs=2e-13, rel=0
        )
        assert log_integral(transformed, mean, cov) == pytest.approx(
            expected - math.log(2), abs=2e-13, rel=0
        )


def test_exact_orthogonal_projection_at_unit_scales_is_a_constant():
    # H @ A is zero despite all the entries in both maps being nonzero.
    goal = observe(unit(2), [[1.0, 1.0]], [0.0], [[1.0]], [2.0])
    source = pullback(goal, [[1.0], [-1.0]], [0.0, 0.0], np.eye(2))
    expected = -0.5 * (math.log(6 * math.pi) + 4 / 3)
    for mean in (0.0, 20.0):
        assert log_integral(source, [mean], [[1.0]]) == pytest.approx(
            expected, abs=2e-13, rel=0
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_32_state_coordinates_leave_31_directions_flat(dtype):
    H = np.zeros((1, 32), dtype=dtype)
    H[0, 0] = 1
    I = np.eye(32, dtype=dtype)
    zero = np.zeros(1, dtype=dtype)
    R = np.array([[0.13]], dtype=dtype)
    y = np.array([1.7], dtype=dtype)
    m = np.zeros(32, dtype=dtype)
    m[0] = 0.4
    goal = pullback(observe(unit(32), H, zero, R, y), I, np.zeros_like(m), I)
    np.testing.assert_array_equal(goal.matrix[:, 1:], 0)
    expected = log_density(y.astype(float) - float(m[0]), 2.0 + R.astype(float))
    assert log_integral(goal, m, I) == pytest.approx(expected, abs=3e-14, rel=0)
    m[1:] = np.linspace(-1e7, 1e7, 31, dtype=dtype)
    broad = np.diag(np.array([1.0] + [2**20] * 31, dtype=dtype))
    assert log_integral(goal, m, broad) == pytest.approx(expected, abs=3e-14, rel=0)

    noise_only = observe(unit(32), 0 * H, zero, R, y)
    assert log_integral(noise_only, m, broad) == pytest.approx(
        log_density(y.astype(float), R.astype(float)), abs=3e-14, rel=0
    )


def test_covariance_admission_uses_precision_of_stored_source():
    # Positive in float64, but its weak correlation direction is below the
    # source-precision admission limit in float32. No numerical ridge.
    near = np.nextafter(np.float32(1), np.float32(0))
    R = np.array([[1, near], [near, 1]], dtype=np.float32)
    H, b = np.zeros((2, 1)), np.zeros(2)
    with pytest.raises(ValueError):
        observe(unit(1), H, b, R, b)
    with pytest.raises(ValueError):
        pullback(unit(2), H, b, R)
    with pytest.raises(ValueError):
        log_integral(unit(2), b, R)
    widened = R.astype(np.float64)
    result = observe(unit(1), H, b, widened, b)
    goal = log_integral(result, np.zeros(1), np.eye(1))
    expected = -math.log(2 * math.pi) - 0.5 * math.log(
        (1 - float(near)) * (1 + float(near))
    )
    assert goal == pytest.approx(expected, abs=2e-10, rel=0)


def test_malformed_inputs_and_unrepresentable_log_likelihood_fail():
    I, zero = np.eye(2), np.zeros(2)
    bad_covariances = (
        np.diag([1.0, 0.0]),
        np.array([[1.0, 0.8], [0.0, 1.0]]),
        np.diag([1.0, np.inf]),
    )
    for cov in bad_covariances:
        with pytest.raises(ValueError):
            observe(unit(2), I, zero, cov, zero)
        with pytest.raises(ValueError):
            pullback(unit(2), I, zero, cov)
        with pytest.raises(ValueError):
            log_integral(unit(2), zero, cov)
    with pytest.raises(ValueError):
        observe(unit(3), I, zero, I, zero)
    with pytest.raises(ValueError):
        observe(unit(2), I, zero, I, [0.0, np.nan])
    with pytest.raises(ValueError):
        pullback(unit(3), I, zero, I)
    with pytest.raises(ValueError):
        log_integral(unit(2), np.zeros(3), np.eye(3))
    with pytest.raises((ValueError, FloatingPointError, OverflowError)):
        massive = observe(unit(1), [[0.0]], [0.0], [[1.0]], [1e200])
        log_integral(massive, [0.0], [[1.0]])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_two_precise_goals_at_large_coordinates(dtype):
    # Independent readings y1=y2. Their difference has variance 2r, and
    # their average has variance P+r/2. Cover goals at the prior mean and
    # goals ten prior standard deviations away from the mean.
    y = np.array([1e8], dtype=dtype)
    H = np.ones((1, 1), dtype=dtype)
    b = np.zeros(1, dtype=dtype)
    R = np.array([[1e-16]], dtype=dtype)
    r = float(R[0, 0])
    likelihood = observe(observe(unit(1), H, b, R, y), H, b, R, y)
    for mean, P in ((y, H), (b, np.array([[1e14]], dtype=dtype))):
        total = 2 * float(P[0, 0]) + r
        error = float(y[0]) - float(mean[0])
        expected = (
            -math.log(2 * math.pi)
            - 0.5 * (math.log(r) + math.log(total))
            - error**2 / total
        )
        assert log_integral(likelihood, mean, P) == pytest.approx(
            expected, abs=2e-11, rel=0
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_one_ulp_separated_goals_retain_their_disagreement(dtype):
    first = np.array([2.0**20], dtype=dtype)
    second = np.nextafter(first, dtype(np.inf))
    difference = float(second[0]) - float(first[0])
    R = np.array([[(difference / 4) ** 2]], dtype=dtype)
    H = np.ones((1, 1), dtype=dtype)
    b = np.zeros(1, dtype=dtype)
    r = float(R[0, 0])
    # The average observation lies halfway between the stored goals and
    # may have no representable absolute coordinate. Its offset is exact.
    expected = (
        -math.log(2 * math.pi)
        - 0.5 * (math.log(r) + math.log(2 + r))
        - difference**2 / (4 * r)
        - (difference / 2) ** 2 / (2 + r)
    )
    for a, c in ((first, second), (second, first)):
        likelihood = observe(observe(unit(1), H, b, R, a), H, b, R, c)
        assert log_integral(likelihood, first, H) == pytest.approx(
            expected, abs=2e-11, rel=0
        )


def test_duplicate_informative_directions_have_their_own_sensor_noise():
    H = np.ones((2, 2))
    m = np.zeros(2)
    sigma = 1e-14
    R = np.eye(2) * sigma**2
    for y in (m, np.array([sigma, -sigma])):
        # Eigenvectors are the sum and difference of the sensor readings.
        r = R[0, 0]
        expected = (
            -math.log(2 * math.pi)
            - 0.5 * (math.log(r) + math.log(4 + r))
            - 0.25 * (y.sum() ** 2 / (4 + r) + (y[0] - y[1]) ** 2 / r)
        )
        try:
            goal = observe(unit(2), H, m, R, y)
            actual = log_integral(goal, m, np.eye(2))
        except FloatingPointError:
            # A range refusal is a supported outcome for an unresolved
            # factorization. Any returned evidence must include both sensors.
            continue
        assert actual == pytest.approx(expected, abs=1e-9, rel=0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_large_prior_translation_along_rotated_observation_nullspace(dtype):
    H = np.array([[1.2, -3.4]], dtype=dtype)
    # The power-of-two rescaling is exactly representable in both dtypes.
    mean = dtype(2**28) * np.array([-H[0, 1], H[0, 0]], dtype=dtype)
    R = np.array([[1e-16]], dtype=dtype)
    P = np.eye(2, dtype=dtype) * R[0, 0]
    total = float(R[0, 0]) * (1 + sum(float(h) ** 2 for h in H[0]))
    expected = -0.5 * math.log(2 * math.pi * total)
    try:
        likelihood = observe(unit(2), H, [0], R, [0])
        actual = log_integral(likelihood, mean, P)
    except FloatingPointError:
        return
    assert actual == pytest.approx(expected, abs=2e-10, rel=0)


@pytest.mark.parametrize("dtype,variance", [(np.float32, 1e-16), (np.float64, 1e-10)])
def test_rotated_flat_direction_and_its_one_ulp_perturbation(dtype, variance):
    H = np.array([[1.2, -3.4]], dtype=dtype)
    R = np.array([[variance]], dtype=dtype)
    Q = np.eye(2, dtype=dtype) * R[0, 0]
    m = np.array([1e9], dtype=dtype)
    P = np.ones((1, 1), dtype=dtype)
    zero = np.zeros(1, dtype=dtype)
    for a in (-H[0, 1], np.nextafter(-H[0, 1], dtype(np.inf))):
        A = np.array([[a], [H[0, 0]]], dtype=dtype)
        # H @ A = h0 * delta for the represented inputs. Computing the
        # difference first avoids losing delta in a dot or whitening.
        slope = float(H[0, 0]) * (float(a) + float(H[0, 1]))
        noise = float(R[0, 0]) * (1 + sum(float(h) ** 2 for h in H[0]))
        total = noise + slope**2
        expected = -0.5 * (
            math.log(2 * math.pi * total) + (slope * float(m[0])) ** 2 / total
        )
        try:
            source = pullback(observe(unit(2), H, zero, R, zero), A, np.zeros(2), Q)
            actual = log_integral(source, m, P)
        except FloatingPointError:
            continue
        assert actual == pytest.approx(expected, abs=1e-10, rel=1e-9)

    # A genuinely weak slope without subtractive cancellation remains
    # informative at the large root mean, even with the same noise scales.
    H = np.array([[1.0, 0.0]], dtype=dtype)
    A = np.array([[1e-9], [1.0]], dtype=dtype)
    source = pullback(observe(unit(2), H, zero, R, zero), A, np.zeros(2), Q)
    slope = float(A[0, 0])
    total = 2 * float(R[0, 0]) + slope**2
    expected = -0.5 * (
        math.log(2 * math.pi * total) + (slope * float(m[0])) ** 2 / total
    )
    assert log_integral(source, m, P) == pytest.approx(expected, rel=4e-14)
