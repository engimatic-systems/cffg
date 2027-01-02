"""Conjugate evidence transport against replay in the destination model."""

import numpy as np
import pytest

from cffg.kernels import conj
from cffg.kernels.experience import rebase
from cffg.kernels.families import FAMILIES


def regression(d, dtype, root=False):
    p = conj.MNIW(np.zeros((1, d+1), dtype), np.eye(d+1, dtype=dtype), np.eye(1, dtype=dtype), dtype(3))
    return conj.SquareRootMNIW.from_dense(p) if root else p


def fitted(prior, data):
    n, d = data.shape
    return prior.update_centered(data, np.zeros((n, d, d)), np.ones(n))


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
@pytest.mark.parametrize("root", (False, True))
def test_input_projection_uses_cross_moments_and_intercept(dtype, root):
    source, target = regression(2, dtype, root), regression(1, dtype, root)
    data = np.array([[-3., -1., -2.], [3., 1., 2.]], dtype)
    posterior = fitted(source, data)
    pack = FAMILIES["sqrt_mniw" if root else "mniw"].as_params
    actual = rebase(pack(target), [(1., pack(source), pack(posterior))], keep=np.array([0]))
    replay = pack(fitted(target, data[:, :2]))
    for key, value in replay.items():
        np.testing.assert_allclose(actual[key], value, atol=40*np.finfo(dtype).eps)
    np.testing.assert_allclose(actual["m"], [[2., 0.]], atol=40*np.finfo(dtype).eps)
    assert actual["psi"].item() == pytest.approx(7.)
    assert actual["nu"].item() == 5.
    assert posterior.m[0, 0] == pytest.approx(6/11)


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_niw_merge_uses_two_distinct_source_priors_and_one_destination_prior(dtype):
    pack = FAMILIES["niw"].as_params
    dest = conj.NIW(np.array([0.], dtype), dtype(1), np.eye(1, dtype=dtype), dtype(3))
    pieces = []
    for i, x in enumerate((-2., 2.), 1):
        prior = conj.NIW(np.array([i], dtype), dtype(i), np.array([[i]], dtype), dtype(3+i))
        post = fitted(prior, np.array([[x]], dtype))
        pieces.append((1., pack(prior), pack(post)))
    actual = rebase(pack(dest), pieces)
    replay = pack(fitted(dest, np.array([[-2.], [2.]], dtype)))
    for key, value in replay.items():
        np.testing.assert_allclose(actual[key], value, atol=4*np.finfo(dtype).eps)
    assert actual["psi"].item() == pytest.approx(9.)


def test_count_and_information_deltas_copy_only_experience():
    p, q = {"a": np.array(4.), "b": np.array(6.)}, {"a": np.array(7.), "b": np.array(7.)}
    dest = {"a": np.array(1.), "b": np.array(2.)}
    assert rebase(dest, [(1., p, q)]) == {"a": 4., "b": 3.}
    with pytest.raises(ArithmeticError, match="below"):
        rebase(dest, [(1., q, p)])
    with pytest.raises(ArithmeticError, match="increment"):
        rebase(dict(dest, a=np.array(2.**60)), [(1., p, q)])
    prior = {"eta": np.array([3.]), "precision": np.eye(1)*2}
    post = {"eta": np.array([-2.]), "precision": np.eye(1)*6}
    new = rebase({"eta": np.zeros(1), "precision": np.eye(1)}, [(1., prior, post)])
    np.testing.assert_array_equal(new["eta"], [-5.])
    np.testing.assert_array_equal(new["precision"], [[5.]])
