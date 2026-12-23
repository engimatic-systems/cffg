import sys
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.noumenal.bank import Bank, checked, reduce_bank
from experiments.noumenal.reversal import replay, reference, tape

sys.path.pop(0)


@pytest.mark.parametrize("x64", [False, True])
def test_sparse_large_states_modes_and_cost(x64):
    with jax.enable_x64(x64):
        b = Bank(
            jnp.array([-100.0, -100.0, -100.0, -jnp.inf]),
            jnp.array([0, 0, 1, 1]),
            jnp.array([[100.0, 2.0], [-100.0, 2.0], [0.0, 1.0], [jnp.nan, 0.0]]),
            jnp.tile(jnp.eye(2), (4, 1, 1)),
        )
        out = checked(b, 2)
        np.testing.assert_allclose(jnp.exp(out.bank.logw), [2 / 3, 1 / 3], rtol=2e-6)
        np.testing.assert_array_equal(out.bank.mode, [0, 1])
        np.testing.assert_allclose(out.bank.cov[0], np.diag([10001.0, 1.0]), rtol=2e-6)
        assert out.local_cost_sum == pytest.approx(np.log(10001.0) / 3, rel=2e-6)
        assert not reduce_bank(b, 1).valid
        y = tape(24)[1]
        values, valid = jax.jit(lambda z: replay(z, 8))(jnp.array(y))
        assert bool(valid)
        np.testing.assert_allclose(
            values, reference(y), atol=4e-6 if not x64 else 1e-12
        )


def test_zeros_not_revived_and_invalid_inputs_fail():
    b = Bank(
        jnp.array([-jnp.inf, 0.0]),
        jnp.zeros(2, int),
        jnp.ones((2, 1)),
        jnp.ones((2, 1, 1)),
    )
    out = checked(b, 2)
    assert jnp.isneginf(out.bank.logw[1])
    for bad in (-jnp.inf, jnp.inf, jnp.nan):
        assert not reduce_bank(b._replace(logw=jnp.full((2,), bad)), 2).valid
    assert not reduce_bank(b._replace(cov=-b.cov), 1).valid
    # An improper incoming Gaussian cannot be silently converted to a point.
    assert not reduce_bank(b._replace(cov=jnp.zeros_like(b.cov)), 1).valid


def test_local_forward_bound_does_not_order_future_evidence():
    from scipy.stats import norm
    from scipy.integrate import quad

    b = Bank(
        jnp.log(jnp.asarray([0.5, 0.5])),
        jnp.zeros(2, int),
        jnp.asarray([[-3.0], [3.0]]),
        jnp.ones((2, 1, 1)),
    )
    out = checked(b, 1)
    sd = np.sqrt(float(out.bank.cov[0, 0, 0]))

    def p(x, s=1.0):
        return 0.5 * (norm.pdf(x, -3, s) + norm.pdf(x, 3, s))

    kl = quad(lambda x: p(x) * np.log(p(x) / norm.pdf(x, 0, sd)), -25, 25)[0]
    assert 0 < kl <= float(out.local_cost_sum)

    def delta(y):
        return np.log(p(y, np.sqrt(1.1))) - norm.logpdf(y, 0, np.sqrt(sd**2 + 0.1))

    assert delta(0) < 0 < delta(3)
