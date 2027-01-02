"""Compensated arithmetic and recipient-excluding message sums."""

import jax
import jax.numpy as jnp


def _two_sum(a, b):
    """Knuth's error-free sum for finite inputs and a representable result."""
    # Each intermediate must round once, including under XLA compilation.
    rounded = jax.lax.optimization_barrier
    high = rounded(a + b)
    b_part = rounded(high - a)
    a_part = rounded(high - b_part)
    return high, rounded(a - a_part) + rounded(b - b_part)


_round = jax.lax.optimization_barrier


def _split_mantissa(x):
    """Round to the upper half of the significand for Dekker's product residual."""
    word = jnp.uint32 if x.dtype == jnp.float32 else jnp.uint64
    bits = 12 if x.dtype == jnp.float32 else 27
    raw = jax.lax.bitcast_convert_type(x, word)
    upper = (raw + word(1 << (bits - 1))) & ~word((1 << bits) - 1)
    high = jax.lax.bitcast_convert_type(upper, x.dtype)
    return high, _round(x - high)


def _two_product(a, b):
    """Rounded product and its low word when split products are representable."""
    ah, al = _split_mantissa(a)
    bh, bl = _split_mantissa(b)
    # Canonicalize signed zero to force a rounded product before subtraction.
    # A backend can still contract a multiply through an optimization barrier.
    prod = _round(a * b)
    prod = jnp.where(prod == 0, 0., prod)
    err = _round(_round(ah * bh) - prod)
    err = _round(err + _round(ah * bl))
    err = _round(err + _round(al * bh))
    err = _round(err + _round(al * bl))
    return prod, err


def subtract_product(base, left, right):
    """Evaluate base - left @ right when almost all significant digits can cancel."""
    def subtract(i, carry):
        high, low = carry
        product, tail = _two_product(left[:, i, None], right[None, i, :])
        high, error = _two_sum(high, -product)
        return high, low + (error - tail)

    high, low = jax.lax.fori_loop(0, left.shape[1], subtract, (base, jnp.zeros_like(base)))
    return high + low


def add(high, low, increment, *, count=False):
    """Accumulate one rounded increment; counts must still resolve a whole trial."""
    increment = jax.lax.optimization_barrier(increment)
    total, error = _two_sum(high, increment)
    tail, lost = _two_sum(low, error)
    new_high, new_low = _two_sum(total, tail)
    # After cancellation or a carry to the high word there may be room for
    # the discarded bits. Renormalize once more, including half-ULP ties.
    tail, lost = _two_sum(new_low, lost)
    new_high, new_low = _two_sum(new_high, tail)
    ok = jnp.asarray(True)
    if count:
        # Tiny responsibility tails can round at the low word in a healthy
        # accumulator. Reject lost mass if even one whole trial is unresolved.
        # At +2**p the next float is two units away. At -2**p the
        # positive neighbor is still one unit away (p includes the hidden bit).
        unit_limit = float(2**(jnp.finfo(new_low.dtype).nmant + 1))
        resolves_unit = (new_low >= -unit_limit) & (new_low < unit_limit)
        ok = jnp.all((lost == 0) | resolves_unit)
    return (jnp.where(increment != 0, new_high, high),
            jnp.where(increment != 0, new_low, low), ok)


def canonical(high, low):
    """The high word is a nearest float; either endpoint represents a midpoint."""
    rounded = jax.lax.optimization_barrier(high + low)
    # Round-to-nearest either returns high or chooses the other endpoint
    # of an exact midpoint. In that case their difference is exactly 2*low.
    displacement = jax.lax.optimization_barrier(rounded - high)
    return jnp.all(jnp.isfinite(rounded) & ((rounded == high) | (0.5 * displacement == low)))


def sum_other_legs(values):
    """Exclusive sums for arrays shaped [members, legs, ...], in linear space.

    Total-minus-self can erase weak information beside a strong recipient.
    Prefix and suffix sums exclude that recipient before any addition.
    """
    values = jnp.asarray(values)
    zero = jnp.zeros_like(values[:, :1])
    prefix = jnp.cumsum(values[:, :-1], axis=1, dtype=values.dtype)
    suffix = jnp.cumsum(values[:, :0:-1], axis=1, dtype=values.dtype)[:, ::-1]
    return (jnp.concatenate((zero, prefix), axis=1)
            + jnp.concatenate((suffix, zero), axis=1))
