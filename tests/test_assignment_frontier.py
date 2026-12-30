"""Independent assignment checks, with exact zeros and unoccupied labels."""

from fractions import Fraction
from itertools import permutations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cffg.vm.matching import conditional_assignments, has_injection


def test_augmenting_paths_and_conditional_ties():
    rng = np.random.default_rng(611)
    n, k = 4, 6
    masks = rng.random((48, n, k)) < .44
    integer_costs = rng.integers(-2, 3, size=masks.shape)
    expected = []
    for mask, values in zip(masks, integer_costs, strict=True):
        terms = [{int(j): Fraction(int(row[j]), 8) for j in np.flatnonzero(allowed)}
                 for allowed, row in zip(mask, values, strict=True)]
        # A strict improvement below a float64 ulp still beats an earlier tuple.
        if 4 in terms[2]:
            terms[2][4] -= Fraction(1, 2**70)
        targets = {}
        for p in permutations(range(k), n):
            if all(x in t for t, x in zip(terms, p, strict=True)):
                cost = sum(t[x] for t, x in zip(terms, p, strict=True))
                targets[p[1]] = min(targets.get(p[1], (cost, p)), (cost, p))
        assert conditional_assignments(terms, 1) == targets
        assert conditional_assignments(terms, None) == ({None: min(targets.values())} if targets else {})
        expected.append(bool(targets))
    np.testing.assert_array_equal(jax.jit(jax.vmap(has_injection))(masks), expected)

    wide = np.ones((48, 52), bool)
    hall = wide.copy()
    hall[:40, 39:] = False
    np.testing.assert_array_equal(jax.vmap(has_injection)(jnp.stack((hall, wide))), [False, True])
    assert conditional_assignments([dict.fromkeys(range(52), 0) for _ in range(48)],
                                   None)[None][1] == tuple(range(48))
