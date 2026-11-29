"""Compile categorical outcome utilities, in nats, to fixed goal probabilities."""

from bisect import bisect_right
from dataclasses import dataclass
from itertools import chain, pairwise
from math import inf
from operator import index
from typing import Self

import numpy as np


def _vector(values, name):
    # Preserve integer labels and utilities in mixed sequences (including -inf).
    array = np.asarray(values, dtype=object)
    scalars = tuple(v.item() if isinstance(v, np.generic) else v for v in array.flat)
    if array.ndim != 1 or any(type(v) not in (int, float) for v in scalars):
        raise ValueError(f"{name} must be a one-dimensional real numeric vector")
    return scalars


@dataclass(frozen=True)
class GoalSpec:
    """One utility per observation label. Negative infinity excludes a label."""

    utilities: tuple[float, ...]

    def __post_init__(self):
        values = _vector(self.utilities, "utilities")
        if not all(u < inf for u in values):
            raise ValueError("utilities must be finite or negative infinity")
        if not any(u > -inf for u in values):
            raise ValueError("a goal needs at least one finite utility")
        object.__setattr__(self, "utilities", values)

    @classmethod
    def from_utilities(cls, utilities) -> Self:
        """Use the supplied outcome order. One nat multiplies preference odds by e."""
        return cls(utilities)

    @classmethod
    def from_bands(cls, values, *, cuts, utilities) -> Self:
        """Assign a utility to each outcome value. A cut belongs to the upper band."""
        values = _vector(values, "outcome values")
        cuts = _vector(cuts, "cuts")
        if not all(-inf < v < inf for v in chain(values, cuts)):
            raise ValueError("outcome values and cuts must be finite")
        if any(left >= right for left, right in pairwise(cuts)):
            raise ValueError("cuts must be strictly increasing")
        bands = cls.from_utilities(utilities).utilities
        if len(bands) != len(cuts) + 1:
            raise ValueError("supply exactly one more band utility than cuts")
        return cls(tuple(bands[bisect_right(cuts, value)] for value in values))

    def hard_avoid(self, indices) -> Self:
        """Return a new goal with these zero-based outcome indices excluded."""
        utilities = list(self.utilities)
        for item in indices:
            if isinstance(item, (bool, np.bool_)):
                raise ValueError("a forbidden outcome must be an integer index")
            try:
                i = index(item)
            except TypeError as error:
                raise ValueError("a forbidden outcome must be an integer index") from error
            if not 0 <= i < len(utilities):
                raise ValueError(f"forbidden outcome index {i} is out of range")
            utilities[i] = -np.inf
        return type(self).from_utilities(utilities)

    def probabilities(self, dtype=np.float32) -> np.ndarray:
        """Build a normalized float32/64 blob, preserving the declared support."""
        dtype = np.dtype(dtype)
        if dtype not in (np.dtype("float32"), np.dtype("float64")):
            raise ValueError("goal probabilities require float32 or float64")
        # Subtract integral values exactly before converting their differences to float.
        utilities = [int(u) if isinstance(u, float) and u.is_integer() else u
                     for u in self.utilities]
        peak = max(utilities)
        try:
            shifted = np.array([u - peak if u != -inf else -inf for u in utilities], dtype=np.float64)
        except OverflowError as error:
            raise ValueError(f"goal utility spread exceeds the range of {dtype}") from error
        with np.errstate(under="ignore"):
            weights = np.exp(shifted)
            probabilities = (weights / weights.sum()).astype(dtype)
        # Subnormal probabilities can flush to zero in a downstream device kernel.
        live = [u != -inf for u in utilities]
        if np.any(probabilities[live] < np.finfo(dtype).tiny):
            raise ValueError(f"a finite goal utility loses support in {dtype}; reduce its spread")
        return probabilities
