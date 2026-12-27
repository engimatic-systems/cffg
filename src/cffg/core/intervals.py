"""Source geometry and tail validation for portable interval messages."""

import numpy as np


def host_cells(lower, upper, height, count, *, dtype):
    """Validate source and working geometry; reject rounding away a supported cell or gap."""
    arrays = tuple(np.asarray(x) for x in (lower, upper, height))
    count = np.asarray(count)
    if not all(a.dtype in (np.float32, np.float64) for a in arrays):
        raise ValueError("interval endpoints and log heights must be floating point")
    low, high, h = arrays
    if low.ndim != 2 or high.shape != low.shape or h.shape != low.shape:
        raise ValueError(
            "interval endpoint and log-height arrays must have identical 2D shapes"
        )
    if (
        count.dtype.kind not in "iu"
        or count.shape != low.shape[:1]
        or np.any(count < 0)
        or np.any(count > low.shape[1])
    ):
        raise ValueError("invalid interval cell counts")
    live = np.arange(low.shape[1]) < count[:, None]
    for l, u, heights in (arrays, tuple(a.astype(dtype) for a in arrays)):
        if (
            np.any(live & ~(l < u))
            or np.any(live & ~np.isfinite(heights))
            or np.any(live[:, 1:] & (l[:, 1:] < u[:, :-1]))
        ):
            raise ValueError("invalid or unresolved interval boundaries or heights")
        if (
            np.any(live & (np.isfinite(low) != np.isfinite(l)))
            or np.any(live & (np.isfinite(high) != np.isfinite(u)))
            or np.any(
                live[:, 1:] & ((low[:, 1:] > high[:, :-1]) != (l[:, 1:] > u[:, :-1]))
            )
        ):
            raise ValueError(
                "interval boundaries or gaps unresolved in working precision"
            )
    return (
        *(np.where(live, a, 0).astype(dtype) for a in arrays),
        count.astype(np.int32),
    )


def source_message(params, blobs, dtype):
    lo, hi, h, count, tails = (np.asarray(params[k]) for k in blobs)
    if any(v.dtype not in (np.float32, np.float64) for v in (lo, hi, h)):
        raise ValueError("interval endpoints and log heights must be floats")
    if (
        tails.dtype != np.bool_
        or count.dtype.kind not in "iu"
        or np.any(count < 0)
        or np.any(count > lo.shape[1])
        or np.any(tails & (count[:, None] == 0))
    ):
        raise ValueError("invalid interval tail flags or counts")
    # Keep the bundle's finite-numeric-blob contract. Only explicitly flagged
    # outer cells acquire an infinite endpoint in the executable message.
    index = np.arange(lo.shape[1])
    left = tails[:, 0, None] & (index == 0)
    right = tails[:, 1, None] & (index == count[:, None] - 1)
    if np.any(left & (lo != 0)) or np.any(right & (hi != 0)):
        raise ValueError("unbounded interval endpoint placeholders must be zero")
    return host_cells(
        np.where(left, -np.inf, lo), np.where(right, np.inf, hi), h, count, dtype=dtype
    )
