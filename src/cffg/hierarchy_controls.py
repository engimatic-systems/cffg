"""Map the two-clock joint boundary into a native action-selection graph."""

import numpy as np

from cffg.models.rollout import build_rollout


def controlled_tables(log_transition, log_emission, regimes):
    """Flatten (context, fast state) only after preserving both conditional axes."""
    x = log_transition.shape[-1]
    b = np.exp(np.asarray(log_transition, dtype=float)).reshape(-1, regimes, x, x)
    b /= b.sum(axis=2, keepdims=True)
    joint = np.einsum("urij,rs->urisj", b, np.eye(regimes))
    emission = np.tile(np.exp(np.asarray(log_emission, dtype=float)), (1, regimes))
    emission /= emission.sum(axis=0, keepdims=True)
    return joint.reshape(len(b), regimes*x, regimes*x), emission


def action_window(log_transition, log_emission, regimes, preferences):
    b, a = controlled_tables(log_transition, log_emission, regimes)
    if len(b) < 2:
        raise ValueError("child action planning requires a controlled transition")
    c = np.asarray(preferences, dtype=float)
    if c.shape != (len(a),) or not np.isfinite(c).all() or (c < 0).any() or not c.sum() > 0:
        raise ValueError("supply one finite nonnegative preference per reading")
    return build_rollout(
        "child action", steps=1, d=np.full(b.shape[-1], 1/b.shape[-1]),
        A=a, c=c/c.sum(), e=np.full(len(b), 1/len(b)), Bs=b,
    )
