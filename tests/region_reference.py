"""Finite D25 test oracles. Dense tables grow as the product of the cut widths."""

import json
from math import prod

import numpy as np
from scipy.special import logsumexp, softmax, xlogy

from cffg.compiler.compiled import NEG


def entropy(p):
    return -xlogy(p, p).sum()


def encode(log_likelihood, axes, owners, *, evidence, versions, conditional):
    """Record only the interior likelihood. The exterior prior must remain outside."""
    values = np.asarray(log_likelihood)
    if values.shape != tuple(axes.values()) or not np.isfinite(values).all():
        raise ValueError("invalid joint likelihood")
    ids = np.flatnonzero(values != NEG)
    if not len(ids):
        raise ValueError("impossible region")
    live = values.ravel()[ids].astype(float)
    scale = float(logsumexp(live))
    return json.dumps(dict(axes=list(axes.items()), ids=ids.tolist(),
                           log_mass=(live-scale).tolist(), log_scale=scale,
                           replaces=owners, observations=evidence, revisions=versions,
                           conditional=conditional), allow_nan=False)


def read(record, axes, *, evidence, versions):
    """Exact identity check, then reconstruct in the declared row-major order."""
    row = json.loads(record)
    if (row["axes"] != [[key, n] for key, n in axes.items()]
            or row["observations"] != evidence or row["revisions"] != versions):
        raise ValueError("stale separator")
    likelihood = np.zeros(prod(axes.values()))
    likelihood[row["ids"]] = np.exp(row["log_mass"])
    return likelihood.reshape(tuple(axes.values())), -row["log_scale"], row


def log_weights(prob):
    return np.log(prob, where=prob > 0, out=np.full_like(prob, NEG))


def outgoing(engine, state, edge, owner):
    """Read one direction even if the incoming cavity has exact zeros."""
    wire = engine.arena.edges[edge]
    names = [factor for factor, _ in engine.arena.endpoints[edge]]
    slot = (wire.slot0, wire.slot1)[names.index(owner)]
    logs = np.asarray(state.messages[engine.arena.message_indices(slot, wire.card)])
    if np.all(logs == NEG):
        raise ValueError("empty cavity")
    return softmax(np.where(logs == NEG, -np.inf, logs.astype(float)))


def signed(engine, state):
    report = engine.fe_breakdown(state)
    entries = {(row.owner_kind, row.owner_name): row.total for row in report.entries}
    assert len(entries) == len(report.entries)
    return entries


def delta(old, new):
    added = sum(new[o] for o in new.keys() - old.keys())
    removed = sum(old[o] for o in old.keys() - new.keys())
    kept = sum(new[o] - old[o] for o in new.keys() & old.keys())
    return added - removed + kept
