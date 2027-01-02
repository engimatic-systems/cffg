"""Compact sum-product rules for ordinal causes and additive categorical logits."""

import numpy as np


def _logs(values):
    import jax.numpy as jnp

    from cffg.kernels.ef import NEG
    return jnp.where(values == NEG, -jnp.inf, values)


def _split(table, cards):
    start = 0
    for size in cards[1:]:
        yield table[..., start:start + size]
        start += size


def _sum_logs(x, *, axis, keepdims=False):
    # A structural zero has zero tangent on the fixed support face.
    import jax.numpy as jnp
    from jax.scipy.special import logsumexp as _logsumexp

    empty = jnp.isneginf(x).all(axis=axis, keepdims=True)
    value = _logsumexp(jnp.where(empty, 0, x), axis=axis, keepdims=True)
    result = jnp.where(empty, -jnp.inf, value)
    return result if keepdims else result.squeeze(axis=axis)


def _add_logs(a, b):
    import jax.numpy as jnp

    empty = jnp.isneginf(a) & jnp.isneginf(b)
    out = jnp.logaddexp(jnp.where(empty, 0, a), jnp.where(empty, 0, b))
    return jnp.where(empty, -jnp.inf, out)


def _cdf(p, *, reverse=False):
    import jax

    return jax.lax.associative_scan(_add_logs, p, axis=p.ndim - 1, reverse=reverse)


def _maximum(p, q):
    """Log mass of the maximum of two independent ordinal variables."""
    import jax.numpy as jnp

    below = jnp.concatenate((jnp.full_like(p[..., :1], -jnp.inf), _cdf(p)[..., :-1]), axis=-1)
    return _add_logs(p + _cdf(q), q + below)


def _reverse_max(likelihood, other):
    """Integrate likelihood(max(level, other)) at each possible level."""
    import jax.numpy as jnp

    tail = _cdf(other + likelihood, reverse=True)
    above = jnp.concatenate((tail[..., 1:], jnp.full_like(tail[..., :1], -jnp.inf)), axis=-1)
    return _add_logs(likelihood + _cdf(other), above)


def _extend_max(previous, cause):
    return _maximum(previous, cause), previous


def _noisy(inputs, params, cards):
    import jax
    import jax.numpy as jnp

    contributions = tuple(_split(_logs(params["causes"]), cards))
    parent = jnp.stack([_sum_logs(t + incoming[:, None, :], axis=-1)
                        for t, incoming in zip(contributions, inputs[1:], strict=True)])

    child, history = jax.lax.scan(_extend_max, _logs(params["leak"]), parent)

    def condition(likelihood, pair):
        previous, cause = pair
        return _reverse_max(likelihood, cause), _reverse_max(likelihood, previous)

    _, response = jax.lax.scan(condition, inputs[0], (history, parent), reverse=True)
    return [child, *(_sum_logs(table + response[i, :, :, None], axis=1)
                     for i, table in enumerate(contributions))]


def _additive(incoming, params, cards, width, reduction):
    from cffg.kernels.logit_tilt import update
    return update(incoming, params, cards, width, reduction)


def _additive_energy(incoming, params, cards):
    from cffg.kernels.logit_tilt import energy
    return energy(incoming, params, cards)


def _additive_joint(incoming, params, cards, roles=None):
    from cffg.kernels.logit_tilt import log_joint
    return log_joint(incoming, params, cards, roles)


def _mode(rule):
    from cffg.kernels.bindings import DiscreteMode

    def evaluate(incoming, params, cards):
        inputs = [_logs(incoming[:, role, :k]) for role, k in enumerate(cards)]
        return inputs, rule(inputs, params, cards)

    def message(incoming, params, cards, width, reduction):
        import jax.numpy as jnp
        from cffg.kernels.ef import NEG
        _, outputs = evaluate(incoming, params, cards)
        rows = []
        for value, k in zip(outputs, cards, strict=True):
            normalizer = _sum_logs(value, axis=-1, keepdims=True)
            normalized = value - jnp.where(jnp.isneginf(normalizer), 0, normalizer)
            row = jnp.where(jnp.isneginf(normalized), NEG, normalized)
            rows.append(jnp.pad(row, ((0, 0), (0, width-k)), constant_values=NEG))
        return jnp.stack(rows, axis=1)

    def energy(incoming, params, cards):
        import jax.numpy as jnp
        inputs, outputs = evaluate(incoming, params, cards)
        log_z = _sum_logs(inputs[0] + outputs[0], axis=-1)
        total = -log_z
        for d, likelihood in zip(inputs, outputs, strict=True):
            log_belief = d + likelihood
            z = _sum_logs(log_belief, axis=-1, keepdims=True)
            weight = jnp.exp(log_belief - jnp.where(jnp.isneginf(z), 0, z))
            total = total + (weight * jnp.where(jnp.isneginf(d), 0, d)).sum(axis=-1)
        return total

    return DiscreteMode(message, energy)


def _noisy_supported(incoming, params, cards, *, xp=None):
    if xp is None:
        import jax.numpy as xp

    from cffg.kernels.ef import NEG
    live = params["leak"] != NEG
    for support, table in zip(incoming[1:], _split(params["causes"], cards), strict=True):
        trigger = xp.any((table != NEG) & support[:, None, :], axis=-1)
        # At level k, at least one of the two sources takes exactly k.
        live = ((live & (xp.cumsum(trigger, axis=1) > 0))
                | (trigger & (xp.cumsum(live, axis=1) > 0)))
    return (live & incoming[0]).any(axis=-1)


def _additive_supported(incoming, params, cards):
    import jax.numpy as jnp

    return jnp.stack([jnp.any(m, axis=-1) for m in incoming]).all(axis=0)


def _selected_columns(table, cards, labels):
    """One packed column per parent and member, with all child levels."""
    import jax.numpy as jnp

    offsets = np.cumsum((0, *cards[1:-1]), dtype=np.int32)
    columns = offsets + labels[:, 1:]
    return jnp.take_along_axis(table, columns[:, None, :], axis=2)


def _noisy_assignment(params, cards, labels):
    import jax
    import jax.numpy as jnp

    selected = _selected_columns(params["causes"], cards, labels)
    causes = jnp.moveaxis(_logs(selected), -1, 0)
    child, _ = jax.lax.scan(_extend_max, _logs(params["leak"]), causes)
    return child[jnp.arange(len(labels)), labels[:, 0]]


def _center(value):
    return value - value.max(axis=1, keepdims=True)


def _additive_assignment(params, cards, labels):
    import jax.numpy as jnp
    from jax.nn import log_softmax

    columns = _selected_columns(params["weights"], cards, labels)
    logits = _center(params["bias"]) + _center(columns).sum(axis=-1)
    return log_softmax(logits, axis=1)[jnp.arange(len(labels)), labels[:, 0]]


def _dense_noisy(params, cards):
    """An explicitly requested joint readout necessarily has Cartesian size."""
    import jax.numpy as jnp

    p = _logs(params["leak"])
    for i, table in enumerate(_split(_logs(params["causes"]), cards)):
        table = jnp.moveaxis(table, 1, -1)
        table = table.reshape((table.shape[0],) + (1,) * i + table.shape[1:])
        p = _maximum(p[..., None, :], table)
    return jnp.moveaxis(p, -1, 1)


def _dense_additive(params, cards):
    from jax.nn import log_softmax

    total = _center(params["bias"]).reshape((*params["bias"].shape, *(1,)*(len(cards)-1)))
    for i, h in enumerate(_split(params["weights"], cards)):
        dims = (1,) * i + (cards[i+1],) + (1,) * (len(cards)-2-i)
        total = total + _center(h).reshape(h.shape[:2] + dims)
    return log_softmax(total, axis=1)


def _fixed_support_gain(cards):
    # Each input cavity contributes a conditional expectation; log normalization
    # subtracts another expectation of the same perturbation.
    return 2 * (len(cards) - 1)


def install(register, kernel, hostile):
    from cffg.core.ir import FACTOR_TYPES
    from cffg.core.metadata import BUILTIN_KERNELS
    from cffg.kernels.bindings import DiscreteBinding, DiscreteMode, FixedSupportBound, ParameterSpec

    def child(sizes):
        return (sizes["out"],)

    def stacked(sizes):
        return sizes["out"], sum(size for role, size in sizes.items() if role != "out")

    for name, names, rule, potential, supported, assignment in (
        ("noisy_max", ("leak", "causes"), _noisy, _dense_noisy, _noisy_supported, _noisy_assignment),
        ("additive_logit", ("bias", "weights"), _additive, _dense_additive, _additive_supported,
         _additive_assignment),
    ):
        specs = {role: ParameterSpec(shape, role,
                                     "probability_to_log" if name == "noisy_max" else "identity",
                                     0 if name == "noisy_max" else None)
                 for role, shape in zip(names, (child, stacked), strict=True)}

        def pack(template, members, resolved, roles=names, ordinal=name == "noisy_max"):
            from cffg.kernels.packing import CompileError, _log_of, _stochastic
            values = {role: [] for role in roles}
            for member in members:
                for role in roles:
                    value = resolved[template.factors[member].param_blobs[role]]
                    if ordinal:
                        _stochastic(member, value, role=role)
                        value = _log_of(value)
                    elif not np.isfinite(value).all():
                        raise CompileError(f"factor {member!r}: {role} must contain finite logits")
                    values[role].append(value)
            return {role: np.stack(rows) for role, rows in values.items()}

        ordinal = name == "noisy_max"
        bp = _mode(rule) if ordinal else DiscreteMode(rule, _additive_energy)
        bound = FixedSupportBound(bp.message, _fixed_support_gain) if ordinal else None
        register(kernel(FACTOR_TYPES[name], *BUILTIN_KERNELS[name], hostile=hostile,
                        binding=DiscreteBinding(("out",), specs, names, pack, potential,
                                                bp, semirings=frozenset({"sum"}), supported=supported,
                                                fixed_support_bound=bound, assignment=assignment,
                                                variational_log_joint=None if ordinal else _additive_joint)))
