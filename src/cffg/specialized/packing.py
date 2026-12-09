"""Family-owned concentration, probability, covariance and mixed-factor packing."""

import numpy as np

from cffg.compiled import NEG
from cffg.compiler_errors import CompileError
from cffg.core.ir import Template
from cffg.registered.packing import pack_gaussian_parameters


def requirement_arrays(requirement, resolved):
    return {source.blob: resolved[source.blob] for source in requirement.inputs}


def declared_parameters(requirement, packed):
    values = {f"{requirement.owner}:{key}": value for key, value in packed.items()}
    expected = {destination.name for destination in requirement.destinations}
    if set(values) != expected:
        raise CompileError(
            f"plan {requirement.owner!r}: packed keys {sorted(values)} "
            f"do not match declared destinations {sorted(expected)}"
        )
    return values


def parameter_priors(template, drafts, resolved):
    """Keep failed concentration claims and the combined orphan diagnostic."""
    concentrations, goals, problems, consumed = {}, {}, [], set()
    for claim in drafts.parameters:
        shape, prior_name = claim.layout.shape, claim.prior
        if claim.problem:
            problems.append(claim.problem)
            continue
        prior = template.factors[prior_name]
        alpha0 = resolved[prior.param_blobs["counts"]]
        if alpha0.shape != shape:
            problems.append(
                f"Dirichlet prior {prior_name!r}: concentration shape {alpha0.shape} "
                f"!= likelihood table shape {shape}"
            )
            continue
        if not np.all(np.isfinite(alpha0)) or not np.all(alpha0 > 0):
            problems.append(
                f"Dirichlet prior {prior_name!r}: concentrations must be finite and > 0"
            )
            continue
        likelihood = claim.layout.likelihood
        concentrations[likelihood] = alpha0
        consumed.update((likelihood, prior_name))
        if claim.is_goal:
            goals[likelihood] = alpha0
    orphan_priors = [name for name in drafts.prior_names if name not in consumed]
    if orphan_priors:
        problems.append(
            "dirichlet factors are parameter priors and must face a supported "
            f"mean-field likelihood; unpaired: {orphan_priors}"
        )
    return concentrations, goals, problems


def pack_dirichlet(draft, concentrations):
    return {
        draft.arrays.destinations[0].name: np.stack(
            [concentrations[member] for member in draft.plan.members]
        )
    }


def pack_gfe(draft, goals, goal_priors, resolved):
    group = draft.plan
    ko, ki = group.cards
    sources = {
        (source.factor, source.role): resolved[source.blob]
        for source in draft.arrays.inputs
    }
    la, lc = [], []
    for obs_name, goal_name in zip(group.members, goals, strict=True):
        a = sources[obs_name, "matrix"]
        _expect(obs_name, a, (ko, ki))
        if group.learned:
            if not np.all(a > 0):
                raise CompileError(f"factor {obs_name!r}: Dirichlet counts must be > 0")
            la.append(a)
        else:
            _stochastic(obs_name, a, role="matrix")
            la.append(_log_of(a))
        if group.goal_learned:
            c_alpha0 = goal_priors[goal_name]
            _expect(goal_name, c_alpha0, (ko,))
            lc.append(c_alpha0)
        else:
            c = sources[goal_name, "statistic"]
            _expect(goal_name, c, (ko,))
            _stochastic(goal_name, c[:, None], role="statistic")
            lc.append(_log_of(c))
    a_key, c_key = (destination.name for destination in draft.arrays.destinations)
    return {a_key: np.stack(la), c_key: np.stack(lc)}


def pack_transition_gfe(draft, resolved, template):
    group = draft.plan
    ko, ki, ku = group.cards
    sources = {source.factor: resolved[source.blob] for source in draft.arrays.inputs}
    stacked = []
    changed = {blob for spec in template.learnables.values() if spec.change_hazard is not None
               for blob in spec.blobs}
    for member in group.members:
        arr = sources[member]
        _expect(member, arr, (ku, ko, ki))
        if group.learned:
            if template.factors[member].param_blobs["matrices"] in changed:
                if not (np.isfinite(arr).all() and (arr >= 0).all() and (arr > 0).any(axis=1).all()):
                    raise CompileError(f"factor {member!r}: invalid changing transition face")
            elif not np.all(arr > 0):
                raise CompileError(f"factor {member!r}: Dirichlet counts must be > 0")
            stacked.append(arr)
        else:
            for u in range(ku):
                _stochastic(member, arr[u], role=f"matrices[u={u}]")
            stacked.append(_log_of(arr))
    return {draft.arrays.destinations[0].name: np.stack(stacked)}


def pack_hybrid_gfe(template, draft, resolved):
    group = draft.plan
    sources = requirement_arrays(draft.arrays, resolved)
    packed = _stack_mix_params(
        template,
        group.type,
        group.dims,
        group.k_sel,
        group.members,
        sources,
    )
    goals = pack_gaussian_parameters(
        draft.arrays.auxiliary_kernels["goal"],
        template,
        group.goal_members,
        sources,
    )
    packed.update(goal_m=goals["m"], goal_W=goals["W"])
    return declared_parameters(draft.arrays, packed)


def pack_mixture(template, draft, resolved):
    group = draft.plan
    packed = _stack_mix_params(
        template,
        group.type,
        group.dims,
        group.k_sel,
        group.members,
        requirement_arrays(draft.arrays, resolved),
    )
    return declared_parameters(draft.arrays, packed)


def _recurrence_value(member, value, shape):
    _expect(member, value, shape)
    if not np.all(np.isfinite(value)):
        raise CompileError(
            f"factor {member!r}: recurrence weights and offsets must be finite"
        )
    return value


def _stack_recurrence_params(template, card, drive_dim, members, resolved):
    """Collect source rows per member for the historical compiler helper."""
    result = {"weights": [], "offsets": []}
    for name in members:
        f = template.factors[name]
        shape = (
            (card, card - 1)
            if f.recurrence_owners is None
            else f.recurrence_owners.coefficient_shape
        )
        for role, dims in (("weights", (*shape, drive_dim)), ("offsets", shape)):
            result[role].append(
                _recurrence_value(name, resolved[f.param_blobs[role]], dims)
            )
    return {role: np.stack(values) for role, values in result.items()}


def pack_recurrences(drafts, resolved):
    """Fill the coefficient banks declared by all recurrence readers."""
    blocks = {}
    for draft in drafts:
        group = draft.plan
        shape = (
            (group.owner_count,)
            if group.owner_count
            else (group.cards[0], group.cards[0] - 1)
        )
        shapes = {"weights": (*shape, group.dim), "offsets": shape}
        sources = {(item.factor, item.role): item.blob for item in draft.arrays.inputs}
        for member in draft.arrays.members:
            for role, runtime in member.runtime.items():
                rows = blocks.setdefault(runtime.key, {})
                row = member.role_indices[role]
                if row in rows:
                    continue
                value = resolved[sources[member.member, role]]
                rows[row] = _recurrence_value(member.member, value, shapes[role])
    return {key: np.stack([rows[i] for i in range(len(rows))]) for key, rows in blocks.items()}


def pack_precision(template, draft, resolved):
    packed = {
        "m": _stack_prec_means(
            template,
            draft.plan.members,
            requirement_arrays(draft.arrays, resolved),
        )
    }
    return declared_parameters(draft.arrays, packed)


def _stack_mix_params(
    t: Template,
    ftype: str,
    dims: tuple[int, ...],
    k_sel: int,
    members: list[str],
    resolved: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Per-member hybrid parameters, stacked [M, K, ...] over the K regimes
    (cff-pksr). Blobs are per-regime stacks: mean [K, d]/cov [K, d, d] for
    gaussian_mixture, matrix [K, do, di]/offset [K, do]/cov [K, do, do] for
    gaussian_mixture_linear. Each cov[k] is validated symmetric + SPD (the
    Cholesky is the check) and stored as a precision W = V⁻¹, the form every
    mixg rule consumes."""
    out: dict[str, list[np.ndarray]] = {}
    for m in members:
        f = t.factors[m]
        blobs = {role: resolved[f.param_blobs[role]] for role in sorted(f.param_blobs)}
        cov = blobs["cov"]
        if ftype == "gaussian_mixture":
            (d,) = dims
            _expect(m, blobs["mean"], (k_sel, d))
            _expect(m, cov, (k_sel, d, d))
            out.setdefault("m", []).append(blobs["mean"])
        else:  # gaussian_mixture_linear
            do, di = dims
            _expect(m, blobs["matrix"], (k_sel, do, di))
            _expect(m, blobs["offset"], (k_sel, do))
            _expect(m, cov, (k_sel, do, do))
            out.setdefault("A", []).append(blobs["matrix"])
            out.setdefault("b", []).append(blobs["offset"])
        w_regimes = []
        for k in range(k_sel):
            ck = cov[k]
            if not np.allclose(ck, ck.T, atol=1e-12):
                raise CompileError(f"factor {m!r}: covariance not symmetric")
            try:
                np.linalg.cholesky(ck)
            except np.linalg.LinAlgError:
                raise CompileError(
                    f"factor {m!r}: covariance not positive definite"
                ) from None
            w_regimes.append(np.linalg.inv(ck))
        out.setdefault("W", []).append(np.stack(w_regimes))
    return {k: np.stack(v) for k, v in out.items()}


def _stack_prec_means(
    t: Template, members: list[str], resolved: dict[str, np.ndarray]
) -> np.ndarray:
    """Stack per-member gaussian_prec means [M, 1]. The mean is the scalar m in
    N(x; m, τ⁻¹); the out edge is dim-1, so any size-1 blob is accepted and
    reshaped to a length-1 vector (the form gauss.prec_to_x consumes)."""
    means = []
    for m in members:
        arr = resolved[t.factors[m].param_blobs["mean"]]
        if arr.size != 1:
            raise CompileError(
                f"factor {m!r}: parameter 'mean' must be a scalar, got shape {arr.shape}"
            )
        means.append(arr.reshape(1))
    return np.stack(means)


def _log_of(arr: np.ndarray, *, out: np.ndarray | None = None) -> np.ndarray:
    """Elementwise log with exact zeros mapped to NEG, the engine's finite
    log-zero (semantically zero: exp(NEG) == 0, and NEG - NEG == 0).

    The floor under the log branch is the dtype's smallest normal, so log(0)
    is never evaluated even for the entries the where-mask discards — a
    literal 1e-300 floor underflows to exactly 0 under float32 and both warns
    and returns -inf (cff-ey4p). Positive normal values are unchanged in any
    float dtype; positive subnormals clamp to log(tiny), which is finite.
    """
    dtype = arr.dtype if np.issubdtype(arr.dtype, np.floating) else np.float64
    if out is None:
        out = np.empty_like(arr, dtype=dtype)
    if out.dtype != dtype:
        # A group can mix float32 and float64 blobs. Evaluate each log in its
        # source precision before storing it in the promoted group array.
        out[...] = _log_of(arr)
        return out
    np.maximum(arr, np.finfo(dtype).tiny, out=out)
    np.log(out, out=out)
    np.copyto(out, NEG, where=~(arr > 0))
    return out


def _expect(name: str, arr: np.ndarray, shape: tuple[int, ...]) -> None:
    if arr.shape != shape:
        raise CompileError(
            f"factor {name!r}: parameter shape {arr.shape} != expected {shape}"
        )


def _stochastic(name: str, arr: np.ndarray, *, role: str = "conditional") -> None:
    if not np.all(np.isfinite(arr)) or np.any(arr < 0):
        raise CompileError(
            f"factor {name!r}: {role} must contain finite nonnegative probabilities"
        )
    sums = arr.sum(axis=0)
    if not np.allclose(sums, 1.0, atol=1e-6):
        raise CompileError(
            f"factor {name!r}: {role} not column-stochastic (col sums {sums.ravel()}); "
            "true-FE semantics require normalized factors"
        )
