"""Replayable local proposals over a complete incident factor neighborhood."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from numbers import Integral

import numpy as np

from cffg.agents.structure_proposals import edit_step, record_proposal, replay_proposal
from cffg.compiler import compile_template
from cffg.core import FactorAxisMap, FactorSpec, PortRole
from cffg.core.edits import RemoveBlob, RemoveFactor, RemoveVariable, ReplaceFactor, ReplaceVariable
from cffg.core.factor_axes import PARAMETER_AXES
from cffg.core.scoped_address import ScopedAddress, copy_fragment


@dataclass(frozen=True)
class SplitState:
    """Subdivide a state. Optional child emission vectors can be keyed by matrix blob."""

    selector: str
    state: int
    fraction: float = 0.5
    emissions: tuple | Mapping | None = None


@dataclass(frozen=True)
class MergeStates:
    """Pool conditional columns by prior mass or an explicit pair of masses."""

    selector: str
    recipient: int
    donor: int
    masses: tuple[float, float] | None = None


@dataclass(frozen=True)
class PruneState:
    """Remove a category, renormalizing each probability column on the remaining support."""

    selector: str
    state: int


@dataclass(frozen=True)
class AddRegime:
    """Birth from a Gaussian observation or a named reading per Gaussian head.

    The prototype supplies other conditional columns at the new input state.
    """

    selector: str
    observation: np.ndarray | Mapping
    covariance: np.ndarray | Mapping
    concentration: float
    log_base_density: float
    capacity: int | None = None
    prototype: int = 0


@dataclass(frozen=True)
class PruneGaussianInput:
    """Drop one affine input block. Name its role or position for multiple inputs."""

    factor: str
    input: str | int | None = None


@dataclass(frozen=True)
class StructuralCandidate:
    record: dict
    inputs: dict[str, np.ndarray]
    approximation: tuple[str, ...] = ()


@dataclass(frozen=True)
class RejectedEdit:
    code: str
    detail: str


class _Invalid(ValueError):
    def __init__(self, code, detail):
        super().__init__(detail)
        self.code = code


def _index(index, size):
    if isinstance(index, bool) or not isinstance(index, Integral) or not 0 <= index < size:
        raise _Invalid("invalid_state", f"expected a state index in [0, {size})")
    return int(index)


def _cast(values, source):
    dtype = source.dtype if source.dtype.kind == "f" else np.dtype(np.float64)
    result = np.asarray(values, dtype=dtype)
    if not np.isfinite(result).all() or ((values != 0) & (result == 0)).any():
        raise _Invalid("numeric_range", "edited value is outside the parameter dtype")
    return result.copy()


@dataclass(frozen=True)
class _Resize:
    """One shared index change for every contiguous occurrence of a category."""

    size: int
    index: int
    donor: int | None = None
    split: float | None = None
    birth: float | None = None
    insert: int | None = None
    weights: tuple = ()

    @property
    def new_size(self):
        return self.size + (1 if self.insert is not None else -1)

    @property
    def recipient(self):
        return self.index - int(self.donor is not None and self.donor < self.index)

    def allocations(self):
        """Destination rows and the fraction of each source's *experience* they receive."""
        parts = [[(1., i)] for i in range(self.size)]
        if self.insert is not None:
            child = []
            if self.split is not None:
                parts[self.index] = [(self.split, self.index)]
                child = [(1-self.split, self.index)]
            parts.insert(self.insert, child)
        elif self.donor is not None:
            parts[self.index] += parts[self.donor]
            del parts[self.donor]
        else:
            del parts[self.index]
        return parts

    def _block(self, rows, law):
        """Mass moves additively. Conditional parameters describe one row per input."""
        i, j = self.index, self.donor
        if self.insert is not None:
            out = np.concatenate((rows[:self.insert], rows[i:i+1], rows[self.insert:]))
            if self.split is not None:
                shares = np.array([self.split, 1 - self.split])
                if law == "mass":
                    for k, fraction in zip((i, self.insert), shares, strict=True):
                        out[k] = rows[i] * fraction
                        if np.any((rows[i] != 0) & (out[k] == 0)):
                            raise _Invalid("numeric_range", "split erased positive support")
                elif law == "bias":
                    out[i] += np.log(shares[0])
                    out[self.insert] += np.log(shares[1])
            elif law == "mass":
                out[self.insert] = self.birth
            elif law == "bias":
                out[self.insert] = np.log(self.birth)
            return out
        if j is None:
            return np.delete(rows, i, axis=0)
        out = np.delete(rows, j, axis=0)
        if law == "mass":
            value = rows[i] + rows[j]
        elif law == "bias":
            value = np.logaddexp(rows[i], rows[j])
        else:
            a, b = self.weights
            value = a * rows[i] + b * rows[j]
        out[self.recipient] = value
        return out

    def apply(self, value, axis, starts, law):
        """Use original offsets even when several blocks of one axis change width."""
        rows = np.moveaxis(value, axis, 0)
        segments, end = [], 0
        for start in starts:
            segments.append(rows[end:start])
            end = start + self.size
            segments.append(self._block(rows[start:end], law))
        return np.moveaxis(np.concatenate([*segments, rows[end:]]), 0, axis)


@dataclass
class _Plan:
    groups: dict = field(default_factory=lambda: defaultdict(list))
    updates: dict = field(default_factory=dict)
    axes: dict = field(default_factory=dict)
    resize: _Resize | None = None
    projections: dict = field(default_factory=dict)
    child_emissions: set = field(default_factory=set)
    labels: set = field(default_factory=set)

    def write(self, key, values, arrays):
        result = _cast(values, arrays[key])
        if key in self.updates and not np.array_equal(result, self.updates[key]):
            raise _Invalid("shared_parameter", f"incompatible proposals for {key!r}")
        self.updates[key] = result

    def step(self):
        return edit_step(self.groups.get(None, ()), parameters={k: k for k in self.updates},
                         declarations=[(a, b) for a, b in self.groups.items() if a is not None])


def _resize(op, size, ordinal, mass):
    if isinstance(op, AddRegime):
        if op.capacity is not None:
            if isinstance(op.capacity, bool) or not isinstance(op.capacity, Integral) or op.capacity < 1:
                raise _Invalid("invalid_capacity", "capacity must be a positive integer")
            if size >= op.capacity:
                raise _Invalid("capacity", "the requested regime capacity is full")
        if (not np.isfinite(op.concentration) or op.concentration <= 0
                or not np.isfinite(op.log_base_density)):
            raise _Invalid("invalid_parameter", "growth needs a finite threshold and positive concentration")
        return _Resize(size, _index(op.prototype, size), birth=op.concentration, insert=size)
    if isinstance(op, MergeStates):
        i, j = _index(op.recipient, size), _index(op.donor, size)
        if i == j or (ordinal and abs(i-j) != 1):
            raise _Invalid("invalid_state", "merge distinct states, adjacent for ordinal outputs")
        weights = mass[[i, j]] if op.masses is None else np.asarray(op.masses, dtype=float)
        if (weights.shape != (2,) or not np.isfinite(weights.sum()) or (weights < 0).any()):
            raise _Invalid("invalid_prior", "expected two finite nonnegative masses")
        weights = tuple(weights / weights.sum()) if weights.sum() else (1., 0.)
        return _Resize(size, i, donor=j, weights=weights)
    i = _index(op.state, size)
    if isinstance(op, SplitState):
        if not 0 < op.fraction < 1:
            raise _Invalid("invalid_fraction", "both split children need a positive share")
        return _Resize(size, i, split=op.fraction, insert=i+1 if ordinal else size)
    if size == 1:
        raise _Invalid("empty_support", "cannot prune the only state")
    return _Resize(size, i)


def _grow(op, factors, mass, arrays, plan):
    if not factors:
        raise _Invalid("unsupported_graph", "growth needs a Gaussian observation model")
    if not any(isinstance(v, Mapping) for v in (op.observation, op.covariance)):
        factors = list({(f.param_blobs["mean"], f.param_blobs["cov"]): f for f in factors}.values())
    for field in (op.observation, op.covariance):
        if isinstance(field, Mapping):
            if field.keys() != {f.name for f in factors}:
                raise _Invalid("invalid_parameter", "supply one reading per Gaussian head")
        elif len(factors) > 1:
            raise _Invalid("invalid_parameter", "name observations for multiple Gaussian heads")
    active = mass > 0
    scores = np.zeros(active.sum())
    def reading(values, head):
        return np.asarray(values[head] if isinstance(values, Mapping) else values)

    for factor in factors:
        point, cov = reading(op.observation, factor.name), reading(op.covariance, factor.name)
        m, v = factor.param_blobs["mean"], factor.param_blobs["cov"]
        means, covariance = arrays[m], arrays[v]
        if (point.shape != means.shape[1:] or cov.shape != covariance.shape[1:]
                or point.dtype.kind not in "fiu" or cov.dtype.kind not in "fiu"):
            raise _Invalid("invalid_parameter", "new Gaussian parameters must match the observed dimension")
        chol = np.linalg.cholesky(covariance[active].astype(float))
        residual = np.linalg.solve(chol, (point - means[active].astype(float))[..., None])[..., 0]
        scores -= .5 * ((residual**2).sum(axis=1) + point.size * np.log(2*np.pi))
        scores -= np.log(np.diagonal(chol, axis1=-2, axis2=-1)).sum(axis=1)
        plan.write(m, np.concatenate((means, point[None])), arrays)
        plan.write(v, np.concatenate((covariance, cov[None])), arrays)
    if not np.isfinite(scores).all():
        raise _Invalid("numeric_range", "component likelihood is outside the scoring range")
    if scores.max() >= op.log_base_density + np.log(op.concentration):
        raise _Invalid("existing_regime", "an occupied component meets the online growth threshold")


def _replace_columns(op, key, table, change, eligible):
    if isinstance(op.emissions, Mapping):
        if key not in op.emissions:
            return
        columns = op.emissions[key]
    else:
        if len(eligible) != 1:
            raise _Invalid("invalid_emission", "name each changed emission table")
        columns = op.emissions
    columns = np.asarray(columns)
    if (columns.shape != (2, table.shape[0]) or columns.dtype.kind not in "fiu"
            or not np.isfinite(columns).all() or (columns < 0).any()):
        raise _Invalid("invalid_emission", "expected two finite emission vectors in the observed alphabet")
    table[:, change.index], table[:, change.insert] = columns
    if not np.allclose(columns.sum(axis=1), 1):
        raise _Invalid("invalid_emission", "each new emission must be normalized")


def _state_edit(template, arrays, op):
    mapping = FactorAxisMap(template)
    t, names = mapping.flat, mapping.connected(op.selector)
    size = t.variables[next(iter(names))].cardinality
    if not size or any(t.variables[name].domain_key != ("discrete", size) for name in names):
        raise _Invalid("invalid_state", "state axes must share one categorical domain")
    if any(not names.isdisjoint(legs) for legs in mapping.carriers.values()):
        raise _Invalid("invalid_state", "edit a category instead of its parameter carrier")
    plan = _Plan(axes=mapping.block_starts(names))
    priors, categorical, mixtures = set(), set(), []
    ordinal = False
    for key in plan.axes:
        for name, role in sorted(mapping.readers[key]):
            factor = t.factors[name]
            ordinal |= factor.type == "noisy_max" and factor.edges["out"] in names
            if factor.type == "categorical":
                priors.add(key)
            if factor.type == "matrix_cat" and not plan.axes[key][0] and key not in mapping.carriers:
                categorical.add(key)
            if factor.type == "gaussian_mixture" and role == "mean":
                mixtures.append(factor)
    mass = np.sum([arrays[k].astype(float) for k in sorted(priors)], axis=0) if priors else np.ones(size)
    if mass.shape != (size,) or not np.isfinite(mass).all() or (mass < 0).any() or not (mass > 0).any():
        raise _Invalid("invalid_prior", "state masses must have finite positive total")
    change = plan.resize = _resize(op, size, ordinal, mass)
    if isinstance(op, AddRegime):
        _grow(op, mixtures, mass, arrays, plan)
    if isinstance(op, MergeStates):
        plan.labels.add("pooled conditional parameters")
    if isinstance(op, SplitState) and op.emissions is not None:
        if not categorical or (isinstance(op.emissions, Mapping) and not op.emissions.keys() <= categorical):
            raise _Invalid("invalid_emission", "unknown emission matrix")
        plan.child_emissions = set(op.emissions) if isinstance(op.emissions, Mapping) else categorical
        plan.labels.add("specified child emissions")
    if ordinal and isinstance(op, SplitState):
        plan.labels.add("ordinal subdivision")

    sizes = dict.fromkeys(names, change.new_size)
    for key, axes in plan.axes.items():
        readers = [(t.factors[name], role) for name, role in sorted(mapping.readers[key])]
        roles = {role for _, role in readers}
        if len(roles) != 1:
            raise _Invalid("shared_parameter", f"incompatible parameter roles on {key!r}")
        role, = roles
        if key in plan.updates:
            if any(f.type != "gaussian_mixture" for f, _ in readers):
                raise _Invalid("shared_parameter", "birth conflicts with another Gaussian reader")
            continue
        table = arrays[key].astype(float)
        # Drop dead conditioning columns before asking whether each
        # surviving column still has an outcome on its support.
        order = sorted(range(len(axes)), key=lambda i: _law(readers[0][0].type, role, i) == "mass")
        for axis in order:
            starts = axes[axis]
            if not starts:
                continue
            laws = {_law(f.type, role, axis) for f, _ in readers}
            if len(laws) != 1:
                raise _Invalid("shared_parameter", f"conflicting resize for {key!r}")
            law, = laws
            if law == "mass" and (np.any(table < 0) or (key in mapping.carriers and np.any(table == 0))):
                raise _Invalid("invalid_prior", "invalid probability or Dirichlet concentration")
            table = change.apply(table, axis, starts, law)
            if law == "mass" and key not in mapping.carriers and isinstance(op, (PruneState, AddRegime)):
                total = table.sum(axis=axis, keepdims=True)
                if not np.isfinite(total).all() or (total <= 0).any():
                    raise _Invalid("empty_support", "a probability column lost every occupied state")
                normalized = table / total
                if np.any((normalized == 0) & (table > 0)):
                    raise _Invalid("numeric_range", "normalization erased a positive state")
                table = normalized
        if change.donor is not None and role == "cov":
            for factor, _ in readers:
                mean = "mean" if factor.type == "gaussian_mixture" else "offset"
                centers = arrays[factor.param_blobs[mean]].astype(float)
                diff = centers[change.index] - centers[change.donor]
                merged = table.copy()
                merged[change.recipient] += np.prod(change.weights) * np.outer(diff, diff)
                plan.write(key, merged, arrays)
            plan.labels.add("moment-matched Gaussian at zero input")
            continue
        if isinstance(op, SplitState) and op.emissions is not None and key in categorical:
            _replace_columns(op, key, table, change, categorical)
        plan.write(key, table, arrays)
        if key in mapping.carriers:
            sizes.update(dict.fromkeys(mapping.carriers[key], table.size))
    if any(p.variable in sizes and p.role != PortRole.GLUE for p in t.ports.values()):
        raise _Invalid("observed_state", "keep the measured alphabet and external priors fixed")
    for anchor, var, name in mapping.declarations(sizes.keys()):
        plan.groups[anchor].append(ReplaceVariable(replace(var, cardinality=sizes[name])))
    return plan


def _law(kind, role, axis):
    if kind == "additive_logit":
        return "bias" if role == "bias" else "conditional"
    if PARAMETER_AXES[kind][role][axis] == "out":
        return "mass"
    return "conditional"


def _remove_tap(t, consumer, tap, edge, actions):
    """When one reader leaves a shared Gaussian, splice the other two legs."""
    ports = {p.variable for p in t.ports.values()}
    keep, remove = sorted((v for v in tap.edges.values() if v != edge),
                          key=lambda v: (v not in ports, v not in t.factors[consumer].edges.values(), v))
    readers = [f for f in t.factors.values() if f != tap and remove in f.edges.values()]
    if len(readers) != 1 or readers[0].name == consumer:
        raise _Invalid("unsupported_graph", "cannot remove a shared exterior or repeated input")
    reader, = readers
    edges = {role: keep if name == remove else name for role, name in reader.edges.items()}
    actions.extend((RemoveFactor(tap.name), RemoveVariable(edge), RemoveVariable(remove),
                    ReplaceFactor(replace(reader, edges=edges))))


def _discard_branch(t, consumer, edge, actions):
    """Integrate away an unobserved, normalized Gaussian ancestor tree."""
    dropped, pending = set(), [(consumer, edge)]
    while pending:
        name, x = pending.pop()
        if any(p.variable == x for p in t.ports.values()):
            raise _Invalid("observed_state", "removing an exposed input would change the data")
        sources = [f for f in t.factors.values() if f.name != name and x in f.edges.values()]
        if len(sources) == 1 and sources[0].type == "equality":
            _remove_tap(t, name, sources[0], x, actions)
            continue
        if (len(sources) != 1 or sources[0].type not in ("gaussian", "gaussian_linear", "gaussian_affine")
                or sources[0].edges.get("out") != x or sources[0].name in dropped
                or sources[0].param_edges):
            raise _Invalid("unsupported_graph", "removed input needs a normalized Gaussian source tree")
        source, = sources
        actions.extend((RemoveFactor(source.name), RemoveVariable(x)))
        dropped.add(source.name)
        pending.extend((source.name, v) for role, v in source.edges.items() if role != "out")
    return dropped


def _prune_input(template, arrays, op):
    scope = ScopedAddress.resolve(template, op.factor, "factors")
    t = copy_fragment(template, scope.levels)
    factor = t.factors[scope.local]
    if factor.type not in ("gaussian_linear", "gaussian_affine") or factor.param_edges:
        raise _Invalid("unsupported_graph", "expected a fixed linear or affine Gaussian")
    roles = ["in"] if factor.type == "gaussian_linear" else [f"x{i}" for i in range(len(factor.edges)-1)]
    if isinstance(op.input, str):
        index = roles.index(op.input)
    else:
        index = _index(0 if op.input is None and len(roles) == 1 else op.input, len(roles))
    x = factor.edges[roles[index]]
    plan = _Plan()
    actions = plan.groups[scope if scope.levels else None]
    dropped = _discard_branch(t, factor.name, x, actions)
    remaining = [factor.edges[r] for r in roles if r != roles[index]]
    output = {"out": factor.edges["out"]}
    params = factor.param_blobs
    if not remaining:
        updated = FactorSpec(factor.name, "gaussian", output,
                             param_blobs={"mean": params["offset"], "cov": params["cov"]})
    else:
        if len(remaining) == 1:
            updated = replace(factor, type="gaussian_linear", edges={**output, "in": remaining[0]})
        else:
            updated = replace(factor, edges={**output, **{f"x{i}": v for i, v in enumerate(remaining)}})
        axes = FactorAxisMap(template)
        path = tuple(p for p, _ in scope.levels)
        matrices, inputs = set(), set()
        for name, other in axes.flat.factors.items():
            if other.type != factor.type:
                continue
            address = ScopedAddress.resolve(template, name, "factors")
            if address.local == factor.name and tuple(p for p, _ in address.levels) == path:
                matrices.add(other.param_blobs["matrix"])
                inputs.add(other.edges[roles[index]])
        for key, (rows, columns) in axes.block_starts(inputs, blobs=matrices).items():
            if rows or len(columns) != 1:
                raise _Invalid("shared_parameter", "ambiguous input block")
            start, = columns
            stop = start + t.variables[x].dim
            keep = np.r_[0:start, stop:arrays[key].shape[1]]
            plan.projections[key] = keep
            plan.write(key, arrays[key][:, keep], arrays)
    actions.append(ReplaceFactor(updated))
    old = {k for f in dropped | {factor.name} for k in t.factors[f].param_blobs.values()}
    live = {k for f in t.factors.values() if f.name not in dropped | {factor.name}
            for k in f.param_blobs.values()}
    dead = old - live - set(updated.param_blobs.values())
    if any(dead.intersection(owner.blobs) for owner in t.learnables.values()):
        raise _Invalid("learnable_parameter", "cannot erase an active parameter owner")
    actions.extend(RemoveBlob(key) for key in sorted(dead))
    return plan


def _prepare(source_id, models, reserve):
    template, source = models[source_id]
    arrays = {name: np.asarray(value) for name, value in source.items()}
    return template, arrays, compile_template(template, arrays=arrays, reserve=reserve)


def _plan(template, arrays, op):
    if isinstance(op, PruneGaussianInput):
        return _prune_input(template, arrays, op)
    if isinstance(op, (AddRegime, SplitState, PruneState, MergeStates)):
        return _state_edit(template, arrays, op)
    raise _Invalid("unknown_operation", "unknown structure operator")


def _proposal(source_id, models, operation, parent_id, plan, reserve):
    record = record_proposal(
        source_id=source_id, parent_id=parent_id, proposal_source=type(operation).__name__,
        steps=[plan.step()], models=models, inputs=plan.updates,
    )
    candidate, parameters = replay_proposal(record, models, inputs=plan.updates)
    arena = compile_template(candidate, arrays=parameters, reserve=reserve)
    return StructuralCandidate(record, plan.updates, tuple(sorted(plan.labels))), arena


def propose_operator(source_id, models, operation, *, parent_id=None, reserve=False):
    """Make a replayable edit from fixed source arrays, or return a rejection reason."""
    try:
        template, arrays, source_arena = _prepare(source_id, models, reserve)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            plan = _plan(template, arrays, operation)
            for owner in source_arena.learn_plans:
                if owner.shapes.keys() & plan.updates.keys():
                    raise _Invalid("learnable_parameter", f"edit requires migration of learner {owner.name!r}")
            return _proposal(source_id, models, operation, parent_id, plan, reserve)[0]
    except _Invalid as error:
        return RejectedEdit(error.code, str(error))
    except (ValueError, KeyError, TypeError, IndexError, ArithmeticError, np.linalg.LinAlgError) as error:
        return RejectedEdit("invalid_model", str(error))
