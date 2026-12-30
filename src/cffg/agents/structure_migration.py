"""Isolated structural candidates carrying conjugate experience."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from cffg.agents.structure_operators import (
    RejectedEdit, SplitState, StructuralCandidate, _Invalid, _cast, _plan, _prepare, _proposal,
)
from cffg.agents.structure_proposals import replay_proposal
from cffg.agents.structure_scoring import Candidate
from cffg.compiler import compile_template
from cffg.core import FactorAxisMap
from cffg.core.serialize import json_digest
from cffg.kernels.experience import add_counts, rebase
from cffg.kernels.families import FAMILIES
from cffg.kernels.neural_artifacts import array_digest
from cffg.vm.engine import Engine
from cffg.vm.learn import Learnables


def _snapshot(engine, learner):
    snapshot = learner.copy()
    plans = snapshot._selected_plans(engine, None)
    if snapshot.exclude_sources or snapshot.plans.keys() != {p.name for p in engine.arena.learn_plans}:
        raise ValueError("migration needs the complete learner inventory")
    for p in plans:
        old = snapshot.plans[p.name]
        if old.sources != p.sources or old.shapes != p.shapes:
            raise ValueError(f"source bindings differ for {p.name!r}")
    return snapshot


def _same(p, q):
    return p.keys() == q.keys() and all(np.array_equal(p[k], q[k]) for k in p)


def _at(params, index):
    return {k: v[index] for k, v in params.items()}


def _rows(old, posterior, base, allocation):
    used = {i for group in allocation for _, i in group}
    for i in range(len(old["nu"])):
        if i not in used and not _same(_at(old, i), _at(posterior, i)):
            raise ValueError("pruning would discard learned component evidence")
    result = {k: v.copy() for k, v in base.items()}
    for j, group in enumerate(allocation):
        pieces = [(w, _at(old, i), _at(posterior, i)) for w, i in group]
        values = rebase(_at(base, j), pieces)
        for k, value in values.items():
            result[k][j] = value
    return result


def _distribute(delta, axes, change, emissions=()):
    """Route each occurrence on every affected axis, including both ends of a transition."""
    if np.any(delta < 0):
        raise ValueError("posterior counts are below the prior")
    allocation = change.allocations()
    if emissions:
        # A perturbed child likelihood can apportion the old sensor counts,
        # but it cannot reconstruct the joint hidden trajectory.
        i, j = change.index, change.insert
        pair = emissions[0][:, [i, j]].astype(float)
        if any(not np.array_equal(table[:, [i, j]], pair) for table in emissions[1:]):
            raise ValueError("tied emission allocations must agree")
        joint = pair * [change.split, 1-change.split]
        mass = joint.sum(axis=1)
        if np.any((mass == 0) & (delta[:, i] > 0)):
            raise ValueError("neither split child supports a learned reading")
        weights = joint / np.where(mass > 0, mass, 1)[:, None]
        allocation[i], allocation[j] = [(weights[:, 0], i)], [(weights[:, 1], i)]
    for index, starts in enumerate(axes):
        if not starts:
            continue
        rows = np.moveaxis(delta, index, 0)
        if starts != (0,) or rows.shape[0] != change.size:
            raise ValueError("expected complete Dirichlet axes")
        result = np.zeros((change.new_size, *rows.shape[1:]))
        used = set()
        for j, group in enumerate(allocation):
            for fraction, i in group:
                used.add(i)
                part = rows[i] * fraction
                if np.any((rows[i] > 0) & (fraction > 0) & (part == 0)):
                    raise ArithmeticError("split erased a statistic")
                combined = result[j] + part
                if np.any((part > 0) & (result[j] > 0) & (combined == np.maximum(part, result[j]))):
                    raise ArithmeticError("merge lost a count contribution")
                result[j] = combined
        if any(i not in used and np.any(row) for i, row in enumerate(rows)):
            raise ValueError("pruning would discard learned counts")
        delta = np.moveaxis(result, 0, index)
    return delta


def _transfer(plan, owner, old, posterior, base):
    moves = {plan.axes[k] for k in owner.shapes if k in plan.axes}
    columns = {tuple(plan.projections[k]) for k in owner.shapes if k in plan.projections}
    if owner.change_hazard is not None:
        raise ValueError("projected changing transitions require chronological replay")
    if owner.family == "dirichlet" and moves:
        axes, = moves
        delta = posterior["alpha"].astype(float) - old["alpha"].astype(float)
        emissions = [plan.updates[k] for k in owner.shapes if k in plan.child_emissions]
        moved = _distribute(delta, axes, plan.resize, emissions)
        return {"alpha": add_counts(base["alpha"], moved)}
    if owner.family.startswith("component_") and moves:
        if not all(axes[0] == (0,) and not any(axes[1:]) for axes in moves):
            raise ValueError("expected a component axis")
        return _rows(old, posterior, base, plan.resize.allocations())
    if moves:
        raise ValueError(f"incompatible resized axes for {owner.family}")
    keep = None
    if columns:
        keep, = columns
    return rebase(base, [(1., old, posterior)], keep=keep)


def _migrate(source, engine, plan, priors):
    targets = {p.name: p for p in engine.arena.learn_plans}
    if source.plans.keys() != targets.keys() or not priors.keys() <= targets.keys():
        raise ValueError("source and destination learner inventories must agree")
    initial, posterior = {}, {}
    for name, owner in source.plans.items():
        target = targets[name]
        if owner.family != target.family or owner.sources != target.sources:
            raise ValueError(f"migration changed the owner of {name!r}")
        if name not in priors:
            if owner.shapes != target.shapes:
                raise ValueError(f"supply a destination prior for {name!r}")
            initial[name], posterior[name] = source.initial_params[name], source.params[name]
        else:
            initial[name] = FAMILIES[target.family].as_params(priors[name])
    # Validate destination shapes before interpreting any allocation.
    Learnables.from_persistent_state(engine, initial, initial)
    for name in priors:
        posterior[name] = _transfer(plan, source.plans[name], source.initial_params[name],
                                    source.params[name], initial[name])
    return _checked(engine, initial, posterior)


def _checked(engine, initial, posterior):
    learner = Learnables.from_persistent_state(engine, initial, posterior)
    learner.write(engine, engine.init_state().params)
    return learner


@dataclass(frozen=True)
class LearnedEdit:
    """A proposal plus its own independent learner, bound to both snapshots."""

    proposal: StructuralCandidate
    learner: Learnables
    candidate_id: str

    def replay(self, models, source, *, measurements=None, carry=None):
        """Check both learner versions and both graph identities before scoring."""
        snapshot = self.learner.copy()
        if _identity(self.proposal, source, snapshot) != self.candidate_id:
            raise ValueError("stale edit or changed learning state")
        t, a = replay_proposal(self.proposal.record, models, inputs=self.proposal.inputs)
        priors = {name: dict(v) for name, v in snapshot.initial_params.items()}
        return Candidate(self.candidate_id, t, a, priors, measurements or {}, carry or {},
                         snapshot.state_dict())


def _identity(proposal, source, target):
    return json_digest([proposal.record["candidate_id"], array_digest(source.state_dict()),
                        array_digest(target.state_dict()), proposal.approximation])


def _fitted(arrays, source):
    """Growth and pooling see the current estimates, even when stored blobs are seeds."""
    staged = dict(arrays)
    for name, owner in source.plans.items():
        if owner.family not in {"dirichlet", "component_niw", "component_mniw",
                                "component_sqrt_mniw", "mniw", "sqrt_mniw"}:
            continue
        for target in owner.targets:
            if target.form == "counts":
                value = source.params[name]["alpha"]
            elif owner.family == "dirichlet":
                value = source.expected(name, target.role)
            else:
                value = source.rollover(name, target.role)
            staged[target.blob] = _cast(np.asarray(value), arrays[target.blob])
    return staged


def propose_learned(source_id, models, operation, learner, *, priors, parent_id=None, reserve=False):
    """Stage the graph and its experience together, keeping the live model untouched.

    Supply one fresh prior per resized owner. Other owners keep their current
    priors unless explicitly rebased. The deterministic edit consumes no key.
    """
    try:
        if not isinstance(learner, Learnables) or not isinstance(priors, Mapping):
            raise ValueError("supply a learner and named destination priors")
        t, arrays, original = _prepare(source_id, models, reserve)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            source = _snapshot(Engine(original), learner)
            plan = _plan(t, _fitted(arrays, source), operation)
            proposal, arena = _proposal(source_id, models, operation, parent_id, plan, reserve)
            target = _migrate(source, Engine(arena), plan, priors)
            if isinstance(operation, SplitState):
                proposal = replace(proposal, approximation=(*proposal.approximation,
                                                           "approximate split allocation, replay to refit"))
            return LearnedEdit(proposal, target, _identity(proposal, source, target))
    except _Invalid as error:
        return RejectedEdit(error.code, str(error))
    except (ValueError, KeyError, TypeError, IndexError, ArithmeticError, np.linalg.LinAlgError) as error:
        return RejectedEdit("invalid_migration", str(error))


def _check_heads(template, learner, selector, gaussian, categories):
    axes = FactorAxisMap(template)
    coordinate = None
    for name, kind, role, family in (
        (selector, "categorical", "out", "dirichlet"),
        (gaussian, "gaussian_mixture", "selector", "component_niw"),
        *((name, "matrix_cat", "in", "dirichlet") for name in categories),
    ):
        plan = learner.plans.get(name)
        if not plan or plan.family != family or plan.ftype != kind or not plan.sources:
            raise ValueError(f"expected a {family} owner of {kind} at {name!r}")
        for reader in plan.sources:
            edge = axes.flat.factors[reader].edges[role]
            if coordinate is None:
                coordinate = axes.connected(edge)
            elif edge not in coordinate:
                raise ValueError("bank heads require the same selector coordinates")


def promote_components(model, learner, bank, rows, *, selector, gaussian, categories=(), reserve=False):
    """Populate unused graph rows from live component references in graph order.

    Pass None to leave a row unchanged. The bank retains all occupants.
    Category heads are in bank order and can have different observation counts.
    """
    template, arrays = model
    engine = Engine(compile_template(template, arrays=arrays, reserve=reserve))
    target = _snapshot(engine, learner)
    categories = tuple(categories)
    if len(categories) != len(bank.posterior.categories) or len(set(categories)) != len(categories):
        raise ValueError("name each categorical head exactly once")
    _check_heads(template, target, selector, gaussian, categories)
    rows = tuple(rows)
    if len(rows) != len(target.params[selector]["alpha"]):
        raise ValueError("supply one component reference per destination row")
    used = set()
    for j, ref in enumerate(rows):
        if ref is None:
            continue
        p, q = bank.evidence_pair(ref)
        if ref in used:
            raise ValueError("a component cannot supply multiple rows")
        used.add(ref)
        base = _at(target.initial_params[gaussian], j)
        if not _same(base, _at(target.params[gaussian], j)):
            raise ValueError("component row already has evidence")
        if p.mu.shape != base["mu"].shape:
            raise ValueError("incompatible component dimension")
        before, after = ({k: getattr(row, k) for k in base} for row in (p, q))
        updated = rebase(base, [(1., before, after)])
        for key, value in updated.items():
            target.params[gaussian][key][j] = value
        for name, post, prior in zip((selector, *categories), (q.alpha, *q.categories),
                                     (p.alpha, *p.categories), strict=True):
            initial = target.initial_params[name]["alpha"][..., j]
            counts = target.params[name]["alpha"]
            if not np.array_equal(counts[..., j], initial):
                raise ValueError("count row already has evidence")
            counts[..., j] = add_counts(initial, np.asarray(post-prior, dtype=float))
    if not used:
        raise ValueError("select a live component")
    return _checked(engine, target.initial_params, target.params)
