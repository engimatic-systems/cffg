"""Structural lowerers for mixed-domain, recurrence and precision factors."""

import numpy as np

from cffg.compiler.array_requirements import ArrayRecipe, MemberRequirement, ParameterRuntime
from cffg.compiler.compiled import (
    MixGroupPlan,
    PrecGroupPlan,
    RecurrenceComponentPlan,
    RecurrencePlan,
)
from cffg.core.ir import FACTOR_TYPES
from cffg.kernels.packing import CompileError
from cffg.compiler.recurrence_topology import classify_recurrence_components

from .contracts import OrdinaryMembership, PlanDraft, SpecializedClaims
from .requirements import array_requirement, member_requirements


def lower_mixtures(claims: SpecializedClaims) -> tuple[PlanDraft[MixGroupPlan], ...]:
    t = claims.topology
    slot_of, opposite = t.slot_of, t.opposite
    observed_roles = {}
    for candidate in t.data_candidates:
        member, role = candidate.endpoint
        if t.variables[candidate.variable].dim:
            observed_roles.setdefault(member, []).append(role)
    mix_buckets = {}
    for claim in claims.mixtures:
        for member in claim.members:
            ports = observed_roles.get(member, ())
            roles = tuple(r for r in FACTOR_TYPES[claim.type].resolved_roles(t.factors[member].edges)
                          if r in ports)
            if len(roles) > 1 and claim.type != "gaussian_switched_affine":
                raise CompileError(f"mixture {member!r} requires at most one Gaussian DATA role")
            key = (claim.type, claim.dims, claim.selector_cardinality, roles)
            mix_buckets.setdefault(key, []).append(member)
    requirements = []
    mix_groups: list[MixGroupPlan] = []
    for (mtype, dims, k_sel, observed), bucket in sorted(mix_buckets.items()):
        members = tuple(bucket)
        gauss_roles = tuple(
            r for r in FACTOR_TYPES[mtype].resolved_roles(t.factors[members[0]].edges) if r != "selector"
        )
        gname = f"mix:{mtype}:{'x'.join(map(str, dims))}:{k_sel}"
        indices = tuple(gauss_roles.index(r) for r in observed)
        if observed:
            gname += ":observed" if observed == ("out",) else ":observed:" + ":".join(observed)
        g_gather = np.array(
            [[opposite[(m, r)] for r in gauss_roles] for m in members], dtype=np.int64
        )
        g_scatter = np.array(
            [[slot_of[(m, r)] for r in gauss_roles] for m in members], dtype=np.int64
        )
        s_gather = np.array(
            [opposite[(m, "selector")] for m in members], dtype=np.int64
        )
        s_scatter = np.array(
            [slot_of[(m, "selector")] for m in members], dtype=np.int64
        )
        mix_groups.append(
            MixGroupPlan(
                gname,
                mtype,
                dims,
                k_sel,
                tuple(members),
                g_gather,
                g_scatter,
                s_gather,
                s_scatter,
                observed_role=indices[0] if len(indices) == 1 else indices or None,
            )
        )
        keys = ("m", "W") if mtype == "gaussian_mixture" else ("A", "b", "W")
        runtime = (
            {
                "mean": ParameterRuntime(f"{gname}:m"),
                "cov": ParameterRuntime(f"{gname}:W", "covariance_to_precision"),
            }
            if mtype == "gaussian_mixture"
            else {
                "matrix": ParameterRuntime(f"{gname}:A"),
                "offset": ParameterRuntime(f"{gname}:b"),
                "cov": ParameterRuntime(f"{gname}:W", "covariance_to_precision"),
            }
        )
        requirements.append(
            array_requirement(
                claims,
                gname,
                ArrayRecipe.MIXTURE,
                members,
                tuple(f"{gname}:{key}" for key in keys),
                addresses=member_requirements(members, runtime),
            )
        )

    return tuple(
        PlanDraft(plan, requirement)
        for plan, requirement in zip(mix_groups, requirements, strict=True)
    )


def _recurrence_groups(topology, buckets):
    """Group equal branch maps; each table is shared by all rows in a group."""
    for (card, dim), members in sorted(buckets.items()):
        groups = {}
        for member in members:
            factor = topology.factors[member]
            tree = factor.recurrence_tree
            children = ()
            if tree is not None and not tree.is_decision_list():
                nodes = {gate.name: i for i, gate in enumerate(tree.gates)}
                nodes.update({j: card - 1 + j for j in range(card)})
                children = tuple((nodes[g.accept], nodes[g.reject]) for g in tree.gates)
            owners = factor.recurrence_owners
            indices = (
                owners.indices
                if owners is not None and not owners.is_source_specific()
                else ()
            )
            groups.setdefault((children, indices), []).append(member)
        for index, ((children, indices), rows) in enumerate(sorted(groups.items())):
            name = f"recurrence:{card}:{dim}"
            if children or indices:
                name += f":owners{index}" if indices else f":tree{index}"
            yield (
                name,
                card,
                dim,
                rows,
                np.array(children, np.int32) if children else None,
                indices,
            )


def _coefficient_banks(topology, groups):
    """Assign a persistent row once per source blob of each role and shape."""
    banks = {}
    for name, card, dimension, members, _, indices in groups:
        shape = (1 + max(map(max, indices)),) if indices else (card, card - 1)
        for role, tail in (("weights", (*shape, dimension)), ("offsets", shape)):
            _, rows = banks.setdefault((role, tail), (f"{name}:{role}", {}))
            for member in members:
                blob = topology.factors[member].param_blobs[role]
                rows.setdefault(blob, len(rows))
    return banks


def lower_recurrence(
    claims: SpecializedClaims, ordinary: OrdinaryMembership
) -> tuple[tuple[PlanDraft[RecurrencePlan], ...], tuple[RecurrenceComponentPlan, ...]]:
    t = claims.topology
    endpoints, slot_of, opposite = t.endpoints, t.slot_of, t.opposite
    recurrence_buckets, param_specs = claims.recurrence, claims.parameter_layouts
    requirements = []
    recurrence_members = {
        member for members in recurrence_buckets.values() for member in members
    }
    ordinary_bp = ordinary.bp_members
    recurrence_components = tuple(
        RecurrenceComponentPlan(*component)
        for component in classify_recurrence_components(
            t.variables,
            endpoints,
            ordinary_bp,
            recurrence_members,
            set(param_specs),
        )
    )
    component_of = {
        member: component_index
        for component_index, component in enumerate(recurrence_components)
        for member in component.members
    }
    recurrence_groups: list[RecurrencePlan] = []
    groups = list(_recurrence_groups(t, recurrence_buckets))
    banks = _coefficient_banks(t, groups)
    for gname, card, drive_dim, members, children, indices in groups:
        owner_count = 1 + max(map(max, indices)) if indices else 0
        shape = (owner_count,) if indices else (card, card - 1)
        roles = ("weights", "offsets")
        block = (banks["weights", (*shape, drive_dim)], banks["offsets", shape])
        keys = tuple(key for key, _ in block)
        runtime = {role: ParameterRuntime(key) for role, key in zip(roles, keys)}
        rows = np.asarray(
            [
                [bank[t.factors[m].param_blobs[role]] for m in members]
                for role, (_, bank) in zip(roles, block)
            ],
            dtype=np.int32,
        )
        addresses = tuple(
            MemberRequirement(
                m, i, runtime, True, True, dict(zip(roles, rows[:, i].tolist()))
            )
            for i, m in enumerate(members)
        )
        direct = all(len(bank) == len(members) for _, bank in block) and np.all(
            rows == np.arange(len(members))
        )
        d_scatter = np.array(
            [[slot_of[(member, role)] for role in ("out", "in")] for member in members],
            dtype=np.int64,
        )
        d_gather_both = np.stack(
            [
                d_scatter,
                np.array(
                    [
                        [opposite[(member, role)] for role in ("out", "in")]
                        for member in members
                    ],
                    dtype=np.int64,
                ),
            ],
            axis=-1,
        )
        drive_scatter = np.array(
            [slot_of[(member, "drive")] for member in members],
            dtype=np.int64,
        )
        drive_gather_both = np.stack(
            [
                drive_scatter,
                np.array(
                    [opposite[(member, "drive")] for member in members],
                    dtype=np.int64,
                ),
            ],
            axis=-1,
        )
        recurrence_groups.append(
            RecurrencePlan(
                gname,
                (card, card),
                drive_dim,
                tuple(members),
                d_gather_both,
                d_scatter,
                drive_gather_both,
                drive_scatter,
                np.asarray(
                    [component_of[member] for member in members],
                    dtype=np.int64,
                ),
                children,
                np.asarray(indices, np.int32) if indices else None,
                owner_count,
                None if direct else rows,
                keys,
            )
        )
        requirements.append(
            array_requirement(
                claims,
                gname,
                ArrayRecipe.RECURRENCE,
                members,
                keys,
                addresses=addresses,
            )
        )

    return (
        tuple(
            PlanDraft(plan, requirement)
            for plan, requirement in zip(recurrence_groups, requirements, strict=True)
        ),
        recurrence_components,
    )


def lower_precision(claims: SpecializedClaims) -> tuple[PlanDraft[PrecGroupPlan], ...]:
    t = claims.topology
    slot_of, opposite = t.slot_of, t.opposite
    prec_members = claims.precision
    requirements = []
    prec_groups: list[PrecGroupPlan] = []
    if prec_members:
        members = sorted(prec_members)
        gname = "prec:gaussian_prec"
        x_scatter = np.array([slot_of[(m, "out")] for m in members], dtype=np.int64)
        x_gather_both = np.stack(
            [
                x_scatter,
                np.array([opposite[(m, "out")] for m in members], dtype=np.int64),
            ],
            axis=-1,
        )
        tau_scatter = np.array([slot_of[(m, "prec")] for m in members], dtype=np.int64)
        tau_gather_both = np.stack(
            [
                tau_scatter,
                np.array([opposite[(m, "prec")] for m in members], dtype=np.int64),
            ],
            axis=-1,
        )
        prec_groups.append(
            PrecGroupPlan(
                gname,
                tuple(members),
                x_gather_both,
                tau_gather_both,
                x_scatter,
                tau_scatter,
            )
        )
        requirements.append(
            array_requirement(
                claims,
                gname,
                ArrayRecipe.PRECISION,
                members,
                (f"{gname}:m",),
                addresses=member_requirements(
                    members, {"mean": ParameterRuntime(f"{gname}:m")}
                ),
            )
        )

    return tuple(
        PlanDraft(plan, requirement)
        for plan, requirement in zip(prec_groups, requirements, strict=True)
    )
