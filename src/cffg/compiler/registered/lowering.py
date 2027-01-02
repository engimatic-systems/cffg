"""Registered same-arena structure, without loading arrays or assigning rows."""

import numpy as np

from cffg.kernels import registry as kernels
from cffg.compiler.array_requirements import (
    ArrayDestination,
    ArrayInput,
    ArrayRecipe,
    ArrayRequirement,
)
from cffg.compiler.compiled import GroupPlan
from cffg.core.ir import FACTOR_TYPES, Template
from cffg.compiler.specialized.contracts import SpecializedClaims
from cffg.compiler.topology import TopologyLayout

from .contracts import (
    DiscreteDraft,
    EfDraft,
    EqualityReference,
    GaussianDraft,
    ObservationIntent,
    ObservationSource,
    RegisteredPlanDrafts,
    RegistrySnapshot,
)
from .requirements import member_requirements, source_requirements


def _conditioning(topology, claims, registry):
    gaussian, ef, discrete, problems = {}, {}, {}, []
    for candidate in topology.data_candidates:
        variable = topology.variables[candidate.variable]
        member, role = candidate.endpoint
        kind = topology.factors[member].type
        if variable.dim:
            kernel = registry.for_factor(topology.factors[member])
            conditioning = (
                kernel.binding.conditioning
                if kernel is not None and kernel.arena == "gaussian"
                else None
            )
            if conditioning is not None and conditioning.admits(role):
                gaussian[candidate.variable] = candidate.port
            elif (role == "out" or kind == "gaussian_switched_affine") and any(
                member in group.members for group in claims.mixtures
            ):
                continue  # The mixed-domain plan owns the observation.
            elif kind == "equality":
                continue  # resolve_taps checks the entire equality class and its endpoints.
            elif candidate.port in claims.conditioning_problems:
                problems.append(claims.conditioning_problems[candidate.port])
            else:
                problems.append(
                    f"port {candidate.port!r}: Gaussian DATA port on {member!r}/{role!r} "
                    "requires a registered conditioning role"
                )
        elif variable.ef:
            if kind in registry.conditioned_out_types and role == "out":
                ef[candidate.variable] = candidate.port
            else:
                problems.append(
                    f"port {candidate.port!r}: EF DATA ports must clamp a conditioned "
                    f"observation kernel's 'out' edge "
                    f"({sorted(registry.conditioned_out_types)}), not "
                    f"{member!r}/{role!r}"
                )
        else:
            discrete[candidate.port] = candidate.external_slot
    return gaussian, ef, discrete, tuple(problems)


def _group_keys(t, claims, gauss_data_ports, registry):
    """Compatibility membership product; specialized routes are already chosen.

    This read-only pass runs before draft completion. Its first error is raised
    only at the former remaining-factor grouping checkpoint, after GFE packing.
    """
    buckets, gauss_buckets, ef_buckets = {}, {}, {}
    problem = None
    specialized_members = set(claims.precision) | set(claims.constraints)
    specialized_members.update(
        member for claim in claims.mixtures for member in claim.members
    )
    specialized_members.update(
        member for members in claims.recurrence.values() for member in members
    )
    for fname in sorted(t.factors):
        if fname in claims.consumed:
            continue
        if fname in claims.grouping_problems:
            problem = problem or claims.grouping_problems[fname]
            continue
        if fname in specialized_members:
            continue
        if fname in claims.equalities:
            route = claims.equalities[fname]
            destination = {
                "discrete": buckets,
                "gaussian": gauss_buckets,
                "ef": ef_buckets,
            }[route.arena]
            destination.setdefault(route.key, []).append(fname)
            continue
        f = t.factors[fname]
        ft = FACTOR_TYPES[f.type]
        roles = ft.resolved_roles(f.edges)
        kern = registry.for_factor(f)
        if ft.family == "hybrid" and kern is not None and kern.arena == "gaussian":
            roles = kern.binding.roles
        if ft.family in ("gaussian", "hybrid") or (
            ft.family == "any" and t.variables[f.edges[roles[0]]].dim > 0
        ):
            dims = tuple(t.variables[f.edges[r]].dim for r in roles)
            if kern is None or kern.arena != "gaussian":
                problem = (
                    problem or f"factor type {f.type!r} has no Gaussian kernel binding"
                )
                continue
            conditioning = kern.binding.conditioning
            data_roles = [r for r in roles if f.edges[r] in gauss_data_ports
                          and conditioning is not None and conditioning.admits(r)]
            if len(data_roles) > 1 and f.type != "gaussian_affine":
                problem = problem or f"{fname!r} supports only one conditioned Gaussian DATA role"
                continue
            observed = bool(data_roles)
            gtype = f.type
            if observed:
                gtype = conditioning.plan_type or f"{f.type}:observed:" + ":".join(data_roles)
            configuration = f.function.grouping_key if f.function is not None else ""
            gauss_buckets.setdefault((gtype, dims, f.type, observed, configuration), []).append(fname)
        elif ft.family == "ef" or (
            ft.family == "any" and bool(t.variables[f.edges[roles[0]]].ef)
        ):
            kern = registry.bindings.get(f.type)
            if kern is None:
                problem = problem or (
                    f"factor {fname!r}: EF type {f.type!r} has no registered "
                    "FactorKernel — register one before compiling (cff-ri8m)"
                )
                continue
            ef_buckets.setdefault((f.type, kern.family), []).append(fname)
        else:
            cards = tuple(t.variables[f.edges[r]].cardinality for r in roles)
            kernel = registry.bindings.get(f.type)
            mode = (kernel.binding.mode(fname in claims.mean_field)
                    if kernel and kernel.arena == "discrete" else "bp")
            buckets.setdefault((f.type, cards, mode), []).append(fname)
    return buckets, gauss_buckets, ef_buckets, problem


def _addresses(topology, members, roles):
    gather = np.array(
        [[topology.opposite[member, role] for role in roles] for member in members],
        dtype=np.int64,
    )
    scatter = np.array(
        [[topology.slot_of[member, role] for role in roles] for member in members],
        dtype=np.int64,
    )
    return gather, scatter


def _parameter_paths(kernel, name):
    if kernel is None:
        return {}, None
    try:
        return kernels.parameter_paths(kernel, name), None
    except ValueError as error:
        return {}, str(error)


def _arrays(topology, name, members, kernel, paths, source_of, *, rejected=False):
    inputs = []
    for member in members:
        factor = topology.factors[member]
        for role, blob in sorted(factor.param_blobs.items()):
            pending = source_of[member, role].shape
            inputs.append(ArrayInput(member, role, blob, None, pending))
    return ArrayRequirement(
        name,
        ArrayRecipe.REGISTERED,
        tuple(inputs),
        tuple(ArrayDestination("parameter", value) for value in paths.values()),
        members=()
        if rejected
        else member_requirements(topology, name, members, kernel, paths),
    )


def _observation(topology, members, role, role_index, ports):
    names = role if isinstance(role, tuple) else (role,)
    return ObservationIntent(
        role,
        role_index,
        tuple(
            ObservationSource(
                member,
                ports.get(topology.factors[member].edges[role]),
                topology.factors[member].edges[role],
                topology.variables[topology.factors[member].edges[role]].dim,
                topology.variables[topology.factors[member].edges[role]].ef,
            )
            for member in members
            for role in names
        ),
    )


def lower_registered(
    template: Template,
    topology: TopologyLayout,
    claims: SpecializedClaims,
    semiring: str,
    registry: RegistrySnapshot,
) -> RegisteredPlanDrafts:
    """Capture registered metadata; preserve all numeric/callback checkpoints."""
    sources = source_requirements(topology, registry)
    source_of = {(source.factor, source.role): source for source in sources}
    gauss_ports, ef_ports, data_slots, conditioning_problems = _conditioning(
        topology, claims, registry
    )
    discrete_keys, gaussian_keys, ef_keys, grouping_problem = _group_keys(
        topology,
        claims,
        gauss_ports,
        registry,
    )
    discrete, gaussian, ef = [], [], []
    for key, members in sorted(discrete_keys.items()):
        if members[0] in claims.equalities:
            discrete.append(EqualityReference(key, tuple(members)))
            continue
        kind, cards, mode = key
        roles = FACTOR_TYPES[kind].resolved_roles(template.factors[members[0]].edges)
        name = f"{mode}:{kind}:{'x'.join(map(str, cards))}"
        gather, scatter = _addresses(topology, members, roles)
        kernel = registry.bindings.get(kind)
        problem = None
        if kernel is None or kernel.arena != "discrete":
            problem = f"factor type {kind!r} has no discrete kernel binding"
        elif semiring not in kernel.binding.semirings:
            problem = f"kernel {kernel.impl_id!r} does not support {semiring!r}"
        paths, path_problem = (
            _parameter_paths(kernel, name) if problem is None else ({}, None)
        )
        plan = GroupPlan(
            name,
            kind,
            roles,
            cards,
            tuple(members),
            gather,
            scatter,
            mode,
            np.stack([scatter, gather], axis=-1),
            kernel,
            tuple(paths.items()),
        )
        discrete.append(
            DiscreteDraft(
                plan,
                _arrays(
                    topology,
                    name,
                    members,
                    kernel,
                    paths,
                    source_of,
                    rejected=bool(problem or path_problem),
                ),
                problem,
                path_problem,
            )
        )
    for key, members in sorted(gaussian_keys.items()):
        if members[0] in claims.equalities:
            gaussian.append(EqualityReference(key, tuple(members)))
            continue
        kind, dims, base, observed, configuration = key
        kernel = registry.for_factor(template.factors[members[0]])
        roles = FACTOR_TYPES[base].resolved_roles(template.factors[members[0]].edges)
        s_gather = s_scatter = None
        if kernel.binding.selector_support is not None:
            roles = kernel.binding.roles
            s_gather, s_scatter = (a[:, 0] for a in _addresses(topology, members, ("selector",)))
        name = f"gauss:{kind}:{'x'.join(map(str, dims))}"
        if configuration:
            import hashlib

            name += ":" + hashlib.sha256(configuration.encode()).hexdigest()
        gather, scatter = _addresses(topology, members, roles)
        observation = None
        if observed:
            names = tuple(r for r in roles if template.factors[members[0]].edges[r] in gauss_ports)
            indices = tuple(roles.index(r) for r in names)
            observation = _observation(
                topology, members, names[0] if len(names) == 1 else names,
                indices[0] if len(names) == 1 else indices, gauss_ports,
            )
        paths, path_problem = _parameter_paths(kernel, name)
        gaussian.append(
            GaussianDraft(
                name,
                kind,
                roles,
                dims,
                tuple(members),
                gather,
                scatter,
                kernel,
                tuple(paths.items()),
                observation,
                _arrays(
                    topology,
                    name,
                    members,
                    kernel,
                    paths,
                    source_of,
                    rejected=bool(path_problem),
                ),
                path_problem,
                s_gather,
                s_scatter,
            )
        )
    for key, members in sorted(ef_keys.items()):
        if members[0] in claims.equalities:
            ef.append(EqualityReference(key, tuple(members)))
            continue
        kind, family = key
        kernel = registry.bindings[kind]
        roles = kernel.message_roles
        name = f"ef:{kind}:{family}"
        gather, scatter = _addresses(topology, members, roles)
        observation = None
        if kernel.observed_out is not None:
            observation = _observation(topology, members, "out", None, ef_ports)
        paths = {key: f"{name}:{key}" for key in kernel.param_keys}
        ef.append(
            EfDraft(
                name,
                kind,
                family,
                roles,
                tuple(members),
                gather,
                scatter,
                kernel,
                observation,
                _arrays(topology, name, members, kernel, paths, source_of),
            )
        )
    return RegisteredPlanDrafts(
        sources=sources,
        discrete=discrete,
        gaussian=gaussian,
        ef=ef,
        bp_members=frozenset(
            member
            for (_, _, mode), members in discrete_keys.items()
            if mode == "bp"
            for member in members
        ),
        data_slots=data_slots,
        conditioning_problems=conditioning_problems,
        grouping_problem=grouping_problem,
    )
