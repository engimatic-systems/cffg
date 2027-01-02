"""Structural Dirichlet, P-substitution and functional-evaluator lowering."""

import numpy as np

from cffg.compiler.array_requirements import ArrayRecipe, ParameterRuntime
from cffg.compiler.compiled import DirichletGroupPlan, GfePlan, GfeTmPlan, HybridGfePlan, Mu3Plan, ParameterPool
from cffg.core.ir import FACTOR_TYPES

from .contracts import PlanDraft, SpecializedClaims
from .requirements import array_requirement, member_requirements


def lower_dirichlet(
    claims: SpecializedClaims,
) -> tuple[PlanDraft[DirichletGroupPlan], ...]:
    t = claims.topology
    slot_of, opposite = t.slot_of, t.opposite
    dir_buckets = {}
    for claim in claims.parameters:
        if claim.is_goal or claim.prior is None:
            continue
        f = t.factors[claim.layout.likelihood]
        roles = FACTOR_TYPES[f.type].edge_roles
        cards = tuple(t.variables[f.edges[role]].cardinality for role in roles)
        key = (f.type, cards, claim.layout.shape, claim.layout.axis)
        dir_buckets.setdefault(key, []).append((f.name, claim.prior, claim.variable))
    requirements = []
    dirichlet_groups: list[DirichletGroupPlan] = []
    for (ftype, cards, shape, axis), entries in sorted(dir_buckets.items()):
        roles = FACTOR_TYPES[ftype].edge_roles
        gname = f"dirvmp:{ftype}:{'x'.join(map(str, cards))}"
        members = tuple(e[0] for e in entries)
        priors = tuple(e[1] for e in entries)
        gather_both = np.array(
            [
                [[slot_of[(likelihood, r)], opposite[(likelihood, r)]] for r in roles]
                for likelihood in members
            ],
            dtype=np.int64,
        )
        scatter = gather_both[:, :, 0]
        prior_rows = {prior: row for row, prior in enumerate(dict.fromkeys(priors))}
        param_roles = {
            "categorical": "statistic",
            "matrix_cat": "matrix",
            "transition_mixture": "matrices",
        }
        leaves = [(name, param_roles[ftype]) for name in members]
        dirichlet_groups.append(
            DirichletGroupPlan(
                gname,
                ftype,
                roles,
                cards,
                members,
                priors,
                np.array([prior_rows[p] for p in priors], dtype=np.int64),
                gather_both,
                scatter,
                np.array([opposite[leaf] for leaf in leaves], dtype=np.int64),
                np.array([slot_of[leaf] for leaf in leaves], dtype=np.int64),
                shape,
                axis,
            )
        )
        requirements.append(
            array_requirement(
                claims,
                gname,
                ArrayRecipe.DIRICHLET,
                tuple(prior_rows),
                (f"{gname}:alpha0",),
            )
        )

    return tuple(
        PlanDraft(plan, requirement)
        for plan, requirement in zip(dirichlet_groups, requirements, strict=True)
    )


def lower_dirichlet_ties(claims, drafts):
    """Index readers by prior factor, including rows in different execution groups."""
    t = claims.topology
    readers = {}
    for draft in drafts:
        group = draft.plan
        for row, prior in enumerate(group.priors):
            if prior in claims.parameter_trees:
                readers.setdefault(prior, {}).setdefault(group.name, []).append(row)
    for prior, groups in sorted(readers.items()):
        tree = claims.parameter_trees[prior]
        sides = [(name, role) for _, name, role in tree]
        yield ParameterPool(
            cardinality=t.variables[tree[0][0]].cardinality,
            group_rows=tuple((name, tuple(rows)) for name, rows in groups.items()),
            parameter_edges=tuple(var for var, _, _ in tree),
            prior_scatter=np.array([t.slot_of[end] for end in sides], dtype=np.int64),
            count_scatter=np.array([t.opposite[end] for end in sides], dtype=np.int64),
        )


def lower_gfe(
    claims: SpecializedClaims,
) -> tuple[
    tuple[PlanDraft[GfePlan], ...], dict[str, tuple[str, ...]], tuple[Mu3Plan, ...]
]:
    t = claims.topology
    slot_of, opposite = t.slot_of, t.opposite
    gfe_goal_dirichlet = {
        claim.layout.likelihood: (claim.prior, claim.variable)
        for claim in claims.parameters
        if claim.is_goal and claim.prior is not None
    }
    requirements, goals = [], {}
    gfe_groups: list[GfePlan] = []
    # Params keys owned by a GFE composite: write targets for a learnable, but
    # never stat sources (the composite owns its own update path).
    mu3_groups: list[Mu3Plan] = []
    for claim in claims.gfe:
        learned, mu3, goal_learned = claim.learned, claim.mu3, claim.goal_learned
        pairs, parent_card = claim.pairs, claim.parent_card
        cards = claim.cards
        ko, ki = cards[:2]
        channel = claims.registry.bindings[claim.channel] if claim.channel else None
        gname = (
            f"gfe{'L' if learned else ''}{'M' if mu3 else ''}"
            f"{'C' if goal_learned else ''}{claim.channel}:{'x'.join(map(str, cards))}"
        )
        if parent_card:
            gname += f"_parent{parent_card}"
        obs_names = tuple(o for o, _ in pairs)
        param_blobs = () if channel else tuple(t.factors[o].param_blobs["matrix"] for o, _ in pairs)

        def state_slots(mapping):
            if channel:
                return np.array([[mapping[o, f"x{i}"] for i in range(len(cards)-1)]
                                 for o in obs_names], dtype=np.int64)
            return np.array([mapping[o, "in"] for o in obs_names], dtype=np.int64)

        goal_param_edges = (
            tuple(t.factors[g].param_edges["statistic"] for _, g in pairs)
            if goal_learned
            else ()
        )
        goal_priors = (
            tuple(gfe_goal_dirichlet[g][0] for _, g in pairs) if goal_learned else ()
        )
        goal_prior_blobs = (
            tuple(t.factors[prior].param_blobs["counts"] for prior in goal_priors)
            if goal_learned
            else ()
        )
        goal_tie_groups = (
            tuple(
                tuple(i for i, value in enumerate(goal_prior_blobs) if value == blob)
                for blob in sorted(set(goal_prior_blobs))
            )
            if goal_learned
            else ()
        )
        gfe_groups.append(
            GfePlan(
                name=gname,
                cards=cards,
                channel_keys=tuple(channel.param_keys) if channel else (),
                members=obs_names,
                gather_z=state_slots(opposite),
                scatter_z=state_slots(slot_of),
                scatter_x=np.array(
                    [slot_of[(o, "out")] for o, _ in pairs], dtype=np.int64
                ),
                learned=learned,
                mu3=mu3,
                param_blobs=param_blobs,
                goal_learned=goal_learned,
                goal_members=tuple(goal for _, goal in pairs) if goal_learned or parent_card else (),
                parent_card=parent_card,
                gather_w=np.array([opposite[(g, "in")] for _, g in pairs if parent_card], dtype=np.int64),
                scatter_w=np.array([slot_of[(g, "in")] for _, g in pairs if parent_card], dtype=np.int64),
                goal_param_edges=goal_param_edges,
                goal_priors=goal_priors,
                goal_prior_blobs=goal_prior_blobs,
                goal_tie_groups=goal_tie_groups,
                goal_prior_scatter=(
                    np.array(
                        [slot_of[(prior, "out")] for prior in goal_priors],
                        dtype=np.int64,
                    )
                    if goal_learned
                    else np.zeros(0, dtype=np.int64)
                ),
                goal_count_scatter=(
                    np.array(
                        [slot_of[(goal, "statistic")] for _, goal in pairs],
                        dtype=np.int64,
                    )
                    if goal_learned
                    else np.zeros(0, dtype=np.int64)
                ),
            )
        )
        a_key = f"{gname}:counts" if learned else f"{gname}:A"
        inputs = {
            role: ParameterRuntime(f"{gname}:{spec.key}", spec.transform, spec.probability_axis)
            for role, spec in channel.binding.parameters.items()
        } if channel else {
            "matrix": ParameterRuntime(
                a_key, "identity" if learned else "probability_to_log",
                learning_form="counts" if learned else "expected",
            )
        }
        c_key = f"{gname}:c_alpha0" if goal_learned else f"{gname}:c"
        goals[gname] = tuple(goal for _, goal in pairs)
        sources = tuple(name for pair in pairs for name in pair) + goal_priors
        requirements.append(
            array_requirement(
                claims,
                gname,
                ArrayRecipe.GFE,
                sources,
                (*(item.key for item in inputs.values()), c_key),
                auxiliary_kernels={"channel": channel} if channel else None,
                addresses=tuple(
                    intent
                    for pair in zip(
                        member_requirements(
                            obs_names, inputs,
                            writable=False,
                            statistic_source=False,
                        ),
                        member_requirements(
                            goals[gname],
                            {
                                ("matrix" if parent_card else "statistic"): ParameterRuntime(
                                    c_key,
                                    "identity"
                                    if goal_learned
                                    else "probability_to_log",
                                )
                            },
                            writable=False,
                            statistic_source=False,
                        ),
                        strict=True,
                    )
                    for intent in pair
                ),
            )
        )
        if mu3:
            for blob in sorted(set(param_blobs)):
                rows = np.array(
                    [i for i, value in enumerate(param_blobs) if value == blob],
                    dtype=np.int64,
                )
                members = tuple(obs_names[int(i)] for i in rows)
                mu3_groups.append(
                    Mu3Plan(
                        name=f"mu3:{gname}:{blob}",
                        evaluator="cffg.mu3_is.v1",
                        gfe_name=gname,
                        rows=rows,
                        members=members,
                        param_blob=blob,
                        count_key=a_key,
                        cards=(ko, ki),
                    )
                )

    return (
        tuple(
            PlanDraft(plan, requirement)
            for plan, requirement in zip(gfe_groups, requirements, strict=True)
        ),
        goals,
        tuple(mu3_groups),
    )


def lower_transition_gfe(claims: SpecializedClaims) -> tuple[PlanDraft[GfeTmPlan], ...]:
    t = claims.topology
    slot_of, opposite = t.slot_of, t.opposite
    tm_buckets = {
        (claim.cards, claim.learned): claim.members for claim in claims.transition_gfe
    }
    requirements = []
    gfe_tm_groups: list[GfeTmPlan] = []
    for ((ko, ki, ku), learned), members in sorted(tm_buckets.items()):
        gname = f"gfeTM{'L' if learned else ''}:{ko}x{ki}x{ku}"
        gather = np.array(
            [[opposite[(m, r)] for r in ("out", "in", "selector")] for m in members],
            dtype=np.int64,
        )
        scatter = np.array(
            [[slot_of[(m, r)] for r in ("out", "in", "selector")] for m in members],
            dtype=np.int64,
        )
        plan = GfeTmPlan(gname, (ko, ki, ku), tuple(members), gather, scatter, learned)
        key = f"{gname}:counts" if learned else f"{gname}:B"
        requirements.append(
            array_requirement(
                claims,
                gname,
                ArrayRecipe.GFE_TM,
                members,
                (key,),
                addresses=member_requirements(
                    members,
                    {
                        "matrices": ParameterRuntime(
                            key,
                            "identity" if learned else "probability_to_log",
                            learning_form="counts" if learned else "expected",
                        )
                    },
                    writable=False,
                    statistic_source=False,
                ),
            )
        )
        gfe_tm_groups.append(plan)

    return tuple(
        PlanDraft(plan, requirement)
        for plan, requirement in zip(gfe_tm_groups, requirements, strict=True)
    )


def lower_hybrid_gfe(claims: SpecializedClaims) -> tuple[PlanDraft[HybridGfePlan], ...]:
    t = claims.topology
    slot_of, opposite = t.slot_of, t.opposite
    requirements = []
    hybrid_gfe_groups: list[HybridGfePlan] = []
    for claim in claims.hybrid_gfe:
        mtype, dims, k_sel = claim.type, claim.dims, claim.selector_cardinality
        members, goals = claim.members, claim.goals
        gauss_roles = tuple(
            role for role in FACTOR_TYPES[mtype].edge_roles if role != "selector"
        )
        gname = f"gfeH:{mtype}:{'x'.join(map(str, dims))}:{k_sel}"
        g_gather = np.array(
            [[opposite[(member, role)] for role in gauss_roles] for member in members],
            dtype=np.int64,
        )
        g_scatter = np.array(
            [[slot_of[(member, role)] for role in gauss_roles] for member in members],
            dtype=np.int64,
        )
        s_gather = np.array(
            [opposite[(member, "selector")] for member in members],
            dtype=np.int64,
        )
        s_scatter = np.array(
            [slot_of[(member, "selector")] for member in members],
            dtype=np.int64,
        )
        goal_type = "gaussian"
        if claim.preference != "fixed":
            goal_type = "gaussian_linear"
            gname += ":" + claim.preference
            g_gather = np.column_stack((g_gather, [opposite[goal, "in"] for goal in goals]))
            g_scatter = np.column_stack((g_scatter, [slot_of[goal, "in"] for goal in goals]))
            if claim.preference == "factorized":
                # Read the previous prediction for the mean-field coordinate.
                g_gather[:, 0] = g_scatter[:, 0]
        hybrid_gfe_groups.append(
            HybridGfePlan(
                gname,
                mtype,
                dims,
                k_sel,
                tuple(members),
                tuple(goals),
                g_gather,
                g_scatter,
                s_gather,
                s_scatter,
                claim.preference,
            )
        )
        keys = ("m", "W") if mtype == "gaussian_mixture" else ("A", "b", "W")
        if claim.preference != "fixed":
            keys += ("goal_A",)
        requirements.append(
            array_requirement(
                claims,
                gname,
                ArrayRecipe.HYBRID_GFE,
                tuple(members) + tuple(goals),
                tuple(f"{gname}:{key}" for key in (*keys, "goal_m", "goal_W")),
                auxiliary_kernels={"goal": claims.registry.bindings.get(goal_type)},
            )
        )

    return tuple(
        PlanDraft(plan, requirement)
        for plan, requirement in zip(hybrid_gfe_groups, requirements, strict=True)
    )
