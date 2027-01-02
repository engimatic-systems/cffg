"""Materialize declared member addresses and bind learning source/target pairs."""

from dataclasses import dataclass, field

import numpy as np

from cffg.compiler.array_requirements import ParameterRuntime
from cffg.compiler.compiled import LearnPlan, LearnTarget, MemberAddress, ParameterAddress
from cffg.kernels.packing import CompileError
from cffg.core.ir import Template


@dataclass
class AddressBuilder:
    """Private mutable bookkeeping; final resolved data owns publication."""

    member_of: dict[str, MemberAddress] = field(default_factory=dict)
    writable_members: set[str] = field(default_factory=set)
    learning_parameters: dict[str, ParameterRuntime] = field(default_factory=dict)
    statistic_sources: set[str] = field(default_factory=set)

    def add(self, template, requirement):
        for intent in requirement.members:
            factor = template.factors[intent.member]
            if factor.param_blobs:
                missing = sorted(set(factor.param_blobs) - set(intent.runtime))
                if missing:
                    raise CompileError(
                        f"factor {intent.member!r}: no runtime parameter address for roles {missing}"
                    )
                parameters = []
                for role, blob in sorted(factor.param_blobs.items()):
                    runtime = intent.runtime[role]
                    parameters.append(
                        ParameterAddress(
                            role,
                            blob,
                            runtime.key,
                            intent.index if intent.role_indices is None else intent.role_indices[role],
                            runtime.transform,
                            runtime.probability_axis,
                            runtime.permutation,
                        )
                    )
                    self.learning_parameters[runtime.key] = runtime
                self.member_of[intent.member] = MemberAddress(
                    factor.type, tuple(parameters)
                )
                if intent.statistic_source:
                    self.statistic_sources.add(intent.member)
            if intent.writable:
                self.writable_members.add(intent.member)


def resolve_learnables(
    t: Template,
    resolved: dict[str, np.ndarray],
    addresses: AddressBuilder,
    lowered_mixtures: frozenset[str] = frozenset(),
) -> list[LearnPlan]:
    """Bind each declared learnable to its stat sources and write targets
    after every earlier compile gate has passed.

    Every factor reading one of the learnable's blobs becomes a target, so a
    posterior update reaches every instance that shares the parameter — the
    tying the IR already expresses by blob name. Family owners declare which
    readers can supply statistics; an explicit source list can narrow that
    selection. GFE composites are write-only in declared learning because they
    own their parameter-message updates separately."""
    from cffg.core.gaussian_agent import regime_transition_owner
    from cffg.core.recurrence_tree import recurrence_layout
    from cffg.kernels.families import FAMILIES
    from cffg.kernels.learning_schema import persistent_schema

    plans: list[LearnPlan] = []
    member_of = addresses.member_of
    for name in sorted(t.learnables):
        spec = t.learnables[name]
        if spec.family not in FAMILIES:
            raise CompileError(
                f"learnable {name!r}: unknown conjugate family {spec.family!r} "
                f"(known: {sorted(FAMILIES)})"
            )
        blobs = set(spec.blobs)
        readers = sorted(
            f.name for f in t.factors.values() if blobs & set(f.param_blobs.values())
        )
        if not readers:
            raise CompileError(
                f"learnable {name!r}: no factor reads blobs {sorted(blobs)}"
            )
        # The central affine node supplies moments, but ownership belongs to the source model.
        ftypes = {"gaussian_affine_mixture" if r in lowered_mixtures else t.factors[r].type
                  for r in readers}
        if len(ftypes) > 1:
            raise CompileError(
                f"learnable {name!r}: blobs {sorted(blobs)} are read by mixed factor "
                f"types {sorted(ftypes)}; one posterior needs one sufficient statistic"
            )
        ftype = ftypes.pop()
        family = FAMILIES[spec.family]
        # Only the blobs this template actually reads: one learnable spans a
        # probability blob and a counts blob (build_rollout's A/Ac, Bs/Bc), and
        # a perception graph resolves the first while a planning graph with
        # parameter uncertainty resolves the second.
        shapes = {
            b: tuple(np.shape(resolved[b])) for b in sorted(blobs) if b in resolved
        }
        # Which parameter ROLE each blob fills. A multi-parameter family
        # writes its outputs by role, so a gaussian_linear's matrix, offset
        # and cov blobs each receive their own part of one MNIW rollover.
        roles = {
            b: role
            for r in readers
            for role, b in t.factors[r].param_blobs.items()
            if b in blobs
        }
        for reader in readers:
            for role, blob in t.factors[reader].param_blobs.items():
                if blob in roles and role != roles[blob]:
                    raise CompileError(
                        f"learnable {name!r}: blob {blob!r} has incompatible target roles"
                    )
        try:
            family.check(name, ftype, shapes, roles)
        except ValueError as err:
            raise CompileError(str(err)) from None

        targets: list[LearnTarget] = []
        sources: list[str] = []
        layout = recurrence_layout(t, readers) if spec.family == "pg_weights" else ()
        for r in readers:
            if r not in member_of:
                raise CompileError(
                    f"learnable {name!r}: factor {r!r} ({t.factors[r].type}) has no "
                    "addressable parameter slot"
                )
            member = member_of[r]
            read = sorted(blobs & set(t.factors[r].param_blobs.values()))
            if spec.family in ("gamma", "beta") and len(read) != 2:
                raise CompileError(f"learnable {name!r} must own both roles of {r!r}")
            for blob in read:
                role = roles[blob]
                parameter = member.parameter(role)
                if parameter.blob != blob:
                    raise CompileError(
                        f"learnable {name!r}: factor {r!r} role {role!r} reads "
                        f"{parameter.blob!r}, not {blob!r}"
                    )
                interpretation = addresses.learning_parameters[parameter.key]
                targets.append(
                    LearnTarget(
                        parameter.key,
                        parameter.index,
                        interpretation.learning_form,
                        interpretation.learning_layout,
                        blob,
                        role,
                        parameter.transform,
                        r,
                    )
                )
            if r in addresses.statistic_sources and (
                spec.sources is None or r in spec.sources
            ):
                sources.append(r)
        # A graph with no sources is normal, not an error: the planning
        # template reads A only through GFE composites, and learns nothing.
        # Statistics come from the perception template, parameters flow back.
        support = None
        if spec.change_hazard is not None:
            if ftype not in ("matrix_cat", "transition_mixture") or spec.family != "dirichlet":
                raise CompileError(f"learnable {name!r}: change_hazard needs a categorical transition table")
            if ftype == "matrix_cat" and any(target.form == "counts" for target in targets):
                raise CompileError(f"learnable {name!r}: change_hazard cannot own goal-observation counts")
            values = [np.asarray(resolved[blob]) for blob in sorted(shapes)]
            if any(np.iscomplexobj(value) or not np.isfinite(value).all()
                   or (value < 0).any() for value in values):
                raise CompileError(f"learnable {name!r}: transition inputs must be finite and nonnegative")
            masks = [value > 0 for value in values]
            axis = 1 if ftype == "transition_mixture" else 0
            support = masks[0]
            if not np.all(support.any(axis=axis)) or not all(np.array_equal(mask, support) for mask in masks):
                raise CompileError(f"learnable {name!r}: incompatible or empty transition support")
        plan = LearnPlan(
            name, spec.family, ftype, shapes, tuple(sources), tuple(targets),
            spec.semantic_identity, change_hazard=spec.change_hazard,
            transition_support=support, recurrence_layout=layout,
        )
        try:
            persistent_schema(plan, family)
        except ValueError as error:
            raise CompileError(str(error)) from error
        plans.append(plan)
    if regime_transition_owner(t) is not None:
        addresses.writable_members.discard(t.agent.regime.transition)
    return plans
