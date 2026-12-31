"""Domain-compatible execution groups and active views of numerical parameter banks."""

from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np

from cffg.kernels import registry as kernels
from cffg.kernels._immutable import ImmutableRecord
from cffg.compiler.compiled import NEG


@dataclass(frozen=True)
class ParameterRows:
    name: str
    bank: str
    start: int
    size: int
    capacity: int
    shape: tuple
    domain: tuple
    fill: float = NEG


@dataclass(frozen=True)
class ReservedLayout(ImmutableRecord):
    groups: tuple
    gfe_groups: tuple
    stage_rows: tuple
    parameters: tuple
    latent_widths: dict

    @classmethod
    def build(cls, arena):
        spec = arena.reservation
        owners, latent_widths = [], {}
        stage_rows = [None] * len(arena.groups)

        def merge(plans, is_gfe):
            by_key = defaultdict(list)
            for index, plan in enumerate(plans):
                if is_gfe:
                    flexible = not (plan.learned or plan.goal_learned or plan.mu3 or plan.parent_card or plan.channel_keys)
                else:
                    flexible = (
                        plan.kernel is None
                        or plan.kernel.binding.dense_log_parameter is not None
                    )
                cards = tuple(map(spec.domain, plan.cards)) if flexible else plan.cards
                # Teach only kernels with a declared domain embedding to share
                # domains. All other registered kernels keep their exact shapes.
                if flexible and spec.domain_buckets:
                    stem = "observation_gfe" if is_gfe else plan.mode + ":" + plan.type
                    name = stem + ":" + "x".join(map(str, cards))
                else:
                    name = plan.name
                by_key[name, cards].append((index, plan))
            result = []
            for (name, cards), parts in sorted(by_key.items()):
                example = parts[0][1]
                params = {}
                if not is_gfe and example.kernel is not None:
                    params = kernels.parameter_paths(example.kernel, name)
                changes = dict(
                    name=name,
                    cards=cards,
                    members=tuple(
                        member for _, plan in parts for member in plan.members
                    ),
                )
                for key in (
                    ("gather_z", "scatter_z", "scatter_x", "gather_w", "scatter_w")
                    if is_gfe
                    else ("gather", "scatter", "gather_both")
                ):
                    if getattr(example, key) is not None:
                        changes[key] = np.concatenate(
                            [getattr(p, key) for _, p in parts]
                        )
                if not is_gfe:
                    changes["parameter_paths"] = tuple(params.items())
                elif example.goal_members:
                    changes["goal_members"] = tuple(
                        m for _, p in parts for m in p.goal_members
                    )
                combined = replace(example, **changes)
                capacity = spec.rows(combined)
                start = 0
                for index, plan in parts:
                    n = len(plan.members)
                    if is_gfe:
                        for key, value in arena.log_params.items():
                            if not key.startswith(plan.name + ":") or value.shape[
                                :1
                            ] != (n,):
                                continue
                            suffix = key[len(plan.name) :]
                            shape = value.shape[1:]
                            domain = (
                                cards
                                if suffix == ":A"
                                else cards[:1]
                                if suffix == ":c" and not plan.parent_card
                                else shape
                            )
                            owners.append(
                                ParameterRows(
                                    key,
                                    name + suffix,
                                    start,
                                    n,
                                    capacity,
                                    shape,
                                    domain,
                                    0.0 if suffix == ":c" or plan.channel_keys else NEG,
                                )
                            )
                    else:
                        stage_rows[index] = (len(result), start)
                        for role, key in plan.parameter_paths:
                            shape = arena.log_params[key].shape[1:]
                            dense = plan.kernel.binding.dense_log_parameter == role
                            owners.append(
                                ParameterRows(
                                    key,
                                    params[role],
                                    start,
                                    n,
                                    capacity,
                                    shape,
                                    cards if dense else shape,
                                )
                            )
                    start += n
                if (
                    is_gfe
                    and spec.domain_buckets
                    and not (example.learned or example.goal_learned or example.mu3 or example.parent_card or example.channel_keys)
                ):
                    latent_widths[name] = np.concatenate(
                        [np.full(len(p.members), p.cards[1]) for _, p in parts]
                    )
                result.append(combined)
            return tuple(result)

        groups = merge(arena.groups, False)
        gfe = merge(arena.gfe_groups, True)
        other_groups = (
            *arena.gauss_groups,
            *arena.ef_groups,
            *arena.mix_groups,
            *arena.dirichlet_groups,
            *arena.gfe_tm_groups,
            *arena.hybrid_gfe_groups,
            *arena.prec_groups,
        )
        for group in other_groups:
            keys = {p for _, p in getattr(group, "parameter_paths", ())}
            for key, value in arena.log_params.items():
                n = len(group.members)
                if (key in keys or key.startswith(group.name + ":")) and value.shape[
                    :1
                ] == (n,):
                    owners.append(
                        ParameterRows(
                            key,
                            key,
                            0,
                            n,
                            spec.rows(group),
                            value.shape[1:],
                            value.shape[1:],
                        )
                    )
        return cls(groups, gfe, tuple(stage_rows), tuple(owners), latent_widths)


def validate_reserved_shapes(arena):
    """Admit callbacks on the actual padded shapes after resolving all members."""
    import jax

    from cffg.kernels.packing import CompileError
    from cffg.kernels.runtime import validate_discrete_shapes, validate_gaussian_shapes

    layout = arena.reserved_layout
    shapes = {
        r.bank: jax.ShapeDtypeStruct(
            (r.capacity, *r.domain), arena.log_params[r.name].dtype
        )
        for r in layout.parameters
    }
    for group in (*layout.groups, *arena.gauss_groups):
        if group.kernel is None:
            continue
        params = {key: shapes[path] for key, path in group.parameter_paths}
        count = arena.reservation.rows(group)
        try:
            if hasattr(group, "cards"):
                validate_discrete_shapes(group, params, arena.semiring, row_count=count)
            else:
                validate_gaussian_shapes(group, params, row_count=count)
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            raise CompileError(f"kernel {group.kernel.impl_id!r}: {error}") from error
