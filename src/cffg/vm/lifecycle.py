"""State initialization, observation binding and fresh-trial goal priors."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from cffg.kernels import registry as kernels, runtime
from cffg.kernels._immutable import FrozenMap
from cffg.kernels.ef import log_support
from cffg.vm.interval_support import IntervalSupport
from cffg.compiler.compiled import NEG, Arena
from cffg.kernels.changing_learning import initial_count_errors
from cffg.vm.runtime_types import State, _replace


@jax.jit
def _scatter_observations(updates):
    # Missing numeric observations have index -1. Drop those writes to retain
    # cached values while binding an arbitrary mask with one compiled shape.
    return {
        name: buffer.at[indices].set(values, mode="drop", wrap_negative_indices=False)
        for name, (buffer, indices, values) in updates.items()
    }


@jax.jit
def _bind_clamped_slots(messages, mask, evidence, external, internal, missing):
    # DATA stays independent of the commitment. A missing observation
    # exposes the commitment again on the external side.
    use_clamp = missing & mask[internal]
    hot = jnp.where(evidence[external], 0., NEG).astype(messages.dtype)
    values = jnp.where(use_clamp, hot, messages[external])
    return messages.at[external].set(values), mask.at[external].set(use_clamp)


class _ObservationWrites:
    """Collect validated segments in host memory until the entire bind succeeds."""

    def __init__(self):
        self.parts = {}

    def add(self, name, indices, values):
        self.parts.setdefault(name, []).append((indices, values))

    def numeric(self, values_name, mask_name, row, indices, value):
        self.add(mask_name, (row,), (value is not None,))
        self.add(values_name, indices, value)

    def apply(self, state):
        updates = {}
        for name, parts in self.parts.items():
            buffer = getattr(state, name)
            count = sum(len(indices) for indices, _ in parts)
            # Reuse compiled executables across different partial bind sizes.
            # The padding address is dropped and cannot overwrite a cached value.
            capacity = min(buffer.size, max(16, 1 << (count - 1).bit_length()))
            addresses = np.full(capacity, -1, dtype=np.intp)
            payload = np.zeros(capacity, dtype=buffer.dtype)
            start = 0
            for indices, values in parts:
                end = start + len(indices)
                if values is not None:
                    if isinstance(indices, range):
                        addresses[start:end] = np.arange(indices.start, indices.stop)
                    else:
                        addresses[start:end] = indices
                    payload[start:end] = values
                start = end
            updates[name] = (buffer, addresses, payload)
        return _replace(state, **_scatter_observations(updates)) if updates else state


@dataclass(frozen=True)
class StateLifecycle:
    """Host operations over immutable layout and current numerical inputs."""

    arena: Arena
    intervals: IntervalSupport | None = field(init=False, repr=False)
    categorical_segments: Mapping[str, range] = field(init=False, repr=False)
    gaussian_segments: Mapping[str, range] = field(init=False, repr=False)
    gaussian_validators: Mapping[str, Callable] = field(init=False, repr=False)

    assignments: tuple = field(init=False, repr=False)
    parameter_rows: tuple = field(init=False, repr=False)
    changing_count_errors: tuple[tuple[str, str, str], ...] = field(init=False, repr=False)

    def __post_init__(self):
        a = self.arena
        object.__setattr__(self, "intervals", IntervalSupport.build(a))
        object.__setattr__(self, "assignments", tuple(
            c for c in a.constraint_groups if c.type == "alldifferent"
        ))
        from cffg.vm.reserved_parameters import parameter_layout
        object.__setattr__(self, "parameter_rows", parameter_layout(a))
        object.__setattr__(self, "changing_count_errors", initial_count_errors(a))
        message_starts = np.asarray(a.message_starts)
        gaussian_starts = np.asarray(a.g_obs_starts)
        object.__setattr__(self, "categorical_segments", FrozenMap({
            port: range(message_starts[slot], message_starts[slot] + a.edges[a.ports[port].variable].card)
            for port, slot in a.data_slots.items()
        }))
        object.__setattr__(self, "gaussian_segments", FrozenMap({
            port: range(gaussian_starts[row], gaussian_starts[row] + dim)
            for port, (row, dim) in a.gauss_data.items()
        }))
        validators = {
            int(row): group.kernel.binding.conditioning.validate
            for group in self.arena.gauss_groups
            if group.obs_rows is not None
            for row in np.asarray(group.obs_rows).flat
        }
        if a.gaussian_taps:
            from cffg.kernels.gaussian_taps import validate_point
            validators.update(dict.fromkeys(a.gaussian_taps.values(), validate_point))
        object.__setattr__(
            self,
            "gaussian_validators",
            FrozenMap(
                {
                    port: validators[row]
                    for port, (row, _) in self.arena.gauss_data.items()
                }
            ),
        )

    def initial_parameters(self) -> dict[str, jax.Array]:
        """Convert defaults using the precision setting active at this call."""
        if self.arena.reservation is None:
            params = {name: jnp.asarray(p) for name, p in self.arena.log_params.items()}
        else:
            from cffg.vm.reserved_parameters import ReservedParameters
            params = ReservedParameters.pack(self.arena.log_params, self.parameter_rows)
        for key, dtype, error in self.changing_count_errors:
            if params[key].dtype.str == dtype:
                raise ValueError(error)
        return params

    def init_state(self, params: dict[str, jax.Array]) -> State:
        """Install supplied initial parameters and representation-specific arrays."""
        a = self.arena
        messages = self._initial_messages(params)
        if a.dirichlet_ties:
            groups = {g.name: g for g in a.dirichlet_groups}
            for pool in a.dirichlet_ties:
                name, rows = pool.group_rows[0]
                row = groups[name].prior_rows[rows[0]]
                prior = params[name + ":alpha0"][row].ravel()
                messages = messages.at[a.message_indices(pool.prior_scatter, pool.cardinality)].set(prior)
        state = State(
            messages=messages,
            params=params,
            g_eta=jnp.zeros(a.n_g_eta_values),  # zeros = vacuous
            g_lam=jnp.zeros(a.n_g_lam_values),
            g_obs=jnp.zeros(a.n_g_obs_values),
            g_mask=jnp.zeros(a.n_obs_rows),
            ef_eta=jnp.zeros((a.n_efslots, 2)),  # zeros = vacuous
            ef_obs=jnp.zeros(a.n_ef_obs),
            ef_mask=jnp.zeros(a.n_ef_obs),
            clamp_mask=jnp.zeros(a.n_message_values, dtype=bool),
            clamp_evidence=jnp.zeros(a.n_message_values, dtype=bool),
        )

        return self.intervals.refresh(a, state) if self.intervals else state

    def _initial_messages(self, params):
        """Expose registered unary potentials before the first support-face choice."""
        messages = self.uniform_messages()
        facing = {int(slot) for plan in self.arena.gfe_groups if plan.parent_card or plan.channel_keys
                  for slot in (*np.ravel(plan.gather_z), *plan.gather_w)}
        facing.update(int(slot) for c in self.assignments if c.cards[0] > 10 for slot in c.gather)
        return self._seed_unary(messages, params, facing)

    def _seed_unary(self, messages, params, facing):
        if not facing:
            return messages
        for group in self.arena.groups:
            if len(group.cards) != 1:
                continue
            rows = np.flatnonzero(np.isin(group.scatter[:, 0], tuple(facing)))
            if rows.size:
                potentials = runtime.discrete_potential(group, runtime.parameters(group, params))
                idx = self.arena.message_indices(group.scatter[rows, 0], group.cards[0])
                messages = messages.at[idx].set(potentials[rows])
        return messages

    def refresh_assignments(self, state, *, before=None):
        """A new DATA or unary face invalidates derived cofactors, never commitments."""
        if not self.assignments:
            return state
        current = state.messages
        facing = {int(slot) for c in self.assignments for slot in c.gather}
        seeded = self._seed_unary(current, state.params, facing)
        seeded = jnp.where(state.clamp_mask, current, seeded)
        changed = log_support(seeded) != log_support(current if before is None else before)
        messages = current
        for plan in self.assignments:
            k = plan.cards[0]
            inputs = self.arena.message_indices(plan.gather, k)
            outputs = self.arena.message_indices(plan.scatter, k)
            stale = jnp.any(changed[inputs])
            messages = messages.at[inputs].set(jnp.where(stale, seeded[inputs], messages[inputs]))
            messages = messages.at[outputs].set(jnp.where(
                stale & ~state.clamp_mask[outputs], -jnp.log(k), messages[outputs]))
        return _replace(state, messages=messages)

    def uniform_messages(self) -> jax.Array:
        rows = np.zeros(self.arena.n_message_values)
        for e in self.arena.edges.values():
            if e.dim or e.ef:
                continue  # gaussian/EF slots live in their own arenas
            if self.arena.reservation is not None and not e.param_shape:
                width = self.arena.reservation.domain(e.card)
                if width != e.card:
                    for slot in (e.slot0, e.slot1):
                        rows[self.arena.message_indices(slot, width)[e.card:]] = NEG
            initial = 0.0 if e.param_shape else -np.log(e.card)
            rows[self.arena.message_indices(e.slot0, e.card)] = initial
            rows[self.arena.message_indices(e.slot1, e.card)] = initial
        return jnp.asarray(rows)

    def refresh_hybrid_support(self, state):
        """A carried bank or a new clamp can reopen structural zeros from a prior solve."""
        return self.evidence_only(state) if np.any(np.asarray(state.messages) == NEG) else state

    def evidence_only(self, state: State) -> State:
        """Retain DATA and commitments, discarding inferred categorical support."""
        messages = np.asarray(self._initial_messages(state.params)).astype(state.messages.dtype)
        source = np.asarray(state.messages)
        for segment in self.categorical_segments.values():
            rows = slice(segment.start, segment.stop)
            messages[rows] = source[rows]
        mask = np.asarray(state.clamp_mask)
        messages[mask] = np.where(np.asarray(state.clamp_evidence)[mask], 0., NEG)
        return _replace(state, messages=jnp.asarray(messages))

    def bind_data(self, state: State, observations: dict) -> State:
        """Validate the partial host update, then scatter just its named observations."""
        writes = _ObservationWrites()
        categorical = []
        for port, value in observations.items():
            if port in self.arena.ef_data:
                row, fam = self.arena.ef_data[port]
                if value is not None:
                    validator = kernels.observation_validator(fam)
                    try:
                        value = float(value) if validator is None else validator(value)
                    except ValueError as err:
                        raise ValueError(f"port {port!r}: {err}") from None
                writes.numeric("ef_obs", "ef_mask", row, (row,),
                               None if value is None else (value,))
            elif port in self.arena.gauss_data:
                row, dim = self.arena.gauss_data[port]
                if np.ma.isMaskedArray(value):
                    mask = np.ma.getmaskarray(value)
                    if mask.any():
                        if value.size != dim or not mask.all():
                            raise ValueError(f"port {port!r}: mask the entire Gaussian row")
                        value = None
                if value is not None:
                    try:
                        value = np.asarray(self.gaussian_validators[port](value, dim),
                                           dtype=np.float64)
                        if self.arena.gaussian_taps and row in self.arena.gaussian_taps.values():
                            if not np.all(np.abs(value) <= np.finfo(state.g_obs.dtype).max):
                                raise ValueError("tap value must be finite in the state dtype")
                        if value.shape != (dim,):
                            raise ValueError(
                                f"observation validator returned shape {value.shape}, expected {(dim,)}"
                            )
                    except ValueError as err:
                        raise ValueError(f"port {port!r}: {err}") from None
                writes.numeric("g_obs", "g_mask", row, self.gaussian_segments[port], value)
            elif port in self.categorical_segments:
                indices = self.categorical_segments[port]
                card = len(indices)
                if value is None:
                    message = np.full(card, -np.log(card))
                else:
                    if not 0 <= value < card:
                        raise ValueError(f"port {port!r}: value {value} out of range [0, {card})")
                    message = np.full(card, NEG)
                    message[value] = 0.0
                writes.add("messages", indices, message)
                edge = self.arena.edges[self.arena.ports[port].variable]
                start = self.arena.message_starts[edge.slot0]
                categorical.extend((i, start, value is None) for i in indices)
            else:
                raise KeyError(
                    f"no DATA port {port!r}; have "
                    f"{sorted([*self.arena.data_slots, *self.arena.gauss_data, *self.arena.ef_data])}"
                )
        bound = writes.apply(state)
        if categorical:
            external, internal, missing = map(np.asarray, zip(*categorical, strict=True))
            messages, mask = _bind_clamped_slots(
                bound.messages, state.clamp_mask, state.clamp_evidence, external, internal, missing
            )
            bound = _replace(bound, messages=messages, clamp_mask=mask)
            bound = self.refresh_assignments(bound, before=state.messages)
        return self.intervals.refresh(self.arena, bound) if self.intervals else bound

    def with_goal_priors(self, state: State, priors: dict[str, np.ndarray]) -> State:
        """Install trial priors on a fresh state without accumulating sweeps.

        Counts already present on a goal parameter edge prove that the state
        has participated in inference. Callers must start the next trial from
        ``init_state`` rather than add a posterior to an old count message.
        """
        known = {
            blob for group in self.arena.gfe_groups for blob in group.goal_prior_blobs
        }
        unknown = sorted(set(priors) - known)
        if unknown:
            raise KeyError(
                f"unknown learned-goal prior blobs {unknown}; have {sorted(known)}"
            )
        params = dict(state.params)
        for group in self.arena.gfe_groups:
            if not group.goal_learned:
                continue
            existing = np.asarray(
                state.messages[
                    self.arena.message_indices(group.goal_count_scatter, group.cards[0])
                ]
            )
            if np.any(existing != 0):
                raise ValueError(
                    "goal priors can only be installed on a fresh inference "
                    "state; within-trial count messages are replaced per sweep"
                )
            alpha0 = params[group.name + ":c_alpha0"]
            for row, blob in enumerate(group.goal_prior_blobs):
                if blob not in priors:
                    continue
                value = np.asarray(priors[blob])
                if (
                    value.shape != (group.cards[0],)
                    or not np.all(np.isfinite(value))
                    or not np.all(value > 0)
                ):
                    raise ValueError(
                        f"goal prior {blob!r}: expected finite positive shape "
                        f"{(group.cards[0],)}, got {value.shape}"
                    )
                alpha0 = alpha0.at[row].set(jnp.asarray(value, dtype=alpha0.dtype))
            params[group.name + ":c_alpha0"] = alpha0
        return _replace(state, params=params)
