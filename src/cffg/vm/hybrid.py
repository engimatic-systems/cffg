"""D12 as one composable coordinate of the ordinary Engine sweep and ledger."""

from collections import defaultdict
from dataclasses import replace
from functools import cached_property

import jax
import jax.numpy as jnp
import numpy as np

from cffg.compiler.compiled import NEG
from cffg.kernels import hybrid_chain as ec, hybrid_separator as sep
from cffg.vm.execution.clamps import ClampedParameters, project_messages
from cffg.vm.execution.parameters import recurrence_parameters
from cffg.vm.execution.support import damp_messages, log_support
from cffg.vm.execution.synchronous import make_sweep
from cffg.vm.ledger import make_belief_energy
from cffg.vm.reserved_parameters import ReservedParameters, parameter_layout


def _exterior(arena):
    """Keep the original slot layout. Remove each absorbed incidence's +H exactly once."""
    owned, hidden = set(), set()
    for r in arena.hybrid_regions:
        owned.update((*r.gates, *r.motions, r.bank))
        hidden.update(r.absorbed_edges)
    omitted = {arena.edges[e].slot0 for e in hidden if arena.edges[e].dim}
    interior = tuple((d, pairs[~np.isin(pairs[:, 0], list(omitted))])
                     for d, pairs in arena.gauss_interior)
    edges = {e: replace(v, interior=False) if e in hidden else v for e, v in arena.edges.items()}
    slices = {}

    def outside(groups, fields):
        for group in groups:
            rows = np.array([i for i, name in enumerate(group.members) if name not in owned], dtype=int)
            if len(rows) == len(group.members):
                yield group
            elif len(rows):
                changes = {key: getattr(group, key)[rows] for key in fields
                           if getattr(group, key) is not None}
                if hasattr(group, "parameter_rows"):
                    ranges = group.parameter_rows
                    if ranges is None:
                        ranges = np.stack([np.arange(len(group.members))] * 2)
                    changes["parameter_rows"] = ranges[:, rows]
                else:
                    keys = ("W", "m") if group.type == "gaussian_mixture" else ("W", "A", "b")
                    slices.update({f"{group.name}:{key}": rows for key in keys})
                yield replace(group, members=tuple(group.members[i] for i in rows), **changes)

    mixture = tuple(outside(arena.mix_groups, ("g_gather", "g_scatter", "s_gather", "s_scatter", "obs_rows")))
    recurrence = tuple(outside(arena.recurrence_groups, (
        "d_gather_both", "d_scatter", "drive_gather_both", "drive_scatter", "component_ids")))

    def restrict(params):
        if not slices:
            return params
        values = {**params, **{key: params[key][rows] for key, rows in slices.items()}}
        return replace(params, params=values) if isinstance(params, ClampedParameters) else values

    return replace(arena, mix_groups=mixture, recurrence_groups=recurrence, edges=edges,
                   gauss_interior=interior, hybrid_regions=()), restrict


def _by_group(keys, groups):
    """Gather whole arrays per parameter layout. Graph length never unrolls the solve."""
    members = {name: (g, i) for g in groups for i, name in enumerate(g.members)}
    indices = defaultdict(list)
    for pos, (name, role) in enumerate(keys):
        g, i = members[name]
        indices[g.name, role].append((pos, i))
    lookup = {g.name: g for g in groups}
    return tuple((lookup[group], role, *np.array(rows).T) for (group, role), rows in indices.items())


def _incoming(regions, family):
    rows = [[pair[family] for pair in r.cavities] for r in regions]
    width = max(len(row) for path in rows for row in path)
    empty = np.full((len(rows), len(rows[0]), width), -1, dtype=np.int64)
    for i, path in enumerate(rows):
        for j, row in enumerate(path):
            empty[i, j, :len(row)] = row
    return empty


class _Batch:
    """Address tables for independent chain tilts of the same active shape."""

    def __init__(self, arena, regions, shape):
        self.arena, self.regions = arena, regions
        self.h, self.k, self.d = shape
        self.n = len(regions)
        self.gates = _by_group(((g, 0) for r in regions for g in r.gates), arena.recurrence_groups)
        self.channels = _by_group((p for r in regions for p in zip(r.motions, r.sources)), arena.mix_groups)
        self.banks = _by_group(((r.bank, 0) for r in regions if r.bank), arena.mix_groups)
        self.initial = np.array([i for i, r in enumerate(regions) if r.bank], dtype=int)
        z, x = np.moveaxis(np.asarray([r.slots for r in regions]), -1, 0)
        self.outputs = (arena.message_indices(z, self.k), arena.g_eta_indices(x, self.d),
                        arena.g_lam_indices(x, self.d))
        self.z, self.x = _incoming(regions, 0), _incoming(regions, 1)

    def build(self, messages, eta, lam, obs, mask, params):
        a, n, h, k, d = self.arena, self.n, self.h, self.k, self.d
        dtype = eta.dtype
        z = np.where(self.z >= 0, self.z, self.z.max(initial=0))
        logs = messages[a.message_indices(z, k)]
        logs = jnp.where(log_support(logs), logs, -jnp.inf)
        log_z = jnp.where((self.z >= 0)[..., None], logs, 0.).sum(-2)
        # Never index a shorter slot in a padding lane.
        x = np.where(self.x >= 0, self.x, self.x.max(initial=0))
        valid = self.x >= 0
        linear = jnp.where(valid[..., None], eta[a.g_eta_indices(x, d)], 0.).sum(-2)
        precision = jnp.where(valid[..., None, None], lam[a.g_lam_indices(x, d)], 0.).sum(-3)
        cavity = sep.Natural(log_z, linear[..., None, :], precision[..., None, :, :])
        sites = sep.Natural(log_z, jnp.broadcast_to(cavity.linear, (*log_z.shape, d)),
                            jnp.broadcast_to(cavity.precision, (*log_z.shape, d, d)))
        bank = jax.tree.map(lambda x: jnp.zeros_like(x[:, 0]), sites)
        ok = jnp.ones(n, bool)
        for group, _, pos, rows in self.banks:
            ids = self.initial[pos]
            w, mean = (params[group.name + ":" + r][rows] for r in ("W", "m"))
            _, volume, proper = sep._inverse(w, jnp.isfinite(log_z[ids, 0]))
            b = sep._mv(w, mean)
            c = .5 * (volume - d * jnp.log(2 * jnp.pi) - sep._dot(b, mean))
            bank = jax.tree.map(lambda x, y: x.at[ids].set(y), bank, sep.Natural(c, b, w))
            ok = ok.at[ids].set(proper.all(-1))
        sites = jax.tree.map(lambda x, y: x.at[:, 0].add(y), sites, bank)
        weights = jnp.zeros((n * h, k, k - 1, d), dtype)
        offsets = jnp.zeros((n * h, k, k - 1), dtype)
        for g, _, pos, rows in self.gates:
            w, b = recurrence_parameters(g, params)
            weights = weights.at[pos].set(w[rows])
            offsets = offsets.at[pos].set(b[rows])
        matrix = jnp.zeros((n * h, k, d, d), dtype)
        bias = jnp.zeros((n * h, k, d), dtype)
        noise = jnp.zeros_like(matrix)
        supplied = jnp.ones(n * h, bool)
        for g, role, pos, rows in self.channels:
            f, b, p = (params[g.name + ":" + key][rows] for key in ("A", "b", "W"))
            starts = np.cumsum((0, *g.dims[1:]))
            for i, control in enumerate(g.observed_roles):
                points = np.asarray(g.obs_rows)[rows]
                if points.ndim == 2:
                    points = points[:, i]
                u = obs[a.g_obs_indices(points, g.dims[control])]
                b = b + sep._mv(f[..., starts[control-1]:starts[control]], u[:, None, :])
                supplied = supplied.at[pos].set(supplied[pos] & (mask[points] != 0))
            matrix = matrix.at[pos].set(f[..., starts[role-1]:starts[role]])
            bias = bias.at[pos].set(b)
            noise = noise.at[pos].set(p)

        def path(x):
            return x.reshape(n, h, *x.shape[1:])

        covariance, _, proper = sep._inverse(path(noise), jnp.isfinite(log_z[:, 1:]))
        ok &= supplied.reshape(n, h).all(-1) & proper.all((-1, -2))
        chain = ec.HybridChain(sites, path(matrix), path(bias), covariance,
                               jnp.zeros((n, h, k, k), dtype), ec.Gate(path(weights), path(offsets)))
        return chain, cavity, bank, ok

    def evaluate(self, *args):
        chain, cavity, bank, ok = self.build(*args)
        # A synchronous update can carry evidence by only one link.
        # Allow a traversal per significant digit on long latent chains.
        budget = max(256, self.h * np.finfo(chain.bias.dtype).precision)
        solution = jax.vmap(lambda c: ec.solve(c, max_iterations=budget))(chain)
        return solution, cavity, bank, ok

    def update(self, args, old, new, damp):
        solution, cavity, _, ok = self.evaluate(*args)
        q = solution.evaluation.separators
        active = jnp.isfinite(q.log_mass)
        score = jnp.where(active, q.log_mass - sep._face(active, cavity.constant), -jnp.inf)
        logs = sep._log_weights(score, -1)[0]
        logs = jnp.where(active & (solution.status != 3)[:, None, None], logs, NEG)
        marginal = sep.collapse(*q)
        projected, proper = jax.vmap(sep.canonical)(marginal)
        # Project the full tilt first. The quotient can be signed or vacuous.
        proposals = logs, projected.linear - cavity.linear[..., 0, :], projected.precision - cavity.precision[..., 0, :, :]
        updated = []
        for i, (idx, value) in enumerate(zip(self.outputs, proposals)):
            previous = old[i][idx]
            mixed = (damp_messages(previous, value, damp) if not i
                     else damp * previous + (1 - damp) * value)
            updated.append(new[i].at[idx].set(mixed))
        empty = solution.status == 3
        status = jnp.where(ok & proper, solution.status, 2)
        return updated, jnp.where(empty & ok, 0, status).max(), solution.evaluation.residual.max()

    def energy(self, args, report):
        solution, _, bank, ok = self.evaluate(*args)
        terms = solution.evaluation.terms
        source = jax.tree.map(lambda x: x[:, 0], solution.evaluation.separators)
        initial = -ec._expectation(source, bank)
        # The exterior owns the incoming potentials. Identity adapter entropy
        # cancels the extra hybrid incidence, leaving ordinary +H at the cut.
        subtotal = (terms.gate + terms.dynamics + terms.region_entropy).sum(1)
        values = jnp.where(ok & (solution.status == 0), subtotal + terms.separator.sum(1) + initial, jnp.inf)
        if report is not None:
            def add(kind, names, amount, direction=""):
                report[len(report), kind, tuple(names), direction] = amount.ravel(), {}
            gates = tuple(g for r in self.regions for g in r.gates)
            add("recurrence", gates, terms.gate, "reported_bfe_upper_bounds_local")
            add("region_negative_entropy", gates, terms.region_entropy)
            add("affine_dynamics", (m for r in self.regions for m in r.motions), terms.dynamics)
            if self.h > 1:
                add("separator_entropy", (g for r in self.regions for g in r.gates[1:]), terms.separator)
            if self.banks:
                add("hybrid_site", (r.bank for r in self.regions if r.bank), initial[self.initial])
        return values.sum()


class HybridProgram:
    """One lowering for scheduled islands and flooding, including member batching."""

    def __init__(self, arena):
        self.arena = arena
        self.transitions = {f for r in arena.hybrid_regions for f in r.gates + r.motions}
        self.exterior, self.restrict = _exterior(arena)
        groups = defaultdict(list)
        by_name = {f: g for g in arena.recurrence_groups for f in g.members}
        for r in arena.hybrid_regions:
            g = by_name[r.gates[0]]
            groups[len(r.gates), g.cards[0], g.dim].append(r)
        self.batches = tuple(_Batch(arena, members, shape) for shape, members in groups.items())

    def credit(self, ports):
        """Trace observations to past transitions, never forward into predicted slices."""
        edges = defaultdict(list)
        for e, ends in self.arena.endpoints.items():
            for factor, _ in ends:
                edges[factor].append(e)
        visited, eligible = set(), set()
        pending = [self.arena.ports[key].variable for key in ports]
        while pending:
            for factor, role in self.arena.endpoints[pending.pop()]:
                if factor in visited:
                    continue
                if factor in self.transitions:
                    if role != "out":
                        continue
                    eligible.add(factor)
                visited.add(factor)
                pending.extend(edges[factor])
        return eligible

    def active(self, params):
        """The custom sweep indexes active groups, even over capacity-sized banks."""
        if isinstance(params, ClampedParameters):
            return replace(params, params=self.active(params.params))
        rows = parameter_layout(self.arena)
        if rows and not isinstance(params, ReservedParameters):
            return ReservedParameters(params, rows)
        return params

    def sweep(self, arena, skip_scheduled):
        from cffg.vm.execution.failures import FailureIndex

        ordinary = make_sweep(self.exterior, skip_scheduled, failures=FailureIndex(arena))

        def step(m, e, l, obs, mask, f, ef_obs, ef_mask, params, damp=0., harden=True):
            params = self.active(params)
            *new, ef, residual, status, failure = ordinary(
                m, e, l, obs, mask, f, ef_obs, ef_mask, self.restrict(params), damp, harden)
            args = *new, obs, mask, params
            for batch in self.batches:
                new, code, error = batch.update(args, (m, e, l), new, damp)
                status = jnp.maximum(status, code)
                residual = jnp.maximum(residual, error)
            return project_messages(params, new[0]), *new[1:], ef, residual, status, failure
        return step

    def ledger(self, detailed=False):
        exterior = make_belief_energy(self.exterior, detailed=detailed)

        def energy(m, e, l, obs, mask, f, ef_obs, ef_mask, params):
            params = self.active(params)
            base = exterior(m, e, l, obs, mask, f, ef_obs, ef_mask, self.restrict(params))
            total, report = base if detailed else (base, None)
            for batch in self.batches:
                total += batch.energy((m, e, l, obs, mask, params), report)
            return (total, report) if detailed else total
        return energy

    @cached_property
    def predictions(self):
        from cffg.kernels.mixg import MixturePredictive

        @jax.jit
        def read(state):
            args = state.messages, state.g_eta, state.g_lam, state.g_obs, state.g_mask, state.params
            rows = []
            for batch in self.batches:
                chain, cavity, bank, ok = batch.build(*args)
                q, valid = jax.vmap(ec.predict)(chain)
                q = jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]), q)
                valid = (valid & ok[:, None]).ravel()
                if batch.banks:
                    ids = batch.initial
                    prior = bank._replace(constant=bank.constant + cavity.constant[:, 0])
                    source = jax.vmap(sep.normalize)(jax.tree.map(lambda x: x[ids], prior))
                    q = jax.tree.map(lambda x, y: jnp.concatenate((x, y)), q, source.belief)
                    valid = jnp.concatenate((valid, source.proper & ok[ids]))
                marginal = sep.collapse(*q)
                logs = jnp.where(jnp.isfinite(q.log_mass), q.log_mass, NEG)
                rows.append((logs, MixturePredictive(q.probability, q.mean, q.covariance,
                                                     marginal.mean, marginal.covariance, valid)))
            return rows
        return read

    @cached_property
    def evaluate(self):
        def statistics(answer):
            solution, _, _, ok = answer
            pair = solution.evaluation.regions
            return (ok & (solution.status == 0), solution.evaluation.separators, pair,
                    jax.vmap(ec.stick_moments)(pair), ec._pg_mean(jnp.sqrt(solution.point.xi)))

        @jax.jit
        def read(state):
            args = (state.messages, state.g_eta, state.g_lam, state.g_obs, state.g_mask, state.params)
            return tuple(statistics(batch.evaluate(*args)) for batch in self.batches)
        return read
