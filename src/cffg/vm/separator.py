"""Budgeted exact conditioning and explicitly requested temporal EC separators."""

from collections import defaultdict
from dataclasses import dataclass, field, replace
from math import fsum, prod
from numbers import Integral
from types import MappingProxyType
from typing import Mapping

import jax
import jax.numpy as jnp
import numpy as np

from cffg.compiler.compiled import Arena, GaussGroupPlan, GaussianTapRole, MixGroupPlan
from cffg.kernels.hybrid_chain import HybridChain, Solution, solve
from cffg.kernels.registry import BUILTIN_KERNELS
from cffg.vm import tree_map
from cffg.vm.exact_strategy import structural_tolerance
from cffg.vm.execution.support import host_log_support
from cffg.vm.junction import Junction
from cffg.vm.ledger import constraint_satisfied
from cffg.vm.readouts import energy
from cffg.vm.runtime_types import FailureDiagnostic, InferenceError, RunStatus, _replace
from cffg.vm.ticks import factor_components


@dataclass(frozen=True)
class SeparatorBudget:
    """Explicit independent limits for applications with a memory or work quota."""

    local_solves: int
    table_work: int
    peak_bytes: int


@dataclass(frozen=True)
class SeparatorCost:
    """Structural upper bounds. Bytes count numeric tables and readouts, not XLA."""

    axes: tuple[tuple[str, ...], ...] = ()
    cardinalities: tuple[int, ...] = ()
    local_solves: int = 0
    table_work: int = 0
    peak_bytes: int = 0
    max_clique: int = 0
    peak_cells: int = 0
    bottleneck: str = ""

    @property
    def flat_assignments(self):
        return prod(self.cardinalities)

    def refusal(self):
        return (f"budget exceeded for {self.local_solves} local solves, "
                f"{self.table_work} table visits, {self.peak_bytes} bytes, {self.bottleneck}")

    def exceeds(self, budget):
        if isinstance(budget, SeparatorBudget):
            limits = budget.local_solves, budget.table_work, budget.peak_bytes
            counts = self.local_solves, self.table_work, self.peak_bytes
        else:
            limits = (budget,)
            counts = (max(self.local_solves, self.peak_cells),)
        if any(isinstance(v, bool) or not isinstance(v, Integral) or v < 0 for v in limits):
            raise ValueError("budget limits must be nonnegative integers")
        return self.peak_bytes > np.iinfo(np.intp).max or any(
            n > int(limit) for n, limit in zip(counts, limits, strict=True)
        )


@dataclass(frozen=True)
class ConditionalGaussian:
    log_evidence: float
    relative_residual: float
    marginals: Mapping[str, tuple[np.ndarray, np.ndarray]]
    node_stats: Mapping[str, Mapping[str, np.ndarray]]
    ledger: energy.FreeEnergyBreakdown


@dataclass(frozen=True)
class ConditionalTable:
    """Only globally supported rows exist, indexed by labels in variables order."""

    variables: tuple[str, ...]
    rows: Mapping[tuple[int, ...], ConditionalGaussian]
    log_weights: np.ndarray


@dataclass(frozen=True)
class JointResult:
    """Requested discrete axes in caller order, followed by Gaussian block axes.

    mean and covariance condition on each discrete cell. Unsupported cells
    have zero probability and undefined (NaN) moments.
    """

    status: RunStatus
    cost: SeparatorCost
    reason: str
    log_weights: np.ndarray | None = None
    mean: np.ndarray | None = None
    covariance: np.ndarray | None = None

    @property
    def probabilities(self):
        return None if self.log_weights is None else np.exp(self.log_weights)


@dataclass(frozen=True)
class SeparatorResult:
    status: RunStatus
    cost: SeparatorCost
    reason: str
    discrete_marginals: Mapping[str, np.ndarray] = field(default_factory=dict)
    gaussian_marginals: Mapping[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    conditional_stats: tuple[ConditionalTable, ...] = ()
    ledger: energy.FreeEnergyBreakdown | None = None
    _plan: "SeparatorPlan | None" = field(default=None, repr=False)
    _tables: tuple = field(default=(), repr=False)
    discrete_log_marginals: Mapping[str, np.ndarray] = field(default_factory=dict)

    @property
    def free_energy(self):
        return None if self.ledger is None else self.ledger.total

    def joint_query(self, variables, *, budget):
        """Recalibrate requested scopes without repeating any Gaussian solves."""
        if self.status is not RunStatus.CONVERGED:
            raise ValueError("joint query requires a converged posterior")
        return self._plan.query(self, tuple(variables), budget)


def _classes(edges, groups):
    by_slot = {slot: name for name, e in edges.items() for slot in (e.slot0, e.slot1)}
    junctions = {name: tuple((by_slot[int(s)], role) for s, role in zip(row, g.roles, strict=True))
                 for g in groups if g.type == "equality"
                 for name, row in zip(g.members, g.scatter, strict=True)}
    _, roots = factor_components(junctions)
    classes = defaultdict(list)
    for name in sorted(edges):
        classes[roots.get(name, name)].append(name)
    return tuple(map(tuple, classes.values()))


_CONDITIONAL_TYPES = {
    "gaussian_mixture": ("gaussian", ("out",)),
    "gaussian_mixture_linear": ("gaussian_linear", ("out", "in")),
    "gaussian_switched_affine": ("gaussian_affine", ("out",)),
}


def _ordinary(arena):
    if (arena is None or arena.semiring != "sum" or arena.ef_groups or arena.prec_groups or arena.recurrence_groups
            or arena.dirichlet_groups or arena.gfe_groups or arena.gfe_tm_groups or arena.hybrid_gfe_groups
            or len(arena.delta_pairs) or any(g.mode != "bp" for g in arena.groups)):
        return False
    for group in arena.gauss_groups:
        if group.type == "equality":
            continue
        if not any(group.kernel is BUILTIN_KERNELS[k]
                   for k in ("gaussian", "gaussian_linear", "gaussian_affine")):
            return False
    return all(g.type in _CONDITIONAL_TYPES for g in arena.mix_groups)


def _as_gaussian(mix):
    kind, roles = _CONDITIONAL_TYPES[mix.type]
    if kind == "gaussian_affine":
        roles += tuple(f"x{i}" for i in range(len(mix.dims) - 1))
    keys = ("m", "W") if kind == "gaussian" else ("A", "b", "W")
    paths = tuple((key, f"{mix.name}:{key}") for key in keys)
    return GaussGroupPlan(
        mix.name, kind, roles, mix.dims, mix.members,
        mix.g_gather, mix.g_scatter, obs_rows=mix.obs_rows,
        kernel=BUILTIN_KERNELS[kind], parameter_paths=paths,
        observed_role=mix.observed_role,
    )


@dataclass(frozen=True)
class _Component:
    factors: tuple[str, ...]
    edges: tuple[str, ...]
    scope: tuple[int, ...]


def _components(arena, slots):
    endpoints = {k: arena.endpoints[k] for k, e in arena.edges.items() if e.dim}
    cycle, roots = factor_components(endpoints)
    selectors = {n: slots[int(slot)] for g in arena.mix_groups
                 for n, slot in zip(g.members, g.s_scatter, strict=True)}
    nodes, edges = defaultdict(list), defaultdict(list)
    for name, root in roots.items():
        nodes[root].append(name)
    for edge, ends in endpoints.items():
        edges[roots[ends[0][0]]].append(edge)
    parts = [_Component(tuple(sorted(names)), tuple(sorted(edges[r])),
                        tuple(sorted({selectors[f] for f in names if f in selectors})))
             for r, names in nodes.items()]
    return cycle, tuple(sorted(parts, key=lambda p: p.edges))


def _discrete(arena, state, axes, tree):
    """Share live DATA, clamp and exact log-zero semantics with tree MAP."""
    slots, nodes = tree_map.discrete_graph(arena, state)
    allowed = tree_map.allowed_labels(arena, state, slots, nodes)
    for edge, values in allowed.items():
        yield None, (axes[edge],), np.where(values, 0., -np.inf)
    plans = {g.members[0]: g for g in arena.constraint_groups}
    for node in nodes:
        if node.kind == "equality":
            continue
        roles = tuple(axes[n] for n in node.edges)
        scope = tuple(sorted(set(roles)))
        shape = tuple(tree.cards[i] for i in scope)
        if node.kind == "dense":
            # Advanced indexing selects the diagonal when a wire returns to
            # the same factor via an equality tree.
            grid = np.ogrid[tuple(slice(n) for n in shape)]
            potential = node.payload[tuple(grid[scope.index(v)] for v in roles)]
            values = np.where(host_log_support(potential), potential.astype(float), -np.inf)
        else:
            positions = tuple(scope.index(v) for v in roles)
            plan = plans[node.name]
            values = np.full(shape, -np.inf)
            if node.kind == "table":
                # Project only consistent tuples when two roles share a class.
                table = np.asarray(node.payload.table)
                reduced = table[:, [roles.index(i) for i in scope]]
                valid = (reduced[:, positions] == table).all(-1)
                valid &= ((reduced >= 0) & (reduced < shape)).all(-1)
                values[tuple(reduced[valid].T)] = 0.
            else:
                for row in np.ndindex(shape):
                    if constraint_satisfied(plan, [row[i] for i in positions], node.payload):
                        values[row] = 0.
        yield node.name, scope, values


def _group_rows(g, indices):
    taps = tuple(replace(t, rows=t.rows[indices], indices=t.indices[indices]) for t in g.taps)
    return replace(g, gather=g.gather[indices], scatter=g.scatter[indices], taps=taps,
                   members=tuple(g.members[i] for i in indices),
                   obs_rows=None if g.obs_rows is None else g.obs_rows[indices])


def _forest(arena, groups, active):
    """Share slot addresses with the source model but visit only active components."""
    edges = {k: arena.edges[k] for p in active for k in p.edges}
    slots, rows = 2 * sum(bool(e.dim) for e in arena.edges.values()), len(arena.gauss_data)
    taps = dict(arena.gaussian_taps)
    taps.update({arena.ports[p].variable: r for p, (r, _) in arena.gauss_data.items()})
    interior = defaultdict(list)
    for e in edges.values():
        if e.interior:
            interior[e.dim].append((e.slot0, e.slot1))
    prepared = []
    for group in groups:
        if group.obs_rows is not None and group.kernel is not BUILTIN_KERNELS["gaussian_affine"]:
            tap = GaussianTapRole(0, group.obs_rows, arena.g_obs_indices(group.obs_rows, group.dims[0]))
            group = replace(group, type="gaussian_linear" if len(group.dims) == 2 else "gaussian",
                            observed_role=None, obs_rows=None, taps=(*group.taps, tap))
        prepared.append(group)
    return Arena(
        arena.template_name, 0, np.zeros(1, dtype=np.int64), edges, (), {},
        n_gslots=slots, g_eta_starts=arena.g_eta_starts[:slots + 1],
        g_lam_starts=arena.g_lam_starts[:slots + 1], gauss_groups=tuple(prepared),
        gauss_data={p: v for p, v in arena.gauss_data.items() if arena.ports[p].variable in edges},
        n_obs_rows=rows, g_obs_starts=arena.g_obs_starts[:rows + 1],
        gauss_interior=tuple((d, np.asarray(pairs)) for d, pairs in interior.items()),
        gaussian_taps={k: v for k, v in taps.items() if k in edges},
        endpoints={k: arena.endpoints[k] for k in edges},
        ports={p: v for p, v in arena.ports.items() if v.variable in edges},
    )


class _Batch:
    """One Gaussian schedule for components with the same number of supported rows."""

    def __init__(self, arena, parts, axes):
        from cffg.vm.engine import Engine

        self.owner = {f: p for p in parts for f in p.factors}
        self.edges = {e: p for p in parts for e in p.edges}
        self.slices = []
        for g in (*arena.gauss_groups, *arena.mix_groups):
            take = np.array([i for i, f in enumerate(g.members) if f in self.owner])
            if not take.size:
                continue
            mixture = isinstance(g, MixGroupPlan)
            labels = tuple(axes[int(s)] for s in g.s_scatter[take]) if mixture else ()
            group = _group_rows(_as_gaussian(g) if mixture else g, take)
            self.slices.append((group, take, labels))
        self.engine = Engine(_forest(arena, [g for g, _, _ in self.slices], parts), schedule="two_pass")
        self.run = jax.vmap(self.engine._exact_unit, in_axes=(None,) * 8 + (0,))

    def solve(self, state, count, assignments, tables):
        params, engine = {}, self.engine
        for group, take, axes in self.slices:
            if axes:
                columns = []
                for name, axis in zip(group.members, axes, strict=True):
                    p = self.owner[name]
                    columns.append(assignments[p][:, p.scope.index(axis)])
                select = np.stack(columns, axis=1)
            for _, key in group.parameter_paths:
                x = state.params[key]
                params[key] = (x[take, select] if axes
                               else jnp.broadcast_to(x[take], (count, len(take), *x.shape[1:])))
        blank = engine.init_state()
        obs = state.g_obs[:blank.g_obs.size]
        mask = state.g_mask[:blank.g_mask.size]
        _, eta, lam, _, delta, rel, fe, pre, post, *_ = self.run(
            blank.messages, blank.g_eta, blank.g_lam, obs, mask, blank.ef_eta,
            blank.ef_obs, blank.ef_mask, params,
        )
        finite = all(np.isfinite(v).all() for v in (eta, lam, delta, rel, fe, obs, mask))
        if not finite or np.any(pre) or np.any(post):
            raise FloatingPointError("improper or non-finite Gaussian conditional")
        if np.any(np.asarray(rel) > structural_tolerance(eta.dtype)):
            raise FloatingPointError("uncertified two-pass residual")
        for i in range(count):
            row = _replace(blank, g_obs=obs, g_mask=mask, params={k: v[i] for k, v in params.items()},
                           g_eta=eta[i], g_lam=lam[i])
            ledger = engine.fe_breakdown(row)
            marginals = engine.gaussian_marginals(row)
            stats = engine.gaussian_node_stats(row, centered=True)
            if (not np.isfinite(ledger.total) or not all(np.isfinite(e.total) for e in ledger.entries)
                    or not all(s["proper"] for s in stats.values())
                    or not all(np.isfinite(v).all() for v in jax.tree.leaves((marginals, stats)))):
                raise FloatingPointError("improper conditional moments")
            owners = defaultdict(list)
            for e in ledger.entries:
                index = self.edges if e.owner_kind == "edge_entropy" else self.owner
                owners[index[e.owner_name]].append(e)
            for part, entries in owners.items():
                local = energy.FreeEnergyBreakdown(fsum(x.total for x in entries), tuple(entries))
                tables[part][tuple(assignments[part][i])] = ConditionalGaussian(
                    -local.total, float(rel[i]), {k: marginals[k] for k in part.edges},
                    {k: stats[k] for k in part.factors if k in stats}, local,
                )


def _entry(kind, name, total):
    return energy.EnergyEntry(kind, name, total, MappingProxyType({}))


def _expected(log_p, values):
    weights = np.exp(log_p)
    active = weights > 0
    return fsum(weights[active] * values[active])


def _combine(weighted):
    rows = [(w, np.asarray(m, dtype=float), c) for w, (m, c) in weighted if w]
    # A common observed point must retain exactly zero variance even if the
    # rounded weights sum to one only within floating-point accuracy.
    base = max(rows, key=lambda row: row[0])[1]
    total = fsum(w for w, _, _ in rows)
    mean = base + sum(w * (m - base) for w, m, _ in rows) / total
    cov = sum(w * (c + np.outer(m - mean, m - mean)) for w, m, c in rows) / total
    if not np.isfinite(mean).all() or not np.isfinite(cov).all():
        raise FloatingPointError("non-finite posterior moments")
    return mean, cov


def _summarize(plan, tables, rows):
    tree = plan.tree
    inputs = tuple((s, v) for _, s, v in tables)
    beliefs, log_z = tree.calibrate(inputs)

    def marginal(scope):
        return tree.marginal(beliefs, scope)

    discrete, log_masses = {}, {}
    # Equality is already enforced by the class coordinates. Preserve one
    # zero-cost owner per eliminated indicator for signed ledger consumers.
    entries = [_entry("factor", n, 0.) for g in plan.arena.groups if g.type == "equality"
               for n in g.members]
    for i, names in enumerate(plan.cost.axes):
        logs = marginal((i,))
        log_masses.update(dict.fromkeys(names, logs))
        discrete.update(dict.fromkeys(names, np.exp(logs)))
    for axis, i in tree.rank.items():
        sep = tree.separators[i]
        name = plan.cost.axes[axis][0]
        b = beliefs[i]
        entries.append(_entry("negative_entropy", name, _expected(b, b)))
        if sep:
            s = marginal(sep)
            entries.append(_entry("separator_entropy", name, -_expected(s, s)))
    for name, scope, values in tables:
        if name is not None:
            entries.append(_entry("factor", name, -_expected(marginal(scope), values)))

    stats, moments = [], {}
    for part, local in rows.items():
        logs = marginal(part.scope)
        variables = tuple(plan.cost.axes[i][0] for i in part.scope)
        stats.append(ConditionalTable(variables, local, logs))
        active = [(np.exp(logs[k]), v) for k, v in local.items()]
        for edge in part.edges:
            moments[edge] = _combine((w, row.marginals[edge]) for w, row in active)
        owners = defaultdict(list)
        for w, row in active:
            for e in row.ledger.entries:
                owners[e.owner_kind, e.owner_name].append(w * e.total)
        entries.extend(_entry(*key, fsum(vals)) for key, vals in owners.items())
    ledger = energy.FreeEnergyBreakdown(-log_z, tuple(entries))
    if not np.isfinite(log_z) or not all(np.isfinite(e.total) for e in entries):
        raise FloatingPointError("non-finite partition or signed entry")
    return SeparatorResult(RunStatus.CONVERGED, plan.cost, "exact conditional forests", discrete,
                           moments, tuple(stats), ledger, plan, inputs, log_masses)


def _blocks(arena):
    """Locate each Gaussian edge within its factor's centered joint statistics."""
    slots = {edge.slot0: k for k, edge in arena.edges.items() if edge.dim}
    slots.update({edge.slot1: k for k, edge in arena.edges.items() if edge.dim})
    blocks = {}
    for g in (*arena.gauss_groups, *map(_as_gaussian, arena.mix_groups)):
        ends = np.cumsum((0, *g.dims))
        for name, row in zip(g.members, g.scatter, strict=True):
            blocks[name] = ({slots[int(s)]: slice(ends[i], ends[i+1]) for i, s in enumerate(row)},
                            sum(g.dims))
    return blocks


def _cross(plan, row, left, targets):
    """Walk the unique path. An observed point breaks dependence exactly."""
    todo = [(left, None, row.marginals[left][1])]
    while todo and targets:
        edge, parent, cross = todo.pop()
        if edge in targets:
            targets.remove(edge)
            yield edge, cross
        for name, _ in plan.arena.endpoints[edge]:
            if name == parent:
                continue
            blocks, _ = plan.blocks[name]
            if len(blocks) == 1:
                continue
            if name not in row.node_stats:  # equality wires
                todo.extend((n, name, cross) for n in blocks if n != edge)
                continue
            stats = row.node_stats[name]
            yx = stats["cov_yx"]
            joint = np.block([[stats["cov_yy"], yx], [yx.T, stats["cov_xx"]]])
            v = row.marginals[edge][1]
            for other in blocks:
                if other != edge:
                    link = joint[blocks[edge], blocks[other]]
                    block = cross @ np.linalg.solve(v, link) if v.any() else np.zeros((len(cross), link.shape[1]))
                    todo.append((other, name, block))


def _joint(plan, edges, rows):
    means = [rows[plan.by_edge[n]].marginals[n][0] for n in edges]
    mu = np.concatenate(means)
    cov = np.zeros((mu.size, mu.size))
    ends = np.cumsum([0, *map(len, means)])
    axes = {n: slice(ends[i], ends[i+1]) for i, n in enumerate(edges)}
    for i, name in enumerate(edges):
        part = plan.by_edge[name]
        targets = {n for n in edges[i:] if plan.by_edge[n] == part}
        for other, cross in _cross(plan, rows[part], name, targets):
            cov[axes[name], axes[other]] = cross
            cov[axes[other], axes[name]] = cross.T
    return mu, cov


class SeparatorPlan:
    def __init__(self, ledger):
        self.arena = None if ledger is None else ledger.arena
        self.cost = SeparatorCost()
        if not _ordinary(self.arena):
            self.refusal = "requires ordinary sum-product factors without recurrence or substitution"
            return
        a = self.arena
        edges = {k: e for k, e in a.edges.items() if not e.dim}
        self.discrete = replace(a, edges=edges, n_gslots=0)
        self.classes = _classes(edges, a.groups)
        self.cards = tuple(int(edges[names[0]].card) for names in self.classes)
        self.axes = {n: i for i, names in enumerate(self.classes) for n in names}
        self.slots = {s: self.axes[n] for n, e in edges.items() for s in (e.slot0, e.slot1)}
        cycle, self.parts = _components(a, self.slots)
        self.refusal = "two_pass requires acyclic Gaussian components" if cycle else ""
        self.batches = {}
        self.by_edge = {e: i for i, p in enumerate(self.parts) for e in p.edges}
        self.blocks = _blocks(a)
        dense = [row for g in a.groups if g.type != "equality" for row in g.scatter]
        dense.extend(g.scatter for g in a.constraint_groups)
        self.scopes = ([(axis,) for axis in self.axes.values()]
                       + [tuple(sorted({self.slots[int(s)] for s in row})) for row in dense]
                       + [p.scope for p in self.parts])
        self.tree = Junction(self.cards, self.scopes)
        self.cost = self._estimate(self.tree)

    def _estimate(self, tree, *, query=None):
        rows = 0
        cells = tree.size(tree.largest)
        storage = tree.storage
        names = tuple(self.classes[i][0] for i in tree.largest)
        why = f"clique {names} ({cells} cells)"
        if query is None:
            # Normalized probabilities and logs per equality class. The
            # latter preserve finite tails across exact boundary carries.
            storage += 2 * sum(self.cards)
            max_rows = 0
            slots = sum(e.dim + e.dim**2 for e in self.arena.edges.values() if e.dim)
            for p in self.parts:
                size = tree.size(p.scope)
                rows += size
                # Count each edge moment and signed owner, each node's centered
                # joint, parameter block, status and ledger, plus row labels.
                edge_dims = (self.arena.edges[e].dim for e in p.edges)
                joint_dims = (self.blocks[f][1] for f in p.factors)
                moments = sum(d + d*d + 1 for d in edge_dims)
                nodes = sum(2 * (d + d*d) + 4 for d in joint_dims)
                storage += size * (len(p.scope) + moments + nodes + 4) + moments
                if size >= cells and size > max_rows:
                    why = f"continuous component {p.factors} ({size} rows), {why}"
                max_rows = max(max_rows, size)
            # Each batch shares original addresses in both slot directions.
            # Include the blank state and the largest simultaneous solve.
            storage += 2 * (1 + max_rows) * slots
            work = 2 * tree.work
        else:
            output, dim = query
            if output > cells:
                why, cells = f"joint output ({output} cells)", output
            storage += output * (1 + dim + dim**2) + tree.size(tree.largest) * (2 + dim + dim**2)
            work = tree.work + output
        return SeparatorCost(self.classes, self.cards, rows, work, 8 * storage,
                             max(map(len, tree.bags)), cells, why)

    def _conditionals(self, state, support):
        assignments, batches = {}, defaultdict(list)
        for part in self.parts:
            mask = self.tree.marginal(support, part.scope)
            labels = np.argwhere(mask)
            assignments[part] = labels
            batches[len(labels)].append(part)
        rows = {p: {} for p in self.parts}
        # Cache one partition only. Different observations can exclude
        # arbitrary subsets and must not grow a history of compiled forests.
        current = {}
        for count, parts in batches.items():
            key = tuple(parts)
            current[key] = self.batches.get(key) or _Batch(self.arena, key, self.slots)
            current[key].solve(state, count, assignments, rows)
        self.batches = current
        return rows

    def condition(self, state, budget):
        over = self.cost.exceeds(budget)
        if self.refusal:
            return SeparatorResult(RunStatus.UNSUPPORTED, self.cost, self.refusal)
        if over:
            return SeparatorResult(RunStatus.BUDGET_EXHAUSTED, self.cost, self.cost.refusal())
        try:
            with np.errstate(over="raise", invalid="raise", under="ignore"):
                tables = list(_discrete(self.discrete, state, self.axes, self.tree))
                support, _ = self.tree.calibrate(((s, v) for _, s, v in tables), support=True)
                if support is None:
                    return SeparatorResult(RunStatus.INFEASIBLE, self.cost, "empty support",
                                           ledger=energy.empty_support(variational=False))
                rows = self._conditionals(state, support)
                del support
                for part, local in rows.items():
                    values = np.full(tuple(self.cards[v] for v in part.scope), -np.inf)
                    for index, solution in local.items():
                        values[index] = solution.log_evidence
                    tables.append((None, part.scope, values))
                return _summarize(self, tables, rows)
        except (ArithmeticError, np.linalg.LinAlgError) as exc:
            return SeparatorResult(RunStatus.DIVERGED, self.cost, str(exc))

    def query(self, result, names, budget):
        if not names or len(set(names)) != len(names) or any(n not in self.arena.edges for n in names):
            raise ValueError("supply distinct model variables for a joint query")
        dims = [n for n in names if n in self.by_edge]
        discrete = [self.axes[n] for n in names if n in self.axes]
        shape = tuple(self.cards[i] for i in discrete)
        d = sum(self.arena.edges[n].dim for n in dims)
        selected = {self.by_edge[n] for n in dims}
        scope = tuple(sorted(set(discrete).union(*(self.parts[j].scope for j in selected))))
        tree = Junction(self.cards, [*self.scopes, scope])
        cost = self._estimate(tree, query=(prod(shape), d))
        if cost.exceeds(budget):
            return JointResult(RunStatus.BUDGET_EXHAUSTED, cost, cost.refusal())
        try:
            with np.errstate(over="raise", invalid="raise", under="ignore"):
                beliefs, _ = tree.calibrate(result._tables)
                logs = tree.marginal(beliefs, scope)
                weights = np.full(shape, -np.inf)
                moments = defaultdict(list)
                for indices in np.ndindex(logs.shape):
                    if not np.isfinite(logs[indices]):
                        continue
                    labels = dict(zip(scope, indices, strict=True))
                    cell = tuple(labels[i] for i in discrete)
                    weights[cell] = np.logaddexp(weights[cell], logs[indices])
                    if d:
                        rows = {j: result.conditional_stats[j].rows[tuple(labels[i] for i in self.parts[j].scope)]
                                for j in selected}
                        moments[cell].append((logs[indices], _joint(self, dims, rows)))
                mean = cov = None
                if d:
                    mean = np.full((*shape, d), np.nan)
                    cov = np.full((*shape, d, d), np.nan)
                    for cell, terms in moments.items():
                        mean[cell], cov[cell] = _combine((np.exp(w - weights[cell]), v) for w, v in terms)
                return JointResult(RunStatus.CONVERGED, cost, "exact joint", weights, mean, cov)
        except (ArithmeticError, np.linalg.LinAlgError) as exc:
            return JointResult(RunStatus.DIVERGED, cost, str(exc))


@dataclass(frozen=True)
class HybridResult:
    """Only a consistent temporal solution receives a signed objective."""

    status: RunStatus
    iterations: int
    residual: float
    solution: Solution
    metadata: Mapping
    ledger: energy.FreeEnergyBreakdown | None = None
    failure: FailureDiagnostic | None = None

    def require_converged(self):
        if self.status is not RunStatus.CONVERGED:
            raise InferenceError(self)
        return self.solution


def _hybrid_energy(terms, recurrent):
    entries = []

    def add(kind, values, direction=None, *, start=0):
        for t, number in enumerate(values, start=start):
            entries.append(energy.EnergyEntry(kind, str(t), float(number), {}, direction))

    add("region_negative_entropy", terms.region_entropy)
    add("recurrence" if recurrent else "transition", terms.gate,
        "reported_bfe_upper_bounds_local" if recurrent else None)
    add("affine_dynamics", terms.dynamics)
    add("separator_entropy", terms.separator, start=1)
    add("hybrid_site", terms.site)
    return energy.FreeEnergyBreakdown(fsum(e.total for e in entries), tuple(entries))


_solve_hybrid = jax.jit(solve)


def solve_hybrid(chain: HybridChain, *, fixed_xi=None, max_iterations=256,
                 max_backtracks=24, tolerance=None) -> HybridResult:
    """Run the D12 component coordinate. The exact conditioner never calls this."""
    for n in (max_iterations, max_backtracks):
        if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
            raise ValueError("positive integer hybrid solver budgets required")
    chain.validate()
    solution = jax.device_get(_solve_hybrid(chain, fixed_xi=fixed_xi, max_iterations=max_iterations,
                                           max_backtracks=max_backtracks, tolerance=tolerance))
    result = solution.evaluation
    status = (RunStatus.CONVERGED, RunStatus.BUDGET_EXHAUSTED, RunStatus.DIVERGED,
              RunStatus.INFEASIBLE)[int(solution.status)]
    steps = int(solution.iterations)
    residual = float(result.residual) if steps else float("inf")
    recurrent = chain.gate is not None
    metadata = MappingProxyType(dict(
        objective="hybrid-regime-ec-v1", approximate=True, evidence_bound=None,
        jj_bound=recurrent, fitted_auxiliaries=recurrent and fixed_xi is None,
        history_projection=chain.bias.shape[0] > 1,
        incidence_residual=float(result.incidence) if steps else float("inf"),
        auxiliary_residual=float(result.auxiliary) if steps else float("inf"),
    ))
    if status is not RunStatus.CONVERGED:
        failure = FailureDiagnostic(status.value, None, "hybrid_separator", steps)
        return HybridResult(status, steps, residual, solution, metadata, failure=failure)
    return HybridResult(status, steps, residual, solution, metadata, _hybrid_energy(result.terms, recurrent))
