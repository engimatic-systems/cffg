"""Lower explicitly marked (regime, state) chains from grounded incidences."""

from collections import defaultdict

from cffg.compiler.compiled import HybridRegion
from cffg.core.ir import ConstraintKind, FACTOR_TYPES
from cffg.kernels.packing import CompileError


def _classes(t):
    parent = {edge: edge for edge in t.edges}

    def root(edge):
        while edge != parent[edge]:
            parent[edge] = parent[parent[edge]]
            edge = parent[edge]
        return edge

    for f in t.factors.values():
        if f.type == "equality":
            first, *rest = f.edges.values()
            for edge in rest:
                parent[root(edge)] = root(first)
    return {edge: root(edge) for edge in parent}


def hybrid_regions(t, data):
    selected = [c.target for c in t.constraints if c.kind == ConstraintKind.HYBRID]
    if not selected:
        return ()
    if len(set(selected)) != len(selected):
        raise CompileError(f"duplicate hybrid separator in {selected}")
    roots = _classes(t)
    axis = {(name, r): roots[e] for name, f in t.factors.items() for r, e in f.edges.items()}
    incidence, inputs = defaultdict(list), defaultdict(list)
    for (name, role), x in axis.items():
        kind = t.factors[name].type
        if kind != "equality":
            incidence[x].append((name, role))
            if kind in ("gaussian_mixture_linear", "gaussian_switched_affine") and role not in ("out", "selector"):
                inputs[axis[name, "selector"], x].append((name, role))
    observations = {roots[v.variable] for v in t.data_candidates if t.edges[v.variable].dim}
    channels = {name: g for g in data.mix_groups for name in g.members}
    links, ends, owned = {}, set(), set(selected)
    for name in sorted(selected):
        gate = t.factors[name]
        if not gate.resolved_recurrence_tree(t.variables).is_decision_list():
            raise CompileError(f"{name}: hybrid separator requires ordered logistic sticks")
        z, x, j = (axis[name, key] for key in ("in", "drive", "out"))
        options = inputs[j, x]
        if len(options) != 1:
            raise CompileError(f"{name}: expected one destination-selected affine sharing {x!r}, got {options}")
        motion, role = options[0]
        y = axis[motion, "out"]
        channel = channels.get(motion)
        if not channel or t.edges[x].dim != t.edges[y].dim or motion in owned:
            raise CompileError(f"{name}: incompatible or multiply owned dynamics {motion!r}")
        f = t.factors[motion]
        inputs_order = [r for r in FACTOR_TYPES[f.type].resolved_roles(f.edges) if r != "selector"]
        source = inputs_order.index(role)
        controls = set(range(1, len(inputs_order))) - {source}
        if x in observations or y in observations or controls != set(channel.observed_roles):
            raise CompileError(f"{motion}: keep state latent and bind every additional input through DATA")
        if (z, x) in links or (j, y) in ends:
            raise CompileError(f"{name}: branching hybrid association at {x!r} or {y!r}")
        links[z, x] = name, motion, source, (j, y)
        ends.add((j, y))
        owned.add(motion)

    # Every collapsed variable has one physical output per incident region.
    # Additional internal incidences are vacuous and own no edge entropy.
    paths, anchors = [], set()
    for start in sorted(links.keys() - ends):
        z, x = start
        bank = [f for f, r in incidence[x] if r == "out" and t.factors[f].type == "gaussian_mixture"
                and axis[f, "selector"] == z]
        if len(bank) > 1 or (bank and (bank[0] in owned or bank[0] not in channels)):
            raise CompileError(f"ambiguous joint source at {z!r}, {x!r}")
        owned.update(bank)
        mass = [f for f, r in incidence[z] if t.factors[f].type == "categorical"]
        nodes, steps = [start], []
        while nodes[-1] in links:
            name, motion, source, end = links.pop(nodes[-1])
            steps.append((name, motion, source))
            nodes.append(end)
        if any(len(set(column)) < len(nodes) for column in zip(*nodes)):
            raise CompileError(f"{steps[0][0]}: a hybrid chain revisits an ordinary boundary")
        gates, motions, sources = zip(*steps)
        ports = [((gates[0], "in"), (gates[0], "drive")),
                 *(((g, "out"), (m, "out")) for g, m in zip(gates, motions))]
        anchors.update(p for pair in ports for p in pair)
        paths.append((nodes, gates, motions, sources, ports, next(iter(bank), None),
                      mass[0] if len(mass) == 1 else None))
    if links:
        raise CompileError(f"cyclic hybrid chain at {next(iter(links.values()))[0]!r}")
    # Gaussian equality carries additive natural parameters. Gather its
    # exterior incidences directly so priors arrive on the first flood.
    gaussian = {key: tuple(t.slot_of[p] for p in members if p[0] not in owned or p in anchors)
                for key, members in incidence.items() if t.edges[key].dim}
    regions, bound = [], set()
    for nodes, gates, motions, sources, ports, bank, mass in paths:
        names = set(gates + motions) | ({bank} if bank else set())
        for z, x in nodes:
            split = {p[0] for p in incidence[z]} & {p[0] for p in incidence[x]} - names
            if split:
                raise CompileError(f"{gates[0]}: cannot split a joint association {sorted(split)} at {z}, {x}")
        slots = tuple(tuple(t.slot_of[p] for p in pair) for pair in ports)
        # A categorical point constraint can live on any equality sibling.
        # The opposing slot owns the entire extrinsic law at this incidence.
        cavities = tuple((t.opposite[port[0]], tuple(s for s in gaussian[x] if s != own[1]))
                         for (_, x), port, own in zip(nodes, ports, slots, strict=True))
        removed = tuple(e for f in sorted(names) for r, e in t.factors[f].edges.items()
                        if (f, r) not in anchors and t.edges[e].interior)
        for b in data.carries:
            if b.prior == bank:
                if roots[b.posterior] != nodes[-1][1] or not mass or mass in bound:
                    raise CompileError(f"{b.name}: joint carry needs a unique regime prior and the paired endpoint")
                bound.update((bank, mass))
        regions.append(HybridRegion(gates, motions, sources, slots, cavities, removed, bank, mass))
    for b in data.carries:
        if t.factors[b.prior].type == "gaussian_mixture" and b.prior not in bound:
            raise CompileError(f"{b.name}: no hybrid source for {b.prior!r}")
        if b.prior in bound and t.factors[b.prior].type != "gaussian_mixture":
            raise CompileError(f"{b.name}: cannot carry a hybrid prior twice")
    return tuple(regions)
