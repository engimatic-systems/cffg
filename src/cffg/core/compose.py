"""Template composition and unrolling.

Composition bonds ports: two dangling edges (degree 1 each) unify into one
fully-connected edge (degree 2), and both ports disappear. Everything else is
namespacing. Unrolling a temporal slice is repeated self-composition along
glue ports — there is no separate unrolling machinery to maintain.

Name scoping uses `/` (e.g. "t3/z_out"), which is reserved and rejected in
user-authored names elsewhere only by convention; compose enforces prefix
uniqueness instead.
"""

from __future__ import annotations

import dataclasses
from copy import deepcopy

from cffg.core import gaussian_agent
from cffg.core.ir import (
    EDGE_CONSTRAINTS,
    AgentSpec,
    BlobRef,
    ConstraintSpec,
    LearnableSpec,
    PortRole,
    PortSpec,
    Template,
    VariableSpec,
)
from cffg.core.learning_identity import check_scoped_name
from cffg.core.validate import validate

SCOPE_SEP = "/"


class ComposeError(ValueError):
    pass


def _scope_agent(spec, s):
    if spec is None:
        return None
    if not isinstance(spec, AgentSpec):
        return gaussian_agent.scoped(spec, s)
    return AgentSpec(
        action=s(spec.action),
        action_port=(
            s(spec.action_port)
            if spec.action_port is not None
            else None
        ),
        observation_port=(
            s(spec.observation_port)
            if spec.observation_port is not None
            else None
        ),
        beliefs=tuple(b.scoped(s) for b in spec.beliefs),
    )


def scoped(template: Template, prefix: str) -> Template:
    """A copy of `template` with every name under `prefix/`. Blob names are
    scoped too (their *paths* are not — two scopes may share a parameter file)."""
    if template.plates:
        check_scoped_name(prefix)
        validate(template)
    p = prefix + SCOPE_SEP

    def s(name: str) -> str:
        return p + name

    return Template(
        name=s(template.name),
        variables={s(v.name): dataclasses.replace(v, name=s(v.name)) for v in template.variables.values()},
        factors={
            s(f.name): dataclasses.replace(
                f, name=s(f.name),
                edges={r: s(v) for r, v in f.edges.items()},
                param_edges={r: s(v) for r, v in f.param_edges.items()},
                param_blobs={r: s(b) for r, b in f.param_blobs.items()},
            )
            for f in template.factors.values()
        },
        constraints=[dataclasses.replace(c, target=s(c.target)) for c in template.constraints],
        ports={s(pt.name): PortSpec(s(pt.name), s(pt.variable), pt.role) for pt in template.ports.values()},
        blobs={s(b.name): BlobRef(s(b.name), b.path, b.init) for b in template.blobs.values()},
        plates={
            s(name): dataclasses.replace(
                spec,
                fragment=deepcopy(spec.fragment),
                shared_scope=s(spec.shared_scope) if spec.shared_scope else prefix,
            )
            for name, spec in template.plates.items()
        },
        # Learnables scope with their blobs: two scoped copies learn separate
        # posteriors, matching the blob-name tying rule (cff-x0sv).
        learnables={
            s(ln.name): LearnableSpec(
                s(ln.name),
                ln.family,
                tuple(s(b) for b in ln.blobs),
                None if ln.sources is None else tuple(s(f) for f in ln.sources),
                ln.semantic_identity,
                ln.change_hazard,
            )
            for ln in template.learnables.values()
        },
        agent=_scope_agent(template.agent, s),
        carries={s(k): b.scoped(s) for k, b in template.carries.items()},
        clock=template.clock.scoped(s) if template.clock else None,
        schema_version=template.schema_version,
    )


def _check_union(a: Template, b: Template) -> bool:
    """Reject colliding declarations. Return whether generated names also need checking."""
    if a.plates or b.plates:
        from cffg.core.plates import _with_shared_owners

        for template in (a, b):
            if any(spec.fragment.plates for spec in template.plates.values()):
                validate(template)
        a, b = _with_shared_owners(a), _with_shared_owners(b)
    left, right = set(), set()
    for kind in ("variables", "factors", "ports", "blobs", "learnables", "plates", "carries"):
        a_names, b_names = getattr(a, kind).keys(), getattr(b, kind).keys()
        clash = a_names & b_names
        if clash:
            raise ComposeError(f"{kind} name clash: {sorted(clash)} (scope the operands)")
        if b.plates:
            left.update(a_names)
        if a.plates:
            right.update(b_names)
    return any(
        name.startswith(plate + SCOPE_SEP)
        for plates, names in ((a.plates, right), (b.plates, left))
        for plate in plates for name in names
    )


def merge(a: Template, b: Template, name: str) -> Template:
    """Disjoint union; caller is responsible for prior scoping."""
    overlap = _check_union(a, b)
    clock = a.clock or b.clock
    if a.clock is not None and b.clock is not None:
        try:
            clock = a.clock.merged(b.clock)
        except ValueError as exc:
            raise ComposeError(f"cannot merge clocks: {exc}") from exc
    if a.agent is not None and b.agent is not None:
        raise ComposeError(
            "cannot merge two AgentSpec declarations; compose one complete "
            "agent model with fragments that do not declare a runtime interface"
        )
    out = Template(
        name=name,
        variables={**a.variables, **b.variables},
        factors={**a.factors, **b.factors},
        constraints=[*a.constraints, *b.constraints],
        ports={**a.ports, **b.ports},
        blobs={**a.blobs, **b.blobs},
        plates={**a.plates, **b.plates},
        learnables={**a.learnables, **b.learnables},
        agent=a.agent if a.agent is not None else b.agent,
        clock=clock,
        carries={**a.carries, **b.carries},
    )
    if out.plates:
        validate(out)
    if overlap:
        # A chain can consume a name during grounding, hiding a collision
        # from a comparison of the two finished operands alone.
        from cffg.core.plates import expand_plates

        expand_plates(out)
    return out


def rebind_variable(t: Template, old: str, new: str) -> None:
    """Keep boundary references on the surviving Forney edge."""
    def rebind(b):
        return dataclasses.replace(b, posterior=new) if b.posterior == old else b

    if t.clock and any(old in c.outputs or c.command == old for c in t.clock.components):
        t.clock = dataclasses.replace(t.clock, components=tuple(
            dataclasses.replace(c, outputs=tuple({new if e == old else e for e in c.outputs}),
                                command=new if c.command == old else c.command)
            for c in t.clock.components
        ))
    if t.carries:
        t.carries = {k: rebind(b) for k, b in t.carries.items()}
    if t.agent is not None:
        fields = {k: new for k in ("action", "posterior") if getattr(t.agent, k, None) == old}
        if isinstance(t.agent, AgentSpec):
            fields["beliefs"] = tuple(map(rebind, t.agent.beliefs))
        t.agent = dataclasses.replace(t.agent, **fields)


def bond(t: Template, port_a: str, port_b: str) -> Template:
    """Unify the edges behind two ports of the same template, in place-ish:
    returns the same object mutated (used inside compose/unroll pipelines)."""
    for name in (port_a, port_b):
        if name not in t.ports:
            if any(name.startswith(plate + SCOPE_SEP) for plate in t.plates):
                raise ComposeError(
                    f"no declared port {name!r}; call expand_plates before bonding a generated plate port"
                )
            raise ComposeError(f"no port {name!r}")
    if t.clock and {port_a, port_b}.intersection(t.clock.ports):
        raise ComposeError("cannot consume a declared clock port")
    if port_a == port_b:
        raise ComposeError(f"cannot bond port {port_a!r} to itself")
    pa, pb = t.ports[port_a], t.ports[port_b]
    va, vb = t.variables[pa.variable], t.variables[pb.variable]
    if va.domain_key != vb.domain_key:
        raise ComposeError(
            f"bond {port_a!r}~{port_b!r}: domain {va.domain_key} != {vb.domain_key}"
        )
    if va.name == vb.name:
        raise ComposeError(f"bond {port_a!r}~{port_b!r}: ports share variable {va.name!r}")

    if t.carries or t.agent is not None:
        lifecycle = {getattr(t.agent, key, None) for key in
                     ("action_port", "observation_port", "control_port", "selector_port")}
        lifecycle.update(getattr(t.agent, "preview_ports", ()))
        if lifecycle.intersection((port_a, port_b)):
            raise ComposeError("cannot consume a declared agent port")
        owned = {b.posterior for b in (*t.carries.values(), *getattr(t.agent, "beliefs", ()))}
        if getattr(t.agent, "posterior", None):
            owned.add(t.agent.posterior)
        if {va.name, vb.name} <= owned:
            raise ComposeError("cannot bond two independently carried posterior variables")

    # Keep a's variable; rewire every reference to b's variable onto it.
    for fname, f in t.factors.items():
        t.factors[fname] = dataclasses.replace(
            f,
            edges={r: va.name if v == vb.name else v for r, v in f.edges.items()},
            param_edges={r: va.name if v == vb.name else v for r, v in f.param_edges.items()},
            param_blobs=dict(f.param_blobs),
        )
    t.constraints = [
        dataclasses.replace(c, target=va.name) if c.kind in EDGE_CONSTRAINTS and c.target == vb.name else c
        for c in t.constraints
    ]
    rebind_variable(t, vb.name, va.name)
    del t.variables[vb.name]
    del t.ports[port_a]
    del t.ports[port_b]
    return t


def compose(
    a: Template,
    b: Template,
    bonds: dict[str, str],
    *,
    name: str,
    scope_a: str = "a",
    scope_b: str = "b",
) -> Template:
    """Scope both operands, merge, bond `a`-ports to `b`-ports, validate."""
    sa, sb = scoped(a, scope_a), scoped(b, scope_b)
    out = merge(sa, sb, name)
    for pa, pb in bonds.items():
        bond(out, scope_a + SCOPE_SEP + pa, scope_b + SCOPE_SEP + pb)
    validate(out)
    return out


def unroll(slice_t: Template, n: int, chain: dict[str, str], *, name: str | None = None) -> Template:
    """Chain `n` scoped copies of a temporal slice, bonding chain[tail]=head
    pairs between consecutive copies: t0, t1, ... t{n-1}.

    The result keeps t0's upstream glue ports and t{n-1}'s downstream ones
    (plus every non-chained port of every copy) — those are the rollout's own
    boundary, to be terminated by priors, goals, data, or further gluing.
    """
    if n < 1:
        raise ComposeError("unroll needs n >= 1")
    for tail, head in chain.items():
        for pname in (tail, head):
            if pname not in slice_t.ports:
                raise ComposeError(f"chain references unknown port {pname!r}")
            if slice_t.ports[pname].role is not PortRole.GLUE:
                raise ComposeError(f"chain port {pname!r} must have role glue")

    out = scoped(slice_t, "t0")
    for i in range(1, n):
        nxt = scoped(slice_t, f"t{i}")
        out = merge(out, nxt, name or f"{slice_t.name}[unrolled x{n}]")
        for tail, head in chain.items():
            bond(out, f"t{i - 1}{SCOPE_SEP}{tail}", f"t{i}{SCOPE_SEP}{head}")
    out.name = name or f"{slice_t.name}[unrolled x{n}]"
    validate(out)
    return out
