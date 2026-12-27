"""Template → immutable executable arena.

Topology records wiring; specialized and registered owners interpret factor
declarations. Resolution owns source loading, numeric validation, observations
and learning addresses. This facade retains public compiled-value exports and
compatibility helpers; final ledger tables and construction belong to assembly.

Each Forney edge owns two directional message slots. Persistent arrays use
exact-sized segments; local factor batches use static shape signatures.
Parameters remain per-instance inputs, not baked compiled constants.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cffg.compiler.capacity import CapacitySpec
from cffg.compiler.assembly import assemble_arena
from cffg.compiler.compiled import Arena
from cffg.kernels.packing import CompileError
from cffg.core.ir import Template
from cffg.core.model_lint import _lint_validated
from cffg.core.plates import expand_plates as expand_plates
from cffg.compiler.plate_lowering import PlateInputs, lower_plates
from cffg.core.validate import validate
from cffg.compiler.interval_plan import IntervalForest, compile_interval_forest
from cffg.compiler.registered.contracts import RegisteredPlanDrafts
from cffg.compiler.registered.capabilities import snapshot_registry
from cffg.compiler.registered.lowering import lower_registered
from cffg.compiler.resolution.resolve import resolve_compile_data
from cffg.compiler.specialized import (
    OrdinaryMembership,
    complete_specialized,
    discover_specialized,
    validate_admission,
)
from cffg.compiler.specialized.contracts import SpecializedPlanDrafts
from cffg.compiler.topology import TopologyLayout, build_topology


def compile_template(
    t: Template,
    *,
    arrays: dict[str, np.ndarray] | None = None,
    root: str | Path | None = None,
    semiring: str = "sum",
    lint: bool = False,
    reserve: bool | CapacitySpec = False,
) -> Arena | IntervalForest:
    """Ground `t` into an Arena. Blob data comes from `arrays` (name -> array,
    wins) or is loaded from `root`/blob.path. With `lint=True`, report the
    declaration and resolved goal findings from `cffg.core.lint` after assembly.

    `semiring` selects the inference algebra (cff-e8zk): "sum" is sum-product
    (the BFE ledger; -log Z on trees), "max" is min-sum / max-product (MAP
    decoding; Engine.objective, not Engine.bfe). MAP semantics are defined in v1
    for discrete BP groups and hard constraints only — "max" REJECTS vmp/mean-
    field beads, P-substitution/GFE composites, and Gaussian/EF/hybrid groups."""
    expanded, plan = _prepare_compilation(t, semiring)
    sources = {} if lint and isinstance(plan, _CompilationPlan) else None
    options = {"capture_sources": sources} if sources is not None else {}
    if reserve is not False and isinstance(plan, _CompilationPlan):
        options["reserved_shapes"] = True
    data = plan.resolve(expanded, arrays, root, **options)
    arena = plan.assemble(data, reserve=reserve)
    if lint:
        import warnings

        for finding in _lint_validated(expanded, sources):
            warnings.warn(f"[{finding.code}] {finding.message}", UserWarning, stacklevel=2)
    return arena


@dataclass(frozen=True)
class _CompilationPlan:
    topology: TopologyLayout
    registered: RegisteredPlanDrafts
    specialized: SpecializedPlanDrafts
    lowered_mixtures: frozenset[str] = frozenset()

    def resolve(self, template, arrays, root, **options):
        return resolve_compile_data(
            template, arrays, root, self.topology, self.registered, self.specialized,
            lowered_mixtures=self.lowered_mixtures, **options
        )

    def assemble(self, data, *, reserve=False):
        return assemble_arena(
            self.topology, self.registered, self.specialized, data, self.specialized.semiring, reserve=reserve
        )


@dataclass(frozen=True)
class _IntervalCompilationPlan:
    semiring: str

    def resolve(self, template, arrays, root, *, reuse=None):
        return compile_interval_forest(template, arrays, root, self.semiring)

    def assemble(self, data, *, reserve=False):
        if reserve is not False:
            raise ValueError("interval forests use their own fixed-capacity representation")
        return data


def has_interval_variables(template):
    """Inspect each distinct source fragment without expanding any plate copies."""
    pending = [template]
    visited = set()
    while pending:
        fragment = pending.pop()
        if id(fragment) in visited:
            continue
        visited.add(id(fragment))
        if any(v.interval_dim for v in fragment.variables.values()):
            return True
        pending.extend(spec.fragment for spec in fragment.plates.values())
    return False


def _prepare_compilation(t: Template, semiring: str) -> tuple[Template | PlateInputs, _CompilationPlan | _IntervalCompilationPlan]:
    """Lower the graph and capture its current registered implementations."""
    if semiring not in ("sum", "max"):
        raise CompileError(f"semiring must be 'sum' or 'max', got {semiring!r}")
    from cffg.core.affine_mixtures import has_affine_mixtures, lower_affine_mixtures
    lowered_mixtures = frozenset()
    if has_affine_mixtures(t):
        validate(t)
        t, lowered_mixtures = lower_affine_mixtures(t)
    if has_interval_variables(t):
        expanded = expand_plates(t)
        validate(expanded)
        return expanded, _IntervalCompilationPlan(semiring)
    if t.plates:
        t, topology = lower_plates(t)
    else:
        validate(t)
        topology = build_topology(t)
    try:
        registry = snapshot_registry(t)
    except (ValueError, TypeError, KeyError) as error:
        raise CompileError(str(error)) from error
    claims = discover_specialized(t, topology, semiring, registry)
    validate_admission(t.name, claims)
    registered = lower_registered(t, topology, claims, semiring, registry)
    drafts = complete_specialized(claims, OrdinaryMembership(registered.bp_members))
    return t, _CompilationPlan(topology, registered, drafts, lowered_mixtures)
