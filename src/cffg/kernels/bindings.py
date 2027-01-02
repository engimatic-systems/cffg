"""Host-side declarations for registered executable factors.

Role sizes come from the template, in the binding's role order. Parameter
shapes describe serialized blobs, not the possibly transformed runtime pack.
This module deliberately does not import JAX.
Construction snapshots declaration mappings and sequences. Executable callbacks
remain trusted identity-bearing objects; their closure state is not frozen.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from cffg.kernels._immutable import ImmutableRecord


@dataclass(frozen=True)
class ParameterSpec(ImmutableRecord):
    """Shape inference and optional direct replacement of a serialized blob.

    ``shape`` receives a mapping from role names to cardinalities/dimensions.
    ``key`` names the packed row when direct replacement is supported. Leave it
    unset for joint/nonlinear packs; those are reconstructed by compilation.
    ``permutation`` applies after the numerical transform, excluding the member
    axis. ``group_key`` preserves an existing bare group-name storage address.
    """

    shape: Callable
    key: str | None = None
    transform: str = "identity"
    probability_axis: int | None = None
    permutation: tuple[int, ...] = ()
    group_key: bool = False


@dataclass(frozen=True)
class EFBinding(ImmutableRecord):
    """Scalar natural-parameter messages; legacy callback signatures preserved."""

    family: str
    message_roles: tuple[str, ...]
    edge_families: Mapping[str, str]
    message: Callable
    energy: Callable
    param_keys: tuple[str, ...] = ()
    pack_params: Callable | None = None
    observed_out: str | None = None
    validate_observation: Callable | None = None
    constraint_modes: frozenset[str] = frozenset()
    readout: Callable | None = None
    parameters: Mapping[str, ParameterSpec] = field(default_factory=dict)
    arena: str = field(default="ef", init=False)


@dataclass(frozen=True)
class DiscreteMode(ImmutableRecord):
    """Callbacks for one explicitly selected inference mode.

    BP input is opposite-side cavities [M,R,Klocal]. Its message receives
    ``(input, params, cards, Klocal, reduction)``. VMP input is a tuple of
    ``(q, log_q)`` pairs, one [M,card] pair per role, normalized from both
    edge messages. Its message receives ``(input, params, cards, Klocal)``.
    Energy and optional readout receive ``(input, params, cards)`` in either
    mode; energies return [M], readouts a mapping of names to [M,...] arrays.
    """

    message: Callable
    energy: Callable
    readout: Callable | None = None


@dataclass(frozen=True)
class FixedSupportBound(ImmutableRecord):
    """Infinity-norm gain bound for one particular sum-product callback."""
    message: Callable
    gain: Callable


@dataclass(frozen=True)
class DiscreteBinding(ImmutableRecord):
    """Finite discrete factors using local padded log-message blocks.

    ``potential(params, cards)`` returns [M,*cards] log potentials in role
    order. Compact factors can supply ``assignment(params, cards, labels)``
    for [M, roles] integer labels. It returns the same [M] log entries as
    indexing the joint potential, without building that table. Exact zeros use
    the arena's NEG sentinel (literal -inf is also accepted as input support).
    Discrete DATA ports retain structural edge clamping, not node absorption.

    A variational_log_joint callback declares an adaptive upper bound on the
    local Bethe term. It returns the log belief on all roles,
    or the specified pair in request order for an information readout.
    The cavity-shaped bp callback then iterates outside exact islands and
    can return ExecutionDelta including per-member solver diagnostics.
    """

    roles: tuple[str, ...]
    parameters: Mapping[str, ParameterSpec]
    param_keys: tuple[str, ...]
    pack_params: Callable | None
    potential: Callable
    bp: DiscreteMode
    vmp: DiscreteMode | None = None
    semirings: frozenset[str] = frozenset({"sum", "max"})
    # Optional Boolean support reduction for a factored potential, [M] per group.
    supported: Callable | None = None
    # Infinity-norm sensitivity of normalized BP on a fixed support face.
    # Return None when the live callback cannot supply this bound.
    fixed_support_bound: FixedSupportBound | None = None
    # Packed log potential whose axes follow the structural roles.
    dense_log_parameter: str | None = None
    assignment: Callable | None = None
    variational_log_joint: Callable | None = None
    arena: str = field(default="discrete", init=False)

    def mode(self, mean_field):
        if mean_field:
            return "vmp"
        return "variational" if self.variational_log_joint is not None else "bp"

    @property
    def message_roles(self) -> tuple[str, ...]:
        return self.roles

    @property
    def constraint_modes(self) -> frozenset[str]:
        return frozenset({"mean_field"}) if self.vmp is not None else frozenset()


@dataclass(frozen=True)
class GaussianConditioning(ImmutableRecord):
    """One DATA port per factor and its host validator ``(value, dimension)``.

    ``plan_type`` is reserved for built-in compatibility labels. External
    labels are derived from the factor type and observed role. Neither
    changes the serialized factor type or implementation identity.
    """

    role: str
    validate: Callable
    plan_type: str | None = None
    variadic_inputs: bool = False

    def admits(self, role):
        return role == self.role or (
            self.variadic_inputs and role.startswith("x") and role[1:].isdigit()
        )


@dataclass(frozen=True)
class GaussianBinding(ImmutableRecord):
    """Information-form callbacks retaining every structural role.

    Callbacks receive ``(eta, precision, params, dims, observed_role, y, mask)``.
    Incoming blocks are [M,R,Dlocal] and [M,R,Dlocal,Dlocal]; dimensions and
    the optional observed-role index are static. Observation arrays are
    [M,d_observed] and [M], or None for unobserved groups. Messages return
    one exact-sized ``(eta [M,d], precision [M,d,d])`` pair per Gaussian role,
    including the cavity predictive on a conditioned role. Energy returns
    [M]. Optional readout/statistics callbacks return named [M,...] arrays.

    A declared ``selector_support`` adds a binary selector after the Gaussian
    roles. Its log cavity is ``params["selector"]``. The update returns
    ``HybridMessages`` containing the selector log weights and Gaussian pairs.

    ``statistics`` feeds gaussian_node_stats (conjugate sufficient statistics);
    ``readout`` feeds kernel_readouts (extension-specific summaries). They
    may use host NumPy; message and energy callbacks must be JAX trace-safe.
    A missing observation means marginalization of its role, not necessarily
    deletion of the remaining factor. The callback owns that mathematical
    distinction and the node's normalization constant.

    ``moment_projections`` advertises endpoint projections implemented by
    these callbacks. Declaring a projection does not add an update rule.
    ``configure(factor, sizes)`` specializes a portable function declaration.
    ``iterative`` excludes adaptive factors from exact directed schedules and
    requires residual globalization. Messages may wrap outgoing pairs in an
    ExecutionDelta to carry local numerical status. ``objective`` names the
    node energy convention exposed by the ledger.
    Optional ``admission`` returns input readiness and validation reasons
    without evaluating a mean function or constructing moments. Only the
    separate startup program may use it to defer a neutral, unadmitted site.
    """

    roles: tuple[str, ...]
    parameters: Mapping[str, ParameterSpec]
    param_keys: tuple[str, ...]
    pack_params: Callable | None
    message: Callable
    energy: Callable
    conditioning: GaussianConditioning | None = None
    statistics: Callable | None = None
    readout: Callable | None = None
    moment_projections: frozenset[str] = frozenset()
    configure: Callable | None = None
    iterative: bool = False
    objective: str = "analytic"
    work: Mapping[str, int] = field(default_factory=dict)
    admission: Callable | None = None
    # Configured Taylor means expose (Jacobian, value) at a live input and parameter row.
    taylor_linearize: Callable | None = None
    centered_statistics: Callable | None = None
    point_trainable: bool | None = None
    # Exact forest elimination removes this factor's coordinates from a categorical root.
    exact_elimination_message: Callable | None = None
    # A binary selector is read from params["selector"]. Its structural
    # support is evaluated from packed parameters before the first tilt.
    selector_support: Callable | None = None
    arena: str = field(default="gaussian", init=False)

    @property
    def supports_point_training(self) -> bool:
        # Existing registrations identified trainable means by this work count.
        if self.point_trainable is None:
            return "network_parameters" in self.work
        return self.point_trainable

    @property
    def constraint_modes(self) -> frozenset[str]:
        return frozenset({"moment_matching"}) if self.moment_projections else frozenset()

    @property
    def message_roles(self) -> tuple[str, ...]:
        return self.roles
