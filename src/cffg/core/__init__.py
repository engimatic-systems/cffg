"""JAX-free core: CFFG intermediate representation, validation, serialization.

Policy (docs/ARCHITECTURE.md): this package imports neither JAX nor Equinox.
Templates must be loadable, validatable, and editable on a machine with no
accelerator stack. JAX enters at the compiler boundary (cffg.compile).
"""

from cffg.core.phases import ActionInterval, Component, EndingOf, Phases, Rate, TerminationGate
from cffg.core.clock import ClockSpec, Delivery, Event, EventId, EventSource, Execution, TickCursor
from cffg.core.scoped_address import ScopedAddress
from cffg.core.factor_axes import FactorAxisMap
from cffg.core.gaussian_agent import PlanOptions, RegimeSpec
from cffg.core.ir import (
    FACTOR_TYPES,
    AgentSpec,
    BeliefBinding,
    CarrySpec,
    BlobRef,
    BoundaryFactorization,
    Broadcast,
    Chain,
    ConstraintKind,
    ConstraintSpec,
    Expose,
    FactorSpec,
    FactorType,
    GaussianFilterSpec,
    GaussianPlanSpec,
    HybridFilterSpec,
    HybridPlanSpec,
    LearnableSpec,
    PlateSpec,
    PortRole,
    PortSpec,
    Template,
    VariableSpec,
    register_factor_type,
)
from cffg.core.edits import FanOut, ObserveInterior, fan_out, observe_interior
from cffg.core.plates import expand_plates, plate_observations
from cffg.core.functions import FunctionSpec
from cffg.core.goals import GoalSpec
from cffg.core.model_lint import LintFinding, lint
from cffg.core.moment_matching import (
    MomentMatchingEndpoint,
    MomentProjection,
    migrate_moment_matching,
    moment_matching,
    moment_matching_endpoint,
)
from cffg.core.validate import ModelError, validate

__all__ = [
    "FACTOR_TYPES",
    "ClockSpec",
    "Component",
    "EndingOf",
    "Phases",
    "Rate",
    "ActionInterval",
    "TerminationGate",
    "Delivery",
    "Event",
    "EventId",
    "EventSource",
    "Execution",
    "TickCursor",
    "AgentSpec",
    "BeliefBinding",
    "CarrySpec",
    "BlobRef",
    "BoundaryFactorization",
    "Broadcast",
    "Chain",
    "ConstraintKind",
    "ConstraintSpec",
    "Expose",
    "FactorAxisMap",
    "FactorSpec",
    "FactorType",
    "FanOut",
    "ObserveInterior",
    "FunctionSpec",
    "GaussianFilterSpec",
    "GaussianPlanSpec",
    "GoalSpec",
    "HybridFilterSpec",
    "HybridPlanSpec",
    "LearnableSpec",
    "LintFinding",
    "ModelError",
    "MomentMatchingEndpoint",
    "MomentProjection",
    "PlanOptions",
    "PlateSpec",
    "RegimeSpec",
    "ScopedAddress",
    "PortRole",
    "PortSpec",
    "Template",
    "VariableSpec",
    "expand_plates",
    "fan_out",
    "lint",
    "observe_interior",
    "plate_observations",
    "migrate_moment_matching",
    "moment_matching",
    "moment_matching_endpoint",
    "register_factor_type",
    "validate",
]
