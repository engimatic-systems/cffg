"""Compiled values can be inspected without importing the compilation pipeline."""

from cffg.compiler.capacity import CapacitySpec
from cffg.compiler.compiled import (
    NEG,
    PARAMETER_TRANSFORMS,
    Arena,
    ConstraintPlan,
    DirichletGroupPlan,
    EdgeInfo,
    EfGroupPlan,
    ExteriorPort,
    GaussGroupPlan,
    GaussianTapRole,
    GfePlan,
    GfeTmPlan,
    GoalParameterPlan,
    GroupPlan,
    HybridGfePlan,
    HybridRegion,
    LearnPlan,
    LearnTarget,
    MemberAddress,
    MixGroupPlan,
    Mu3Plan,
    ParameterAddress,
    ParameterPool,
    PrecGroupPlan,
    RecurrenceComponentPlan,
    RecurrencePlan,
)
from cffg.kernels.packing import CompileError

__all__ = [
    "NEG",
    "PARAMETER_TRANSFORMS",
    "Arena",
    "CapacitySpec",
    "CompileError",
    "ConstraintPlan",
    "DirichletGroupPlan",
    "EdgeInfo",
    "EfGroupPlan",
    "ExteriorPort",
    "GaussGroupPlan",
    "GaussianTapRole",
    "GfePlan",
    "GfeTmPlan",
    "GoalParameterPlan",
    "GroupPlan",
    "HybridGfePlan",
    "HybridRegion",
    "LearnPlan",
    "LearnTarget",
    "MemberAddress",
    "MixGroupPlan",
    "Mu3Plan",
    "ParameterAddress",
    "ParameterPool",
    "PrecGroupPlan",
    "RecurrenceComponentPlan",
    "RecurrencePlan",
    "compile_template",
]

def __getattr__(name):
    if name == "compile_template":
        from .compile import compile_template

        return compile_template
    raise AttributeError(name)
