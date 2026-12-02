"""Optional diagnostics for valid model declarations and supplied goal values."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import log

import numpy as np

from cffg.core.ir import ConstraintKind, PortRole, Template
from cffg.core.plates import expand_plates
from cffg.core.validate import validate


@dataclass(frozen=True)
class LintFinding:
    code: str
    owner: str
    message: str


def lint(template: Template, *, arrays: Mapping[str, np.ndarray] | None = None) -> tuple[LintFinding, ...]:
    """Inspect declarations, optionally auditing supplied categorical goal blobs.

    Keys follow expanded blob ownership. Missing goal blobs receive no numeric
    audit. A missing channel permits only a cardinality bound. Lint never loads
    files, runs initializers, or computes a policy.
    """
    expanded = expand_plates(template)
    validate(expanded)
    return _lint_validated(expanded, arrays)


def _lint_validated(template, arrays=None) -> tuple[LintFinding, ...]:
    data = {port.variable for port in template.ports.values() if port.role is PortRole.DATA}
    goals = {f.edges["out"]: f.name for f in template.factors.values() if f.type == "categorical"}
    substituted = {c.target: c.detail_dict() for c in template.constraints if c.kind is ConstraintKind.P_SUBSTITUTION
                   and c.detail_dict().get("substituted_role") == "out"}
    mean_field = {c.target for c in template.constraints if c.kind is ConstraintKind.MEAN_FIELD}
    findings = []
    for name in sorted(template.factors):
        factor = template.factors[name]
        if factor.type == "matrix_cat" and name not in substituted:
            output = factor.edges["out"]
            if output in goals and output not in data:
                findings.append(LintFinding(
                    "missing_p_substitution", name,
                    f"Likelihood {name!r} faces categorical goal {goals[output]!r} on {output!r}. "
                    "This pair contributes no P-substitution epistemic term. Ordinary KL-control "
                    "remains valid.",
                ))
        if arrays is not None and name in substituted and factor.type == "matrix_cat":
            goal_name = goals.get(factor.edges["out"])
            if goal_name is not None:
                findings.extend(_goal_findings(template, factor, template.factors[goal_name],
                                               substituted[name], arrays))
        if name in mean_field and len(factor.edges) == 1 and not factor.param_edges:
            findings.append(LintFinding(
                "unary_mean_field", name,
                f"Factor {name!r} has one random-variable edge. Its mean-field split equals "
                "the unsplit belief.",
            ))
    return tuple(findings)


def _numeric_blob(arrays, name, shape, *, counts=False):
    if name not in arrays:
        return None
    value = np.asarray(arrays[name])
    if value.shape != shape or value.dtype.kind not in "bfiu":
        raise ValueError(f"blob {name!r} must contain a real array with shape {shape}")
    value = np.asarray(value, dtype=np.float64)
    if not np.isfinite(value).all() or (value < 0).any():
        raise ValueError(f"blob {name!r} must contain finite nonnegative values")
    if counts:
        if (value == 0).any():
            raise ValueError(f"Dirichlet counts {name!r} must be positive")
    elif not np.allclose(value.sum(axis=0), 1.0, atol=1e-6):
        raise ValueError(f"probabilities in {name!r} must sum to one per distribution")
    return value


def _goal_findings(template, factor, goal, detail, arrays):
    owner = factor.name
    label = f"Observation {owner!r}, goal {goal.name!r}."
    if "statistic" in goal.param_edges:
        yield LintFinding(
            "learned_goal_crossover_unavailable", owner,
            f"{label} The learned goal uses posterior E[log c] and pools predictive counts "
            "by prior owner. A fixed preference span is unavailable.",
        )
        return

    n_out = template.variables[factor.edges["out"]].cardinality
    n_in = template.variables[factor.edges["in"]].cardinality
    goal_values = _numeric_blob(arrays, goal.param_blobs.get("statistic"), (n_out,))
    if goal_values is None:
        return
    learned = detail.get("parameter_uncertainty") == "dirichlet"
    matrix = _numeric_blob(arrays, factor.param_blobs.get("matrix"), (n_out, n_in), counts=learned)
    positive = goal_values > 0
    if not positive.all():
        count = int((~positive).sum())
        if learned:
            support = "Every column of the proper Dirichlet channel mean reaches every masked outcome."
            if detail.get("parameter_message") == "mu3_is_v1":
                support += " Sampled posterior support depends on the prepared particles and weights."
        elif matrix is None:
            support = "Supply the fixed channel matrix to determine reachability."
        else:
            forbidden = matrix[~positive] > 0
            reached = int(forbidden.any(axis=1).sum())
            clean = ~forbidden.any(axis=0)
            support = (f"The channel reaches {reached} of {count} masked outcomes. "
                       f"{int(clean.sum())} of {n_in} columns avoid all masked outcomes.")
            matrix = matrix[:, clean]
        yield LintFinding(
            "goal_hard_zero", owner,
            f"{label} Zero goal mass masks {count} of {n_out} outcomes. {support} Positive predicted "
            "mass on a masked outcome has infinite mathematical preference cost.",
        )
        if learned or matrix is None or matrix.shape[1] == 0:
            return

    if learned:
        bound = log(n_out)
        channel = "state and channel-parameter information"
    elif matrix is None:
        bound = log(min(n_out, n_in))
        channel = "state information"
    else:
        # On the finite-cost face only these columns and their outcomes can contribute.
        positive = np.any(matrix > 0, axis=1)
        bound = log(min(int(positive.sum()), matrix.shape[1]))
        if np.all(matrix == matrix[:, :1]):
            return  # A fixed observation independent of the state carries zero information.
        channel = "state information"
    # The fixed probability packer works in host float64 and floors positive subnormals.
    utility = np.log(np.maximum(goal_values[positive], np.finfo(np.float64).tiny))
    spread = float(np.ptp(utility))
    comparison = f"Finite outcome preference span {spread:.6g} nats."
    if matrix is not None and not learned:
        # Accepted probabilities can sum to one up to the compiler's rounding tolerance.
        columns = matrix[positive]
        expected = (utility - np.max(utility)) @ columns / columns.sum(axis=0)
        spread = float(np.ptp(expected))
        comparison += f" Expected preference span across finite-cost columns {spread:.6g} nats."
    if bound > 0 and spread <= bound:
        yield LintFinding(
            "goal_epistemic_crossover", owner,
            f"{label} {comparison} This span is within the one-observation upper bound "
            f"for {channel} ({bound:.6g} nats). Actual tradeoffs depend on the predicted "
            "outcomes and the rest of the graph.",
        )
