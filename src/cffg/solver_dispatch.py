"""Select only solvers that consume the same graph, state and objective."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SolverDispatch:
    requested_mode: str
    effective_mode: str
    approximation: str
    reason: str


def fallback(engine, requested, alternatives):
    """Negotiate capability before execution. Numerical failures remain failures."""
    modes = ("trust_region", "compiled_trust_region", "picard")
    if (requested not in modes or not isinstance(alternatives, (tuple, list))
            or any(mode not in modes for mode in alternatives)):
        raise ValueError("fallback requires explicit outer solver modes")
    if not engine.has_adaptive_gaussian:
        raise ValueError("automatic solver fallback requires an adaptive Gaussian graph")
    if requested == "trust_region":
        return None
    if "trust_region" not in alternatives:
        raise ValueError("no admissible fallback preserves the adaptive sites and hard bounds")
    reason = ("compiled trust regions cannot execute adaptive Gaussian sites"
              if requested == "compiled_trust_region" else
              "Picard iteration cannot certify adaptive Gaussian sites")
    approximation = "Gaussian interval EP" if engine.has_interval_sites else "local Gaussian surrogate"
    return SolverDispatch(requested, "trust_region", approximation, reason)
