"""Implementation identities available before any executable rules are loaded."""

from typing import NamedTuple

from cffg.core.functions import FunctionSpec


class Identity(NamedTuple):
    impl_id: str
    version: str


EF_FAMILIES = frozenset({"gamma", "beta"})
OBS_FAMILIES = frozenset({"poisson", "bernoulli"})
BUILTIN_KERNELS = {
    name: Identity(f"cffg.{group}.{name}", "1.0.0")
    for group, names in (
        ("ef", (*EF_FAMILIES, "poisson_obs", "bernoulli_obs")),
        ("discrete", ("categorical", "matrix_cat", "transition_mixture", "noisy_max", "additive_logit")),
        ("gaussian", ("gaussian", "gaussian_linear", "gaussian_affine",
                      "gaussian_interval", "gaussian_box", "gaussian_range", "gaussian_box_event")),
    )
    for name in names
}
BUILTIN_KERNELS["additive_logit"] = Identity("cffg.discrete.additive_logit", "2.0.0")
BUILTIN_KERNELS["gaussian_nonlinear"] = Identity("cffg.gaussian.nonlinear", "1.0.0")
BUILTIN_MEANS = {
    name: Identity(f"cffg.mean.{name}", "1.0.0") for name in ("affine", "cubic", "mlp")
}

# Providers consult the live registries. Once installed, removing a built-in
# must make it unavailable even if a structural declaration still exists.
kernel_registry = None
mean_registry = None


def kernel_identity(name):
    if kernel_registry is None:
        return BUILTIN_KERNELS.get(name)
    kernel = kernel_registry().get(name)
    return Identity(kernel.impl_id, kernel.version) if kernel is not None else None


def observation_families():
    if kernel_registry is None:
        return OBS_FAMILIES
    return OBS_FAMILIES | frozenset(
        k.observed_out for k in kernel_registry().values() if k.observed_out is not None
    )


def manifest(factor_types):
    """Record external requirements only, preserving built-in template hashes."""
    result = {}
    for name in sorted(set(factor_types)):
        identity = kernel_identity(name)
        if identity is not None and not identity.impl_id.startswith("cffg."):
            result[name] = {"impl": identity.impl_id, "version": identity.version}
    return result


class MissingMeanImplementationError(ValueError):
    pass


class MeanVersionError(ValueError):
    pass


def require_mean(spec: FunctionSpec):
    if mean_registry is None:
        versions = {item.impl_id: item for item in BUILTIN_MEANS.values()}
    else:
        versions = mean_registry()
    implementation = versions.get(spec.impl_id)
    if implementation is None:
        raise MissingMeanImplementationError(f"missing mean implementation {spec.impl_id!r}")
    wanted = tuple(map(int, spec.version.split(".")))
    available = tuple(map(int, implementation.version.split(".")))
    if wanted[0] != available[0] or available < wanted:
        raise MeanVersionError(
            f"mean implementation {spec.impl_id!r}: version {implementation.version} "
            f"is incompatible with required version {spec.version}"
        )
    return implementation
