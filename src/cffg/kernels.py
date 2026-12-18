"""Executable factor registration (cff-ri8m): the FactorKernel contract.

`core.ir.register_factor_type` records a *structural* signature. Until this
module, the executable half — parameter packing, message updates, node
energies, observation conditioning — lived as hard-coded type-string branches
in compiler.py and engine.py, so every new factor meant central surgery (the
adversarial finding behind cff-ri8m). A `FactorKernel` declares that
executable half in one typed record; the compiler, VM, ledger, and
serialization dispatch from the registry instead of branching.

Bindings cover scalar EF, ordinary discrete BP/VMP, and Gaussian
information-form messages. Tests register external implementations without
central dispatch edits and reconstruct them through JSON and .cffgz.
Cross-arena factors retain separate plans. Equality stays structural
infrastructure (family-polymorphic sum-minus-self), not a kernel.

Registration is refused without a `HostileInputs` declaration — the
numerical-robustness contract's planning-time checklist made machine-checked
— and without a namespaced impl id. Serialization records (impl_id, version)
for non-`cffg.` kernels so a template that needs an external kernel fails
loudly when it is missing (core.serialize).

Compatibility policy (pre-1.0, per cff-ri8m AC6): `register_kernel` and the
`FactorKernel` field set are **internal-unstable** — they may change in any
minor release while built-ins migrate onto the contract. The *serialized*
surface is stable earlier: factor `type` names, the `kernels` manifest keys
(`impl`, `version`), and the loud-failure guarantee for missing
implementations hold from the first release that writes them. External
kernels must namespace impl ids with their own prefix (`cffg.` is reserved);
bump MAJOR on any change to a kernel's message/energy semantics or parameter
schema — templates check impl identity and MAJOR compatibility at load.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from cffg import ef
from cffg.core.ir import (
    EF_EDGE_FAMILIES,
    FACTOR_TYPES,
    ConstraintKind,
    FactorType,
    Template,
    register_factor_type,
)
from cffg.kernel_bindings import (
    DiscreteBinding,
    DiscreteMode,
    EFBinding,
    GaussianBinding,
    GaussianConditioning,
    ParameterSpec,
)


@dataclass(frozen=True)
class HostileInputs:
    """Planning-time answers to the hostile-inputs checklist (AGENTS.md).

    One short statement of behavior per probe — or "provably N/A: <why>".
    Registration refuses blank answers: a rule whose failure modes were never
    stated cannot be reviewed."""

    sparse_support: str  # exact zeros / empty support
    improper_messages: str  # vacuous or improper incoming messages
    float32: str  # consumer-default dtype (the suite forces x64)
    scale: str  # 10-100x the fixture's domain size


@dataclass(frozen=True, init=False)
class FactorKernel:
    """Identity and robustness declaration plus exactly one arena binding.

    The original EF keyword/positional constructor remains an adapter to
    ``EFBinding``. New factors pass ``binding=...``; no second callback set
    is retained. Callback selection is static, numerical arrays are dynamic.
    """

    factor_type: FactorType
    impl_id: str
    version: str
    hostile: HostileInputs
    binding: EFBinding | DiscreteBinding | GaussianBinding

    def __init__(
        self,
        factor_type,
        impl_id,
        version,
        arena=None,
        family="",
        message_roles=(),
        edge_families=None,
        message=None,
        energy=None,
        hostile=None,
        param_keys=(),
        pack_params=None,
        observed_out=None,
        validate_observation=None,
        constraint_modes=frozenset(),
        readout=None,
        *,
        binding=None,
    ):
        if binding is None:
            if arena != "ef":
                raise ValueError(f"arena {arena!r} requires an explicit arena binding")
            binding = EFBinding(
                family,
                message_roles,
                edge_families or {},
                message,
                energy,
                param_keys,
                pack_params,
                observed_out,
                validate_observation,
                constraint_modes,
                readout,
            )
        elif (
            arena is not None
            or family
            or message_roles
            or edge_families
            or message is not None
            or energy is not None
            or param_keys
            or pack_params is not None
            or observed_out is not None
            or validate_observation is not None
            or constraint_modes
            or readout
        ):
            raise ValueError("declare binding or legacy EF callbacks, not both")
        for name, value in (
            ("factor_type", factor_type),
            ("impl_id", impl_id),
            ("version", version),
            ("hostile", hostile),
            ("binding", binding),
        ):
            object.__setattr__(self, name, value)

    def __getattr__(self, name):
        # Preserve the original EF accessors without duplicating declarations.
        return getattr(object.__getattribute__(self, "binding"), name)

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        # Kernels are identity handles; executable callbacks are never copied.
        return self

    @property
    def edge_families(self):
        return self.binding.edge_families if isinstance(self.binding, EFBinding) else {}

    @property
    def observed_out(self):
        return (
            self.binding.observed_out if isinstance(self.binding, EFBinding) else None
        )


KERNELS: dict[str, FactorKernel] = {}
_KERNEL_REGISTERED_TYPES: set[str] = set()  # FactorTypes we added (for unregister)

_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")
_NODE_MODES = frozenset(k.value for k in ConstraintKind)


def register_kernel(k: FactorKernel) -> FactorKernel:
    """Validate and register an executable kernel (and its FactorType).

    Loud by design: every structural or declarative inconsistency is a
    registration-time ValueError, never a compile- or run-time surprise."""
    name = k.factor_type.name
    problems: list[str] = []
    if name in KERNELS:
        raise ValueError(f"kernel for factor type {name!r} already registered")
    if not isinstance(k.binding, (EFBinding, DiscreteBinding, GaussianBinding)):
        raise TypeError("unsupported arena binding")
    plan_aliases = {
        other.binding.conditioning.plan_type
        for other in KERNELS.values()
        if isinstance(other.binding, GaussianBinding)
        and other.binding.conditioning is not None
        and other.binding.conditioning.plan_type is not None
    }
    if name in plan_aliases:
        problems.append(f"factor type {name!r} is reserved for a conditioned plan")
    if "." not in k.impl_id or any(c.isspace() for c in k.impl_id) or not k.impl_id:
        problems.append(
            f"impl_id {k.impl_id!r} must be namespaced ('<namespace>.<name>')"
        )
    if not _VERSION_RE.match(k.version):
        problems.append(f"version {k.version!r} is not MAJOR.MINOR.PATCH")
    if k.arena == "ef" and k.family not in ef.FAMILIES:
        problems.append(f"family {k.family!r} not in ef.FAMILIES {sorted(ef.FAMILIES)}")
    if k.arena == "ef" and (not callable(k.message) or not callable(k.energy)):
        problems.append("EF binding requires message and energy callbacks")
    if isinstance(k.binding, DiscreteBinding):
        b = k.binding
        if k.factor_type.family != "discrete":
            problems.append("discrete binding requires a discrete FactorType")
        if b.roles != k.factor_type.edge_roles:
            problems.append("discrete roles must match the structural role order")
        if not b.roles or len(set(b.roles)) != len(b.roles):
            problems.append("discrete roles must be nonempty and unique")
        if b.supported is not None and not callable(b.supported):
            problems.append("discrete compact support must be callable when declared")
        if b.assignment is not None and not callable(b.assignment):
            problems.append("discrete assignment must be callable when declared")
        if not callable(b.potential):
            problems.append(
                "discrete support and assignment scoring require a potential accessor"
            )
        if not b.semirings or not b.semirings <= {"sum", "max"}:
            problems.append("discrete semirings must select sum and/or max")
        for mode, callbacks in (("bp", b.bp), ("vmp", b.vmp)):
            if callbacks is None and mode == "vmp":
                continue
            if not isinstance(callbacks, DiscreteMode) or not all(
                callable(fn) for fn in (callbacks.message, callbacks.energy)
            ):
                problems.append(f"{mode} requires message and node-energy callbacks")
            elif callbacks.readout is not None and not callable(callbacks.readout):
                problems.append(f"{mode} readout must be callable when declared")
    if isinstance(k.binding, GaussianBinding):
        b = k.binding
        if b.point_trainable is not None and type(b.point_trainable) is not bool:
            problems.append("Gaussian point_trainable declaration must be a boolean")
        if b.point_trainable is True and "parameters" not in b.parameters:
            problems.append("point-trainable Gaussian binding requires the parameters role")
        if k.factor_type.family != "gaussian":
            problems.append("Gaussian binding requires a Gaussian FactorType")
        if b.roles != k.factor_type.edge_roles:
            problems.append("Gaussian roles must match the structural role order")
        if not b.roles or len(set(b.roles)) != len(b.roles):
            problems.append("Gaussian roles must be nonempty and unique")
        if not callable(b.message) or not callable(b.energy):
            problems.append(
                "Gaussian binding requires message and node-energy callbacks"
            )
        if b.configure is not None and not callable(b.configure):
            problems.append("Gaussian configure must be callable when declared")
        if not isinstance(b.iterative, bool):
            problems.append("Gaussian iterative must be a boolean")
        if not isinstance(b.objective, str) or not b.objective:
            problems.append("Gaussian objective requires a nonempty label")
        if any(
            not isinstance(key, str) or not key or not isinstance(value, int)
            or isinstance(value, bool) or value < 0
            for key, value in b.work.items()
        ):
            problems.append("Gaussian work declarations require named nonnegative integer counts")
        for callback_name, callback in (
            ("statistics", b.statistics),
            ("centered_statistics", b.centered_statistics),
            ("readout", b.readout),
        ):
            if callback is not None and not callable(callback):
                problems.append(
                    f"Gaussian {callback_name} must be callable when declared"
                )
        if b.conditioning is not None:
            if not isinstance(b.conditioning, GaussianConditioning):
                problems.append("Gaussian conditioning requires a typed declaration")
            elif b.conditioning.role not in b.roles or not callable(
                b.conditioning.validate
            ):
                problems.append(
                    "Gaussian conditioning requires a declared role and validator"
                )
            elif b.conditioning.plan_type is not None:
                alias = b.conditioning.plan_type
                if not k.impl_id.startswith("cffg."):
                    problems.append(
                        "conditioned plan_type overrides are reserved for built-ins"
                    )
                elif (
                    not isinstance(alias, str)
                    or not alias
                    or alias in FACTOR_TYPES
                    or alias in plan_aliases
                ):
                    problems.append(
                        "conditioned plan_type must be a unique nonempty internal label"
                    )
    if isinstance(k.binding, (DiscreteBinding, GaussianBinding)):
        b = k.binding
        if set(b.parameters) != set(k.factor_type.param_roles):
            problems.append(
                "parameter shape declarations must cover serialized parameter roles"
            )
        for role, spec in b.parameters.items():
            if not isinstance(spec, ParameterSpec) or not callable(spec.shape):
                problems.append(f"parameter {role!r} requires a shape provider")
            elif spec.key is not None and spec.key not in b.param_keys:
                problems.append(
                    f"parameter {role!r} names undeclared packed key {spec.key!r}"
                )
            elif spec.transform not in {
                "identity",
                "probability_to_log",
                "covariance_to_precision",
            }:
                problems.append(f"parameter {role!r} has an unknown transform")
            elif (
                spec.transform == "probability_to_log" and spec.probability_axis is None
            ):
                problems.append(f"parameter {role!r} requires a probability axis")
            elif spec.permutation and set(spec.permutation) != set(
                range(len(spec.permutation))
            ):
                problems.append(f"parameter {role!r} has an invalid axis permutation")
        if len(set(b.param_keys)) != len(b.param_keys) or any(
            not key for key in b.param_keys
        ):
            problems.append("packed parameter keys must be nonempty and unique")
        bare = {
            spec.key
            for spec in b.parameters.values()
            if isinstance(spec, ParameterSpec) and spec.group_key
        }
        if len(bare) > 1 or None in bare:
            problems.append(
                "only one named packed parameter may occupy the group-name key"
            )
    for probe in ("sparse_support", "improper_messages", "float32", "scale"):
        declaration = getattr(k.hostile, probe, None)
        if not isinstance(declaration, str) or not declaration.strip():
            problems.append(
                f"hostile-input declaration {probe!r} is blank — the numerical "
                "robustness contract requires an answer (or 'provably N/A: why')"
            )
    if not set(k.message_roles) <= set(k.factor_type.edge_roles):
        problems.append(
            f"message_roles {k.message_roles} not a subset of edge roles "
            f"{k.factor_type.edge_roles}"
        )
    if not set(k.edge_families) <= set(k.factor_type.edge_roles):
        problems.append(
            f"edge_families keys {sorted(k.edge_families)} not a subset of edge "
            f"roles {k.factor_type.edge_roles}"
        )
    if not set(k.constraint_modes) <= _NODE_MODES:
        problems.append(
            f"constraint_modes {sorted(set(k.constraint_modes) - _NODE_MODES)} "
            f"not in {sorted(_NODE_MODES)}"
        )
    if (k.pack_params is None) != (len(k.param_keys) == 0):
        problems.append("pack_params and param_keys must be declared together")
    if k.pack_params is not None and not callable(k.pack_params):
        problems.append("pack_params must be callable when declared")
    if k.observed_out is not None:
        if "out" not in k.factor_type.edge_roles or "out" in k.message_roles:
            problems.append(
                "observed_out requires an 'out' edge role that carries no messages"
            )
        if k.validate_observation is None:
            problems.append("observed_out requires validate_observation")
        if k.observed_out in ef.FAMILIES:
            problems.append(
                f"observed_out {k.observed_out!r} is a message family — observation "
                "tags mark conditioned DATA-only edges"
            )
    existing = FACTOR_TYPES.get(name)
    if existing is not None and existing != k.factor_type:
        problems.append(
            f"factor type {name!r} already registered with a different structural "
            "signature"
        )
    recorded = EF_EDGE_FAMILIES.get(name)
    if recorded is not None and dict(recorded) != dict(k.edge_families):
        problems.append(
            f"EF_EDGE_FAMILIES already pins {name!r} to {recorded}, kernel declares "
            f"{dict(k.edge_families)}"
        )
    if problems:
        raise ValueError(
            f"cannot register kernel {k.impl_id!r} for factor type {name!r}:\n  - "
            + "\n  - ".join(problems)
        )
    if existing is None:
        register_factor_type(k.factor_type)
        _KERNEL_REGISTERED_TYPES.add(name)
    if recorded is None and k.edge_families:
        EF_EDGE_FAMILIES[name] = dict(k.edge_families)
    KERNELS[name] = k
    return k


def unregister_kernel(name: str) -> None:
    """Remove a kernel (tests/tooling). Also removes the FactorType and edge-
    family pins *if this registry added them* — built-ins stay put."""
    KERNELS.pop(name, None)
    if name in _KERNEL_REGISTERED_TYPES:
        FACTOR_TYPES.pop(name, None)
        EF_EDGE_FAMILIES.pop(name, None)
        _KERNEL_REGISTERED_TYPES.discard(name)


def kernel_for(factor_type: str) -> FactorKernel | None:
    return KERNELS.get(factor_type)


def packed_parameters(kernel, template, members, resolved):
    """Pack once, checking the declared keys and member axis on the host."""
    for name in members:
        factor = template.factors[name]
        sizes = {
            role: template.variables[var].dim or template.variables[var].cardinality
            for role, var in factor.edges.items()
        }
        for role, spec in kernel.binding.parameters.items():
            expected = tuple(spec.shape(sizes))
            if spec.probability_axis is not None and (
                not isinstance(spec.probability_axis, int)
                or not -len(expected) <= spec.probability_axis < len(expected)
            ):
                raise ValueError(
                    f"factor {name!r}: parameter {role!r} probability axis is outside shape {expected}"
                )
            if spec.permutation and len(spec.permutation) != len(expected):
                raise ValueError(
                    f"factor {name!r}: parameter {role!r} permutation does not match rank {len(expected)}"
                )
            actual = resolved[factor.param_blobs[role]].shape
            if actual != expected:
                raise ValueError(
                    f"factor {name!r}: parameter {role!r} shape {actual} != {expected}"
                )
    packed = (
        {}
        if kernel.pack_params is None
        else kernel.pack_params(template, members, resolved)
    )
    if set(packed) != set(kernel.param_keys):
        raise ValueError(
            f"kernel {kernel.impl_id!r}: pack_params returned keys {sorted(packed)}, "
            f"declared param_keys {sorted(kernel.param_keys)}"
        )
    result = {}
    for key, value in packed.items():
        arr = np.asarray(value)
        if not arr.ndim or arr.shape[0] != len(members):
            raise ValueError(
                f"kernel {kernel.impl_id!r}: parameter {key!r} needs member axis {len(members)}, got {arr.shape}"
            )
        result[key] = arr
    return result


def parameter_paths(kernel, group_name):
    """Resolve logical packed keys to stable persistent-state addresses."""
    bare = {spec.key for spec in kernel.binding.parameters.values() if spec.group_key}
    if len(bare) > 1:
        raise ValueError("only one packed parameter may occupy the group-name key")
    return {
        key: group_name if key in bare else f"{group_name}:{key}"
        for key in kernel.param_keys
    }


def conditioned_out_types() -> frozenset[str]:
    """Factor types whose 'out' edge is a conditioned DATA-only port."""
    return frozenset(n for n, k in KERNELS.items() if k.observed_out is not None)


def observation_families() -> frozenset[str]:
    """Legal DATA-only `VariableSpec.ef` tags: built-ins plus registered."""
    return ef.OBS_FAMILIES | frozenset(
        k.observed_out for k in KERNELS.values() if k.observed_out is not None
    )


def observation_validator(fam_tag: str) -> Callable | None:
    """The registered validator for one observation-family tag, if any."""
    for k in KERNELS.values():
        if k.observed_out == fam_tag:
            return k.validate_observation
    return None


def manifest(factor_types: Iterable[str]) -> dict[str, dict[str, str]]:
    """(impl, version) requirements for the *external* kernels among
    `factor_types`. Built-ins (`cffg.` namespace) are omitted: they ship with
    the package, and omitting them keeps existing template JSON and structure
    hashes byte-stable."""
    out: dict[str, dict[str, str]] = {}
    for t in sorted(set(factor_types)):
        k = KERNELS.get(t)
        if k is not None and not k.impl_id.startswith("cffg."):
            out[t] = {"impl": k.impl_id, "version": k.version}
    return out


# --- Built-in EF kernels ------------------------------------------------------
# The jnp math stays in cffg.efrules; imports are deferred into the callables
# so this module (used by host packing and core.validate) never
# imports JAX at module scope.


def _prior_pack(family: str, p_roles: tuple[str, str]):
    fam = ef.FAMILIES[family]

    def pack(t: Template, members, resolved) -> dict[str, np.ndarray]:
        """Stack per-member prior natural parameters {"eta": [M, 2]}. Priors
        must be proper — an improper prior makes every downstream belief and
        ledger term undefined, so it fails at pack time, not as runtime +inf."""
        etas = []
        for m in members:
            vals = []
            for role in p_roles:
                arr = resolved[t.factors[m].param_blobs[role]]
                if arr.size != 1:
                    raise ValueError(
                        f"factor {m!r}: parameter {role!r} must be a scalar, got "
                        f"shape {arr.shape}"
                    )
                vals.append(float(arr.reshape(())))
            if not all(v > 0 for v in vals):
                raise ValueError(
                    f"factor {m!r}: improper {family} prior {tuple(vals)}; "
                    "parameters must be > 0"
                )
            etas.append(fam.to_natural(*vals))
        return {"eta": np.stack(etas)}

    return pack


def _prior_message(inc, params, obs, mask):
    return params["eta"].astype(inc.dtype)[:, None, :]


def _prior_energy(family: str):
    def energy(inc, params, obs, mask):
        from cffg import efrules

        return efrules.prior_energy(
            efrules.JFAMILIES[family], inc[:, 0], params["eta"].astype(inc.dtype)
        )

    return energy


_PRIOR_HOSTILE = HostileInputs(
    sparse_support=(
        "provably N/A: EF beliefs have full support on the family domain; the "
        "only zero message is the vacuous eta=0"
    ),
    improper_messages=(
        "improper incoming sums make prior_energy +inf (loud), never NaN "
        "(efrules propriety guard)"
    ),
    float32="constant eta cast to the arena dtype; closed forms are dtype-polymorphic",
    scale="scalar nodes; member count only batches the leading axis",
)


def _obs_hostile(what: str) -> HostileInputs:
    return HostileInputs(
        sparse_support=(
            "provably N/A: the likelihood increment is a constant in T-space; "
            "no support pruning exists on EF edges"
        ),
        improper_messages=(
            f"improper rate/probability beliefs make {what} energy +inf (loud); "
            "mask 0 drops the node (vacuous message, energy telescopes)"
        ),
        float32="increment built from the observation row's dtype; no literals",
        scale="scalar observations; member count only batches the leading axis",
    )


def _poisson_message(inc, params, obs, mask):
    from cffg import efrules

    return efrules.poisson_likelihood_message(obs, mask)[:, None, :]


def _poisson_energy(inc, params, obs, mask):
    from cffg import efrules

    return efrules.poisson_obs_energy(inc[:, 0], obs, mask)


def _validate_poisson(value) -> float:
    val = float(value)
    if not (val >= 0 and val == int(val)):
        raise ValueError(f"Poisson counts are integers >= 0, got {value}")
    return val


def _bernoulli_message(inc, params, obs, mask):
    from cffg import efrules

    return efrules.bernoulli_likelihood_message(obs, mask)[:, None, :]


def _bernoulli_energy(inc, params, obs, mask):
    from cffg import efrules

    return efrules.bernoulli_obs_energy(inc[:, 0], obs, mask)


def _validate_bernoulli(value) -> float:
    val = float(value)
    if val not in (0.0, 1.0):
        raise ValueError(f"Bernoulli flips are 0 or 1, got {value}")
    return val


register_kernel(
    FactorKernel(
        factor_type=FACTOR_TYPES["gamma"],
        impl_id="cffg.ef.gamma",
        version="1.0.0",
        arena="ef",
        family="gamma",
        message_roles=("out",),
        edge_families={"out": "gamma"},
        message=_prior_message,
        energy=_prior_energy("gamma"),
        hostile=_PRIOR_HOSTILE,
        param_keys=("eta",),
        pack_params=_prior_pack("gamma", ("shape", "rate")),
    )
)

register_kernel(
    FactorKernel(
        factor_type=FACTOR_TYPES["beta"],
        impl_id="cffg.ef.beta",
        version="1.0.0",
        arena="ef",
        family="beta",
        message_roles=("out",),
        edge_families={"out": "beta"},
        message=_prior_message,
        energy=_prior_energy("beta"),
        hostile=_PRIOR_HOSTILE,
        param_keys=("eta",),
        pack_params=_prior_pack("beta", ("a", "b")),
    )
)

register_kernel(
    FactorKernel(
        factor_type=FACTOR_TYPES["poisson_obs"],
        impl_id="cffg.ef.poisson_obs",
        version="1.0.0",
        arena="ef",
        family="gamma",
        message_roles=("rate",),
        edge_families={"out": "poisson", "rate": "gamma"},
        message=_poisson_message,
        energy=_poisson_energy,
        hostile=_obs_hostile("Poisson"),
        observed_out="poisson",
        validate_observation=_validate_poisson,
    )
)

register_kernel(
    FactorKernel(
        factor_type=FACTOR_TYPES["bernoulli_obs"],
        impl_id="cffg.ef.bernoulli_obs",
        version="1.0.0",
        arena="ef",
        family="beta",
        message_roles=("prob",),
        edge_families={"out": "bernoulli", "prob": "beta"},
        message=_bernoulli_message,
        energy=_bernoulli_energy,
        hostile=_obs_hostile("Bernoulli"),
        observed_out="bernoulli",
        validate_observation=_validate_bernoulli,
    )
)

from cffg.discrete_kernels import install as _install_discrete

_install_discrete(
    register_kernel,
    FactorKernel,
    HostileInputs(
        sparse_support="Exact zeros retain NEG; empty support is infeasible.",
        improper_messages="Vacuous messages are neutral; nonfinite results diverge.",
        float32="Categorical algebra uses active-dtype support and normalization.",
        scale="Local cardinality padding only; tested at cardinality 128 and above.",
    ),
)
_BUILTIN_TRANSITION_KERNEL = KERNELS["transition_mixture"]

# A replacement registration must use its own executor, even under the same type name.
BUILTIN_MATRIX_CAT = KERNELS["matrix_cat"]

from cffg.gaussian_kernels import install as _install_gaussian

_install_gaussian(
    register_kernel,
    FactorKernel,
    HostileInputs(
        sparse_support="Provably N/A: continuous Gaussian support has no categorical log-zero states.",
        improper_messages="Vacuous messages are neutral; improper required beliefs report infinite energy and false propriety.",
        float32="Information-form rules and covariance validation use dtype-scaled guards.",
        scale="Local dimension padding only; tested at dimension100 and above.",
    ),
)

from cffg.gaussian_interval_kernels import install as _install_interval

_install_interval(
    register_kernel, FactorKernel,
    HostileInputs(
        sparse_support="Intersect hard bounds before projection. Singletons have zero continuous mass.",
        improper_messages="Defer neutral startup, require proper cavities and combined beliefs.",
        float32="Resolve endpoint widths before casting, integrate remote or narrow tilts locally.",
        scale="One scalar tilt per member, batched up to 500 sites.",
    ),
)

from cffg.nonlinear_kernels import install as _install_nonlinear

_install_nonlinear(
    register_kernel, FactorKernel,
    HostileInputs(
        sparse_support="N/A: positive-noise Gaussian conditional on continuous Gaussian edges.",
        improper_messages="Vacuous input has no anchor and sends neutral messages; improper required beliefs or nonfinite functions report failure and infinite energy.",
        float32="Propriety and symmetry use dtype and matrix scale; sigma-point covariance uses nonnegative residual outer products without a ridge.",
        scale="Only incident Gaussian matrices and member-batched parameters are stored; no whole-graph Jacobian.",
    ),
)

# Specialized inference methods can check the executable that a compiled
# model captured, even if the registry has since been overridden or restored.
BUILTIN_KERNELS = MappingProxyType(dict(KERNELS))


def needs_source_template(factor_types):
    """External pack/configure callbacks have a public contract over concrete IR records."""
    for name in factor_types:
        kernel = KERNELS.get(name)
        if kernel is not None and kernel is not BUILTIN_KERNELS.get(name):
            if kernel.pack_params is not None or getattr(kernel.binding, "configure", None) is not None:
                return True
    return False
