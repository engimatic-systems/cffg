"""Colony execution: many small graphs, one machine (ARCHITECTURE §5b).

Each instance owns a structure key, a State pytree and an optional PRNG cursor.
Engines are cached
by graph declarations and executable bindings. JAX specializes their programs
to numeric shapes and dtypes.
Ordinary iterative plans stack compatible states and run one vmapped
step-loop. Functional μ3 members use the host mixed-GFE controller per instance. Instances couple only through
the host (bind_data / read marginals), never by merging graphs.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np

from cffg.vm import run_results
from cffg.vm.bundle import LoadedBundle, load_bundle, save_bundle
from cffg.compiler.compile import _CompilationPlan, _IntervalCompilationPlan, _prepare_compilation
from cffg.compiler.plate_lowering import PlateInputs
from cffg.core.ir import Template
from cffg.core.plates import expanded_blob_refs
from cffg.core.serialize import structure_hash
from cffg.vm.engine import Engine, RunResult, State
from cffg.vm.iteration_tolerance import resolve_hardening, validate_damping
from cffg.vm.compiled_iteration import controller_for
from cffg.compiler.interval_plan import IntervalForest
from cffg.vm.readouts.selection import EdgeSelection
from cffg.compiler.resolution.contracts import ResolvedCompileData
from cffg.vm.runtime_types import _replace
from cffg.vm.runtime_types import RunStatus as RunStatus  # noqa: PLC0414


@dataclass
class _Instance:
    key: str  # structure hash
    state: State
    key_cursor: jax.Array | None = None
    bundle: LoadedBundle | None = None


def _batch_signature(state: State) -> tuple:
    """Stack only matching numerical layouts; values do not define a batch."""
    leaves, structure = jax.tree_util.tree_flatten(state)
    return structure, tuple((value.shape, value.dtype) for value in leaves)


def _declarations(template):
    # Serialization canonicalizes some declarations and erases source data.
    # Compare the actual graph declarations before trusting a hash bucket.
    return replace(
        template,
        factors={key: (replace(f, recurrence_tree=f.resolved_recurrence_tree(template.variables),
                               recurrence_owners=f.resolved_recurrence_owners(template.variables))
                       if f.type == "recurrence_link" else f)
                 for key, f in template.factors.items()},
        blobs={key: replace(ref, path="", init=()) for key, ref in template.blobs.items()},
        plates={key: replace(spec, fragment=_declarations(spec.fragment))
                for key, spec in template.plates.items()},
    )


def _same_learning_plans(current, previous):
    """Compare structural declarations, including any learned transition support."""
    if len(current) != len(previous):
        return False
    for a, b in zip(current, previous):
        if a.transition_support is not b.transition_support:
            if not np.array_equal(a.transition_support, b.transition_support):
                return False
            # Dataclass equality can compare the remaining fields once both
            # masks reference the same verified value.
            a = replace(a, transition_support=b.transition_support)
        if a != b:
            return False
    return True


def _providers():
    from cffg.core.ir import FACTOR_TYPES
    from cffg.kernels.registry import KERNELS
    from cffg.kernels.families import FAMILIES
    from cffg.kernels.mean_functions import MEAN_IMPLEMENTATIONS

    # Strong references make replacement detectable even when a callback is
    # re-registered with the same advertised implementation and version.
    return tuple((name, provider) for registry in
                 (FACTOR_TYPES, KERNELS, FAMILIES, MEAN_IMPLEMENTATIONS)
                 for name, provider in registry.items())


@dataclass(frozen=True)
class _SpawnStructure:
    key: str
    declarations: Template
    providers: tuple
    expanded: Template | PlateInputs
    plan: _CompilationPlan | _IntervalCompilationPlan
    resolved: ResolvedCompileData | IntervalForest
    x64: bool

    def matches(self, declarations, providers):
        return (
            len(self.providers) == len(providers)
            and all(a == b and x is y for (a, x), (b, y) in zip(self.providers, providers))
            and self.x64 == jax.config.x64_enabled
            and declarations == self.declarations
        )

    def resolve(self, incoming, arrays):
        template = (replace(self.expanded, blobs=expanded_blob_refs(incoming))
                    if incoming.plates else incoming)
        if not incoming.plates and isinstance(self.plan, _CompilationPlan) and self.plan.lowered_mixtures:
            template = replace(self.expanded, blobs=incoming.blobs)
        return self.plan.resolve(template, arrays, None, reuse=self.resolved)


class Colony:
    def __init__(self, *, schedule: str = "auto", cut_observed_data: bool = True, reserve=False):
        self.reserve = reserve
        self.cut_observed_data = cut_observed_data
        self.schedule = schedule
        self.engines: dict[str, Engine] = {}
        self.instances: dict[int, _Instance] = {}
        self._spawn_structures: dict[str, list[_SpawnStructure]] = {}
        self._next_id = 0
        self.last_results: dict[int, RunResult] = {}

    def spawn_bundle(self, path, *, observations=None, mu3_key=None):
        """Create an independent learner and install its live rows before solving."""
        bundle = path if isinstance(path, LoadedBundle) else load_bundle(path)
        if bundle.learnables is None:
            raise ValueError("bundle has no executable learning state")
        owned = replace(bundle, learnables=bundle.learnables.copy())
        return self.spawn(owned.template, owned.arrays, observations=observations,
                          mu3_key=mu3_key, _bundle=owned)

    def _bundle(self, iid):
        bundle = self.instances[iid].bundle
        if bundle is None:
            raise ValueError("this member was not spawned from a bundle")
        return bundle

    def learnables(self, iid):
        return self._bundle(iid).learnables

    def accumulate(self, iid, **selection):
        """Publish a member's learner and rows together, once per solved state."""
        inst = self.instances[iid]
        engine = self.engines[inst.key]
        result = self.last_results.get(iid)
        if result is None or result.state is not inst.state:
            raise ValueError("a fresh converged result is required before learning")
        candidate = self.learnables(iid).copy()
        candidate.accumulate(engine, result, **selection)
        updated = _replace(inst.state, params=candidate.write(engine, inst.state.params))
        inst.bundle = replace(inst.bundle, learnables=candidate)
        inst.state = updated

    def save_bundle(self, iid, path):
        bundle = self._bundle(iid)
        save_bundle(path, bundle.template, bundle.arrays, learnables=bundle.learnables)

    def spawn(
        self,
        template: Template,
        arrays: dict[str, np.ndarray],
        *,
        observations: dict[str, object] | None = None,
        mu3_key: jax.Array | None = None,
        _bundle: LoadedBundle | None = None,
    ) -> int:
        """Spawn a member, preparing its fixed μ3 particles from its explicit key."""
        fingerprint = structure_hash(template)
        declarations, providers = _declarations(template), _providers()
        bucket = self._spawn_structures.get(fingerprint, ())
        matching = [
            entry for entry in bucket
            if entry.key in self.engines and entry.matches(declarations, providers)
        ]
        cached = matching[0] if matching else None
        new = None
        if cached is None:
            expanded, plan = _prepare_compilation(template, "sum")
            options = {"reserved_shapes": True} if self.reserve is not False and hasattr(plan, "registered") else {}
            data = plan.resolve(expanded, arrays, None, **options)
            arena = plan.assemble(data, reserve=self.reserve)
            key = fingerprint if not bucket else f"{fingerprint}:{len(bucket)}"
            new = _SpawnStructure(
                key, deepcopy(declarations), providers, deepcopy(expanded),
                plan, data, jax.config.x64_enabled,
            )
            engine = Engine(arena, schedule=self.schedule, cut_observed_data=self.cut_observed_data)
        else:
            data = cached.resolve(template, arrays)
            compatible = next(
                (entry for entry in matching
                 if _same_learning_plans(data.learn_plans, entry.resolved.learn_plans)), None
            )
            if compatible is None:
                # Learning schemas are part of the executable even when a
                # custom packer admits another valid numeric source shape.
                key = f"{fingerprint}:{len(bucket)}"
                new = replace(cached, key=key, resolved=data, x64=jax.config.x64_enabled)
                engine = Engine(cached.plan.assemble(data, reserve=self.reserve), schedule=self.schedule, cut_observed_data=self.cut_observed_data)
            else:
                key, engine = compatible.key, self.engines[compatible.key]

        if engine.arena.mu3_groups and mu3_key is None:
            raise ValueError(
                "Colony mu3 evaluators require per-instance explicit PRNG keys via mu3_key"
            )
        if isinstance(data, IntervalForest):
            state = engine.init_from_arena(data)
        else:
            params = (data.log_params if engine.arena.reservation is not None else
                      {name: jnp.asarray(value) for name, value in data.log_params.items()})
            state = engine._init_state_with_params(params)
        if _bundle is not None and _bundle.learnables.plans:
            state = _replace(state, params=_bundle.learnables.write(engine, state.params))
        if observations:
            state = engine.bind_data(state, observations)
        if engine.arena.mu3_groups:
            state, mu3_key = engine.prepare_mu3(state, mu3_key)
        if new is not None:
            self.engines[key] = engine
            self._spawn_structures.setdefault(fingerprint, []).append(new)
        iid = self._next_id
        self._next_id += 1
        self.instances[iid] = _Instance(key, state, mu3_key, _bundle)
        return iid

    def kill(self, iid: int) -> None:
        del self.instances[iid]
        self.last_results.pop(iid, None)

    def bind(self, iid: int, observations: dict[str, object]) -> None:
        """Apply Engine.bind_data's partial update to this instance only."""
        inst = self.instances[iid]
        inst.state = self.engines[inst.key].bind_data(inst.state, observations)

    def mu3_key_cursor(self, iid: int) -> jax.Array | None:
        """Return the member's next key. Deterministic members leave their key untouched."""
        return self.instances[iid].key_cursor

    def refresh_mu3(self, iid: int) -> jax.Array | None:
        """Draw a new particle set and advance only this member's cursor."""
        inst = self.instances[iid]
        engine = self.engines[inst.key]
        if engine.arena.mu3_groups:
            inst.state, inst.key_cursor = engine.prepare_mu3(inst.state, inst.key_cursor)
            self.last_results.pop(iid, None)
        return inst.key_cursor

    def mu3_diagnostics(self, iid: int) -> dict:
        """Read this member's weighted moments, ESS and per-evaluator status."""
        inst = self.instances[iid]
        return self.engines[inst.key].mu3_diagnostics(inst.state)

    def run(
        self, n_iters: int, *, damp: float = 0.0, tol: float | None = None,
        harden_last: int | None = None,
        outer_solver: str = "auto", compute_root_gradient: bool = False,
    ) -> dict[int, RunResult]:
        """Run each structure batch and return one truthful result per instance.

        Publish state and result changes only after all groups finish.
        A returned numerical failure belongs to its member. An exception
        rejects the request for the entire population.

        DELTA edges harden for the final n_iters // 2 sweeps by default.
        Set harden_last=n_iters for immediate hardening or zero for soft decisions.
        Ordinary iterative rule evaluation remains vmapped. Exact schedules
        reuse Engine's per-instance propagation and certification. Termination
        is tracked independently for each member. Mixed GFE uses the host trust
        controller by default. Select ``outer_solver="compiled_trust_region"``
        to batch deterministic fixed-support phases across compatible members.
        """
        validate_damping(damp)
        if n_iters < 0:
            raise ValueError("n_iters must be non-negative")
        if outer_solver not in ("auto", "trust_region", "compiled_trust_region"):
            raise ValueError("Colony outer_solver must be 'auto', 'trust_region', or 'compiled_trust_region'")
        resolve_hardening(n_iters, harden_last, False)
        by_key: dict[tuple, list[int]] = {}
        for iid, inst in self.instances.items():
            if outer_solver == "compiled_trust_region" and self.engines[inst.key].arena.mu3_groups:
                raise ValueError("compiled_trust_region requires deterministic GFE; Colony has a mu3 member")
            engine = self.engines[inst.key]
            hubs = getattr(engine, "_observed_hubs", None)
            mask = hubs.mask(inst.state) if hubs is not None and n_iters and damp == 0 else ()
            by_key.setdefault((inst.key, _batch_signature(inst.state), mask), []).append(iid)

        staged: dict[int, RunResult] = {}
        for (key, _signature, mask), iids in by_key.items():
            engine = self.engines[key]
            states = [self.instances[i].state for i in iids]
            if isinstance(engine.arena, IntervalForest):
                results = engine.run_batch(states, n_iters, tol=tol, damp=damp, outer_solver=outer_solver)
                staged.update(zip(iids, results, strict=True))
                continue
            hard = resolve_hardening(n_iters, harden_last, len(engine.arena.delta_pairs) > 0)
            if (engine.arena.gfe_groups or engine.arena.gfe_tm_groups
                    or engine.arena.hybrid_gfe_groups or engine.has_adaptive_gaussian):
                if damp != 0.0:
                    raise ValueError(
                        "damp does not apply to mixed-GFE trust-region "
                        "inference"
                    )
                batch_trust = (
                    outer_solver == "compiled_trust_region"
                    and not (engine.has_adaptive_gaussian or engine.arena.mu3_groups)
                    and not engine._can_run_exact(n_iters, damp, hard)
                )
                if batch_trust:
                    results = engine._run_outer_batch(
                        states, n_iters, tol=tol, compute_root_gradient=compute_root_gradient,
                        harden_last=hard,
                    )
                else:
                    results = [
                        engine.run(state, n_iters, tol=tol, harden_last=hard,
                                   outer_solver=outer_solver, compute_root_gradient=compute_root_gradient)
                        for state in states
                    ]
                staged.update(zip(iids, results, strict=True))
                continue
            if (len(states) == 1 or engine._can_run_exact(n_iters, damp, hard)
                    or (mask and engine._observed_hubs.for_mask(mask) is not None)):
                for iid, state in zip(iids, states, strict=True):
                    staged[iid] = engine.run(
                        state, n_iters, tol=tol, damp=damp, harden_last=hard
                    )
                continue
            states = [engine._prepare_message_support(state, n_iters) for state in states]
            outcomes = controller_for(engine).run_batch(
                states, n_iters=n_iters, damp=damp, tol=tol,
                harden_last=hard,
            )
            for iid, outcome in zip(iids, outcomes, strict=True):
                result = run_results.finalize_iteration(outcome, factor_names=engine._failure_names)
                staged[iid] = engine._finalize_messages(result, zero_budget=n_iters == 0)

        ordered = {iid: staged[iid] for iid in self.instances}
        for iid, result in ordered.items():
            self.instances[iid].state = result.state
        self.last_results.update(ordered)
        return ordered

    def marginals(self, iid: int, edges: EdgeSelection = None) -> dict[str, np.ndarray]:
        inst = self.instances[iid]
        return self.engines[inst.key].marginals(inst.state, edges=edges)

    def interval_marginals(self, iid: int, edges: EdgeSelection = None):
        inst = self.instances[iid]
        return self.engines[inst.key].interval_marginals(inst.state, edges=edges)

    def gaussian_marginals(
        self, iid: int, edges: EdgeSelection = None,
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        inst = self.instances[iid]
        return self.engines[inst.key].gaussian_marginals(inst.state, edges=edges)

    def __len__(self) -> int:
        return len(self.instances)
