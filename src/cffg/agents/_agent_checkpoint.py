"""Versioned, atomic persistence for :class:`cffg.agents.agent.RollingAgent`."""

from __future__ import annotations

from copy import copy
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from cffg.agents import _boundary
from cffg.agents._rolling import GoalCounts, RollingDecision, _Pending
from cffg.agents._agent_mu3 import (
    PlanningRuntime,
    checkpoint_runtime,
    prepared_inputs_match,
    restore_runtime,
)
from cffg.agents._constraint_checkpoint import legacy_constraint_keys
from cffg.compiler.resolution.sources import resolve_arrays
from cffg.kernels.packing import _log_of
from cffg.kernels.neural_artifacts import array_digest, write_snapshot
from cffg.core.ir import AgentSpec, Template
from cffg.vm.engine import _replace
from cffg.vm.learn import Learnables
from cffg.vm.params import with_log_priors
from cffg.vm.ticks import resume_learning
from cffg.vm.learning_checkpoint import CHECKPOINT_MANIFEST_KEY
from cffg.kernels.learning_schema import PERSISTENT_MANIFEST_KEY

if TYPE_CHECKING:
    from cffg.agents.agent import RollingAgent


_CHECKPOINT_VERSION = 1
_AGENT_V1_VERSION = 1
_LEGACY_KEYS = {"counts": "A", "b_counts": "B"}
_CORE_FIELDS = {
    "checkpoint_version",
    "checkpoint_fields",
    "agent:mode",
    "plan_structure_hash",
    "filter_structure_hash",
    "plan_parameter_hash",
    "filter_parameter_hash",
    "horizon",
    "damp",
    "n_sweeps",
    "select",
    "jax_enable_x64",
    "tick",
    "episode_tick",
    "rng_state",
}
_MU3_CONFIG_FIELDS = {
    "mu3_samples",
    "mu3_min_ess_fraction",
    "mu3_refresh",
}
_AGENT_V1_CORE_FIELDS = {
    "agent:version",
    "agent:mode",
    "tick",
    "episode_tick",
    "rng_state",
}


def checkpoint_agent(agent: RollingAgent, path: str | Path) -> None:
    """Write one exact physical-field manifest and all continuation state."""
    mode = _agent_mode(agent)
    data = {
        "checkpoint_version": np.asarray(2 if agent._named_feedback else _CHECKPOINT_VERSION),
        "agent:mode": np.asarray(mode),
        "plan_structure_hash": np.asarray(agent._plan_structure_hash),
        "filter_structure_hash": np.asarray(agent._filter_structure_hash),
        "plan_parameter_hash": np.asarray(agent._plan_parameter_hash),
        "filter_parameter_hash": np.asarray(agent._filter_parameter_hash),
        "horizon": np.asarray(int(agent.horizon)),
        "damp": np.asarray(float(agent.damp)),
        "n_sweeps": np.asarray(int(agent.n_sweeps)),
        "select": np.asarray(str(agent.select)),
        "jax_enable_x64": np.asarray(agent._jax_enable_x64),
        "tick": np.asarray(agent.tick),
        "episode_tick": np.asarray(agent.episode_tick),
        "rng_state": np.asarray(json.dumps(agent.rng.bit_generator.state)),
    }
    if agent._clock is not None:
        data["rolling:cursor"] = np.asarray(json.dumps(agent.cursor.checkpoint(agent._clock)))
        data["rolling:request"] = np.asarray(json.dumps(agent._request))
        data["rolling:energy"] = np.asarray(json.dumps(agent.filter_energy, allow_nan=False))
    if agent._named_feedback:
        data["rolling:program"] = np.asarray(
            json.dumps(
                {
                    "bindings": agent._feedback.identity,
                    "goals": sorted(agent._goals.goals),
                    "base_parameters": agent._rolling_base_hash,
                    "progress": agent._progress.state_dict(),
                    "planned_from": agent._plan_progress.state_dict(),
                    "last_episode": (
                        None
                        if agent._last_progress is None
                        else agent._last_progress.state_dict()
                    ),
                },
                allow_nan=False,
            )
        )
    if agent._has_legacy_belief:
        data["belief"] = agent.belief
    else:
        for name, belief in agent.beliefs.items():
            data[f"belief:{name}"] = belief
    for name, alpha in agent.learnables.state_dict().items():
        data[f"learn:{name}"] = alpha
    for name, alpha in agent.goal_priors.items():
        data[f"goal:prior:{name}"] = alpha
    for name, alpha in (agent._pending_goal_priors or {}).items():
        data[f"goal:pending:{name}"] = alpha
    if mode == "functional_mu3":
        data.update(
            {
                "mu3_samples": np.asarray(int(agent.plan.mu3_samples)),
                "mu3_min_ess_fraction": np.asarray(
                    float(agent.plan.mu3_min_ess_fraction)
                ),
                "mu3_refresh": np.asarray(agent._planning.refresh_policy),
            }
        )
        checkpoint_runtime(
            data,
            agent.plan,
            agent._planning,
            n_iters=agent.n_sweeps,
            tol=1e-10,
            run_options=agent._planning_run_options(),
        )
    _seal_proposal(agent, data)
    data["checkpoint_fields"] = np.asarray(
        json.dumps(sorted((*data, "checkpoint_fields")))
    )
    probe = copy(agent)
    probe.rng = np.random.default_rng(0)
    probe.learnables = agent.learnables.copy()
    write_snapshot(path, data, verify=lambda staged: restore_agent(probe, staged))


def restore_agent(agent: RollingAgent, path: str | Path) -> None:
    """Stage and validate every component before mutating ``agent``."""
    data = _read_snapshot(path)
    fields = set(data)
    version = (
        None
        if "checkpoint_version" not in data
        else _checkpoint_int(data["checkpoint_version"], "checkpoint_version")
    )

    target = agent
    if agent._named_feedback != (version == 2):
        raise ValueError(
            "checkpoint has an incompatible rolling goal or binding program"
        )
    if version == 2:
        program = _checkpoint_json(data.get("rolling:program"), "rolling:program")
        if (
            not isinstance(program, dict)
            or set(program)
            != {
                "bindings",
                "goals",
                "base_parameters",
                "progress",
                "planned_from",
                "last_episode",
            }
            or program["bindings"] != agent._feedback.identity
            or not _matches_base(agent, program["base_parameters"])
            or program["goals"] != sorted(agent._goals.goals)
        ):
            raise ValueError("checkpoint rolling binding or goal identity differs")
        # Functional checkpoints contain the solver state of the last *planned*
        # layout, even after subsequent feedback has advanced the real prefix.
        agent = copy(target)
        agent._progress = agent._progress.restored(program["progress"])
        agent._plan_progress = agent._progress.restored(program["planned_from"])
        agent._last_progress = (
            None
            if program["last_episode"] is None
            else agent._progress.restored(program["last_episode"])
        )
        if (
            agent._last_progress is not None
            and not program["last_episode"]["closed"]
        ):
            raise ValueError("previous episode checkpoint is still open")
        layout = agent._goals.layout(agent._plan_progress)
        if layout != agent._layout:
            agent.plan = agent._engine_for_progress(agent._plan_progress, layout)
            agent._layout = layout

    if version is None and "agent:version" in fields:
        staged_runtime = _validate_agent_v1_envelope(agent, data, fields)
    elif version is None:
        if _agent_mode(agent) == "functional_mu3":
            raise ValueError(
                "legacy checkpoint cannot restore a functional mu3 agent: "
                "the checkpoint has no versioned stochastic runtime"
            )
        _validate_legacy_fields(fields)
        staged_runtime = PlanningRuntime(None, agent._planning.refresh_policy)
    elif version in (_CHECKPOINT_VERSION, 2):
        staged_runtime = _validate_versioned_envelope(agent, data, fields)
    else:
        raise ValueError(
            f"checkpoint version {version} is not supported; "
            f"expected {_CHECKPOINT_VERSION}"
        )

    staged_beliefs = _restore_beliefs(agent, data, fields)
    staged_tick = _checkpoint_int(data["tick"], "tick")
    staged_episode_tick = (
        _checkpoint_int(data["episode_tick"], "episode_tick")
        if "episode_tick" in fields
        else staged_tick
    )
    if staged_tick < 0 or not 0 <= staged_episode_tick <= staged_tick:
        raise ValueError(
            f"checkpoint cadence is invalid: tick={staged_tick}, "
            f"episode_tick={staged_episode_tick}"
        )

    request = record = energy = None
    if agent._clock is not None:
        record = _checkpoint_json(data.get("rolling:cursor"), "rolling:cursor")
        request, energy = _restore_feedback(agent, data)
    cursor = agent._restore_cursor(staged_tick, staged_episode_tick, record)
    boundary = (_checkpoint_json(data["rolling:boundary"], "rolling:boundary")
                if "rolling:boundary" in fields else None)
    cursor, receipt = _boundary.restore(agent, cursor, boundary)
    if agent._clock is None and receipt.evidence is not None:
        energy = receipt.evidence.total
    if agent._named_feedback and (
        agent._progress.ticks != staged_episode_tick
        or agent._plan_progress.ticks > staged_tick
    ):
        raise ValueError("checkpoint goal clock differs from agent cadence")
    if (
        agent._named_feedback
        and agent._last_progress is not None
        and agent._last_progress.ticks > staged_tick - staged_episode_tick
    ):
        raise ValueError("checkpoint previous episode exceeds the committed clock")

    if agent._named_feedback:
        agent._progress = agent._progress.restored(program["progress"], cursor=cursor)
    staged_rng = agent.rng.bit_generator.state
    if "rng_state" in fields:
        staged_rng = _restore_rng(data).bit_generator.state
    elif agent.select != "map":
        raise KeyError("legacy checkpoint has no RNG state for stochastic selection")

    learnable_state = _restore_learnable_fields(agent, data, fields)
    probe_learnables = agent.learnables.copy()
    probe_learnables.load_state_dict(learnable_state, exact=True)
    if cursor.phase.deferred:
        resume_learning(probe_learnables, cursor)
    restored_goal, pending = _restore_goals(agent, data, fields)
    proposal = _restore_proposal(agent, data, cursor, request)
    if proposal and agent._progress is not None and agent._progress.closed:
        raise ValueError("closed episode contains a pending decision")

    if (
        _agent_mode(agent) == "functional_mu3"
        and staged_runtime.result is not None
        and not staged_runtime.run_required
    ):
        expected = _planning_inputs(
            agent, probe_learnables, staged_beliefs, restored_goal
        )
        if not prepared_inputs_match(
            agent.plan, expected, staged_runtime.result.state
        ):
            raise ValueError(
                "functional checkpoint planning state is stale for its "
                "beliefs or learnable posterior"
            )

    if version == 2:
        for name in (
            "_progress",
            "_plan_progress",
            "_last_progress",
            "plan",
            "_layout",
        ):
            setattr(target, name, getattr(agent, name))
        agent = target
    agent._receipt, agent._boundary_result = receipt, None
    agent.beliefs = staged_beliefs
    agent._cursor, agent._pending, agent.filter_energy = cursor, proposal, energy
    agent.rng.bit_generator.state = staged_rng
    agent.learnables.params = {
        name: {key: value.copy() for key, value in params.items()}
        for name, params in probe_learnables.params.items()
    }
    agent._goal_counts = GoalCounts(restored_goal, pending or None)
    agent._planning = staged_runtime
    agent._last_filter_result = None


def _read_snapshot(path):
    with np.load(path, allow_pickle=False) as archive:
        archive_fields = list(archive.files)
        if len(archive_fields) != len(set(archive_fields)):
            raise KeyError("checkpoint contains duplicate array names")
        data = {key: archive[key].copy() for key in archive_fields}
    return data


def _restore_rng(data):
    rng_state = _checkpoint_json(data["rng_state"], "rng_state")
    candidate_rng = np.random.default_rng(0)
    try:
        candidate_rng.bit_generator.state = rng_state
    except (KeyError, OverflowError, TypeError, ValueError) as error:
        raise ValueError(
            "checkpoint field 'rng_state' is not a valid bit-generator state"
        ) from error
    return candidate_rng


def _restore_feedback(agent, data):
    request = _checkpoint_json(data.get("rolling:request"), "rolling:request")
    energy = _checkpoint_json(data.get("rolling:energy"), "rolling:energy")
    if energy is not None and (type(energy) is not float or not np.isfinite(energy)):
        raise ValueError("invalid rolling filter energy")
    if request is not None and (type(request) is not int or not 0 <= request < agent.n_ctrl):
        raise ValueError("invalid staged rolling request")
    return request, energy


def _seal_proposal(agent, data, *, always=False):
    data["rolling:boundary"] = np.asarray(json.dumps(_boundary.checkpoint(agent), allow_nan=False))
    if agent._pending is not None:
        data["rolling:proposal"] = _proposal_record(agent._pending)
    if agent._pending is not None or always:
        data["rolling:digest"] = np.asarray(array_digest(data))


def _proposal_record(pending):
    d = pending.decision
    q = d.probabilities
    record = dict(
        tick=d.tick, command=d.command, energy=d.free_energy, planner=d.planner, held=d.held,
        probabilities=None if q is None else q.tolist(), dtype=None if q is None else q.dtype.name,
        feedback=pending.feedback, execution=pending.execution,
        goals={name: x.tolist() for name, x in (pending.goals or {}).items()},
    )
    return np.asarray(json.dumps(record, allow_nan=False))


def _check_digest(data):
    payload = {k: v for k, v in data.items() if k not in ("rolling:digest", "checkpoint_fields")}
    if _checkpoint_string(data["rolling:digest"], "rolling:digest") != array_digest(payload):
        raise ValueError("incompatible pending proposal digest")


def _restore_proposal(agent, data, cursor, request):
    if "rolling:digest" in data or "rolling:proposal" in data:
        _check_digest(data)
    held = not cursor.can_renew(agent._clock)
    if held and request is not None:
        expected = (agent._clock.gate.index(cursor.execution.applied) if agent._clock.gate
                    else int(cursor.execution.primitive))
        if expected != request:
            raise ValueError("pending hold disagrees with previous execution")
    if "rolling:proposal" not in data:
        # Early clocked checkpoints carried only the selected action, without a score.
        if request is None:
            return None
        return _Pending("", RollingDecision(cursor.tick, request, None, held=held, planner="legacy"))
    p = _checkpoint_json(data["rolling:proposal"], "rolling:proposal")
    if not isinstance(p, dict) or set(p) != {
        "tick", "command", "energy", "planner", "held", "probabilities",
        "dtype", "feedback", "execution", "goals",
    }:
        raise ValueError("invalid pending proposal fields")
    action, energy, planner = p["command"], p["energy"], p["planner"]
    if (type(p["tick"]) is not int or p["tick"] != cursor.tick or p["held"] is not held
            or type(action) is not int or not 0 <= action < agent.n_ctrl
            or (agent._clock is not None and action != request)):
        raise ValueError("invalid pending proposal cadence or action")
    goals = {}
    q = None
    if held or planner == "legacy":
        if (agent._clock is None or planner not in ("bp", "legacy") or energy is not None
                or p["dtype"] is not None or p["probabilities"] is not None or p["goals"] != {}):
            raise ValueError("invalid score on a held or legacy command")
    else:
        expected = "gfe" if agent.plan.has_gfe else "bp"
        if (planner != expected or type(energy) is not float or not np.isfinite(energy)
                or p["dtype"] not in ("float32", "float64")):
            raise ValueError("invalid categorical proposal objective")
        q = np.asarray(p["probabilities"], dtype=p["dtype"])
        if (q.shape != (agent.n_ctrl,) or not np.isfinite(q).all() or np.any(q < 0)
                or abs(q.sum() - 1) > 16 * q.size * np.finfo(q.dtype).eps
                or q[action] <= 0 or (agent.select == "map" and q[action] != q.max())):
            raise ValueError("invalid pending categorical probabilities")
        if not isinstance(p["goals"], dict) or p["goals"].keys() != agent.goal_priors.keys():
            raise ValueError("invalid proposed learned-goal inventory")
        # JSON erases the planning dtype, which is part of the boundary digest.
        for name, value in p["goals"].items():
            counts = _check_goal_counts(value, name, agent.goal_priors[name].shape)
            with np.errstate(over="ignore", under="ignore"):
                goals[name] = counts.astype(q.dtype)
            if not np.array_equal(goals[name], counts):
                raise ValueError(f"invalid proposed learned-goal precision for {name!r}")
    decision = RollingDecision(cursor.tick, action, energy, probabilities=q, held=held, planner=planner)
    return _Pending("", decision, p["feedback"], p["execution"], goals or None)


def _matches_base(agent, saved):
    if saved == agent._rolling_base_hash:
        return True
    # Early v2 programs also hashed the replaceable learned preference seeds.
    base = agent._goals.base
    return bool(agent.goal_priors) and saved == static_parameter_hash(
        base, agent._goals.arrays, base.agent, goal_priors=set()
    )


def static_parameter_hash(
    template: Template,
    arrays: dict[str, np.ndarray],
    spec: AgentSpec,
    *,
    goal_priors: set[str],
) -> str:
    """Hash grounded parameters that checkpoint state does not replace."""
    resolved = resolve_arrays(template, arrays, None)
    fully_dynamic_blobs = {
        blob
        for learnable in template.learnables.values()
        for blob in learnable.blobs
    }
    dynamic_factors = {binding.prior for binding in spec.beliefs} | goal_priors
    readers = {
        blob: {
            factor.name
            for factor in template.factors.values()
            if blob in factor.param_blobs.values()
        }
        for blob in resolved
    }

    digest = hashlib.sha256()
    for name in sorted(resolved):
        if name in fully_dynamic_blobs or readers[name] <= dynamic_factors:
            continue
        value = np.ascontiguousarray(resolved[name])
        if value.dtype.hasobject:
            raise TypeError(f"parameter blob {name!r} cannot have object dtype")
        metadata = json.dumps(
            [name, value.dtype.str, list(value.shape)], separators=(",", ":")
        ).encode()
        raw = value.tobytes(order="C")
        digest.update(len(metadata).to_bytes(8, "big"))
        digest.update(metadata)
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()


def check_belief(
    value: np.ndarray,
    label: str,
    *,
    expected_shape: tuple[int, ...] | None = None,
    normalized: bool = False,
) -> np.ndarray:
    """Validate categorical mass while preserving checkpoint bits exactly."""
    value = np.asarray(value)
    if value.ndim != 1:
        raise ValueError(f"{label} must be a 1-D categorical belief, got {value.shape}")
    if expected_shape is not None and value.shape != expected_shape:
        raise ValueError(f"{label} shape {value.shape} != {expected_shape}")
    if not np.all(np.isfinite(value)) or np.any(value < 0):
        raise ValueError(f"{label} must be finite and non-negative")
    total = value.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError(f"{label} must have positive finite mass")
    if normalized:
        real_dtype = value.dtype if np.issubdtype(value.dtype, np.floating) else float
        tolerance = np.finfo(real_dtype).eps * max(8, value.size * 4)
        if abs(float(total) - 1.0) > tolerance:
            raise ValueError(f"{label} must sum to one within dtype precision")
    return value.copy()


def _validate_versioned_envelope(
    agent: RollingAgent,
    data: dict[str, np.ndarray],
    fields: set[str],
) -> PlanningRuntime:
    manifest = _checkpoint_json(data.get("checkpoint_fields"), "checkpoint_fields")
    if (
        not isinstance(manifest, list)
        or any(not isinstance(field, str) for field in manifest)
        or len(manifest) != len(set(manifest))
        or set(manifest) != fields
    ):
        raise KeyError("checkpoint field manifest does not match its arrays")

    mode = _checkpoint_string(data.get("agent:mode"), "agent:mode")
    expected_mode = _agent_mode(agent)
    if mode != expected_mode:
        raise ValueError(f"{mode} checkpoint cannot restore a {expected_mode} agent")

    belief_fields = (
        {"belief"}
        if agent._has_legacy_belief
        else {f"belief:{name}" for name in agent.beliefs}
    )
    learn_fields = _learnable_inventory(agent, fields)
    goal_fields = {f"goal:prior:{name}" for name in agent.goal_priors}
    pending_fields = {f"goal:pending:{name}" for name in agent.goal_priors}
    required = _CORE_FIELDS | belief_fields | learn_fields | goal_fields
    if "rolling:boundary" in fields:
        required.add("rolling:boundary")
    if "rolling:proposal" in fields:
        required.update({"rolling:proposal", "rolling:digest"})
    if agent._clock is not None:
        required.update({"rolling:cursor", "rolling:request", "rolling:energy"})
    if agent._named_feedback:
        required.add("rolling:program")
    if mode == "functional_mu3":
        required |= _MU3_CONFIG_FIELDS | {"mu3:metadata"}
    missing = sorted(required - fields)
    unknown = sorted(
        field
        for field in fields - required - pending_fields
        if mode != "functional_mu3" or not field.startswith("mu3:")
    )
    if missing:
        raise KeyError(f"checkpoint is missing required fields {missing}")
    if unknown:
        raise KeyError(f"unknown checkpoint fields {unknown}")

    for label, expected in (
        ("plan", agent._plan_structure_hash),
        ("filter", agent._filter_structure_hash),
    ):
        actual = _checkpoint_string(
            data[f"{label}_structure_hash"], f"{label}_structure_hash"
        )
        legacy = getattr(agent, f"_legacy_{label}_structure_hash")
        if actual != expected and not (
            f"learn:{PERSISTENT_MANIFEST_KEY}" not in fields and actual == legacy
        ):
            raise ValueError(
                f"checkpoint {label} structure mismatch: {actual!r} != {expected!r}"
            )
    for label, expected in (
        ("plan", agent._plan_parameter_hash),
        ("filter", agent._filter_parameter_hash),
    ):
        actual = _checkpoint_string(
            data[f"{label}_parameter_hash"], f"{label}_parameter_hash"
        )
        if actual != expected:
            raise ValueError(
                f"checkpoint {label} parameter mismatch: {actual!r} != {expected!r}"
            )

    configuration = {
        "horizon": _checkpoint_int(data["horizon"], "horizon"),
        "damp": _checkpoint_float(data["damp"], "damp"),
        "n_sweeps": _checkpoint_int(data["n_sweeps"], "n_sweeps"),
        "select": _checkpoint_string(data["select"], "select"),
        "jax_enable_x64": _checkpoint_bool(data["jax_enable_x64"], "jax_enable_x64"),
    }
    expected_configuration = {
        "horizon": agent.horizon,
        "damp": agent.damp,
        "n_sweeps": agent.n_sweeps,
        "select": agent.select,
        "jax_enable_x64": agent._jax_enable_x64,
    }
    if mode == "functional_mu3":
        configuration.update(
            {
                "mu3_samples": _checkpoint_int(data["mu3_samples"], "mu3_samples"),
                "mu3_min_ess_fraction": _checkpoint_float(
                    data["mu3_min_ess_fraction"], "mu3_min_ess_fraction"
                ),
                "mu3_refresh": _checkpoint_string(data["mu3_refresh"], "mu3_refresh"),
            }
        )
        expected_configuration.update(
            {
                "mu3_samples": agent.plan.mu3_samples,
                "mu3_min_ess_fraction": agent.plan.mu3_min_ess_fraction,
                "mu3_refresh": agent._planning.refresh_policy,
            }
        )
    mismatches = {
        name: (configuration[name], expected_configuration[name])
        for name in configuration
        if configuration[name] != expected_configuration[name]
    }
    if mismatches:
        details = ", ".join(
            f"{name}={actual!r} (expected {expected!r})"
            for name, (actual, expected) in mismatches.items()
        )
        raise ValueError(f"checkpoint runtime configuration mismatch: {details}")

    if mode != "functional_mu3":
        return PlanningRuntime(None, agent._planning.refresh_policy)
    runtime = restore_runtime(
        data,
        agent.plan,
        n_iters=agent.n_sweeps,
        tol=1e-10,
        run_options=agent._planning_run_options(),
        refresh_policy=agent._planning.refresh_policy,
    )
    expected_mu3: dict[str, np.ndarray] = {}
    checkpoint_runtime(
        expected_mu3,
        agent.plan,
        runtime,
        n_iters=agent.n_sweeps,
        tol=1e-10,
        run_options=agent._planning_run_options(),
    )
    actual_mu3_fields = {field for field in fields if field.startswith("mu3:")}
    if runtime.result is not None:
        reconstructed = legacy_constraint_keys(
            data,
            _checkpoint_json(data["mu3:state:metadata"], "mu3:state:metadata"),
            runtime.result.state.params.keys(),
            {plan.parameter_key for plan in agent.plan.arena.constraint_groups
             if plan.parameter_key is not None},
        )
        actual_mu3_fields |= {f"mu3:state:param:{key}" for key in reconstructed}
    if actual_mu3_fields != set(expected_mu3):
        raise KeyError(
            "functional checkpoint field inventory does not match its metadata"
        )
    return runtime


def _validate_agent_v1_envelope(
    agent: RollingAgent,
    data: dict[str, np.ndarray],
    fields: set[str],
) -> PlanningRuntime:
    """Migrate the `agent:version=1` envelope emitted before strict identity."""
    version = _checkpoint_int(data["agent:version"], "agent:version")
    if version != _AGENT_V1_VERSION:
        raise ValueError(
            f"RollingAgent checkpoint version {version} is not supported; "
            f"expected {_AGENT_V1_VERSION}"
        )

    mode = _checkpoint_string(data.get("agent:mode"), "agent:mode")
    expected_mode = _agent_mode(agent)
    if mode != expected_mode:
        raise ValueError(f"{mode} checkpoint cannot restore a {expected_mode} agent")

    belief_fields = (
        {"belief"}
        if agent._has_legacy_belief
        else {f"belief:{name}" for name in agent.beliefs}
    )
    learn_fields = _learnable_inventory(agent, fields)
    goal_fields = {f"goal:prior:{name}" for name in agent.goal_priors}
    pending_fields = {f"goal:pending:{name}" for name in agent.goal_priors}
    required = _AGENT_V1_CORE_FIELDS | belief_fields | learn_fields | goal_fields
    if mode == "functional_mu3":
        required.add("mu3:metadata")
    missing = sorted(required - fields)
    unknown = sorted(
        field
        for field in fields - required - pending_fields
        if mode != "functional_mu3" or not field.startswith("mu3:")
    )
    if missing:
        raise KeyError(f"agent version 1 checkpoint is missing fields {missing}")
    if unknown:
        raise KeyError(f"agent version 1 checkpoint has unknown fields {unknown}")

    if mode != "functional_mu3":
        return PlanningRuntime(None, agent._planning.refresh_policy)
    return restore_runtime(
        data,
        agent.plan,
        n_iters=agent.n_sweeps,
        tol=1e-10,
        run_options=agent._planning_run_options(),
        refresh_policy=agent._planning.refresh_policy,
    )


def _validate_legacy_fields(fields: set[str]) -> None:
    unknown = sorted(
        field
        for field in fields
        if field not in {"tick", "episode_tick", "rng_state", "belief", *_LEGACY_KEYS}
        and not field.startswith(("belief:", "learn:", "goal:prior:", "goal:pending:"))
    )
    if unknown:
        raise KeyError(f"unknown legacy checkpoint fields {unknown}")


def _restore_beliefs(
    agent: RollingAgent, data: dict[str, np.ndarray], fields: set[str]
) -> dict[str, np.ndarray]:
    named = {field for field in fields if field.startswith("belief:")}
    if "belief" in fields and named:
        raise KeyError("checkpoint mixes legacy 'belief' with named belief fields")
    if "belief" in fields:
        if not agent._has_legacy_belief:
            raise KeyError(
                "legacy single-belief checkpoint cannot restore a multi-block agent"
            )
        only = next(iter(agent.beliefs))
        return {
            only: check_belief(
                data["belief"],
                f"checkpoint belief {only!r}",
                expected_shape=agent.beliefs[only].shape,
                normalized=True,
            )
        }

    restored = {
        key[len("belief:") :]: data[key]
        for key in fields
        if key.startswith("belief:")
    }
    if set(restored) != set(agent.beliefs):
        raise KeyError(
            "checkpoint boundary beliefs do not match this agent: "
            f"have {sorted(restored)}, expected {sorted(agent.beliefs)}"
        )
    return {
        name: check_belief(
            value,
            f"checkpoint belief {name!r}",
            expected_shape=agent.beliefs[name].shape,
            normalized=True,
        )
        for name, value in restored.items()
    }


def _learnable_inventory(agent, fields):
    """Require all posterior arrays and accept metadata from either checkpoint era."""
    required = {f"learn:{name}" for name in agent.learnables.hyperparameter_snapshot()}
    return required | (fields & {
        f"learn:{PERSISTENT_MANIFEST_KEY}", f"learn:{CHECKPOINT_MANIFEST_KEY}",
    })


def _restore_learnable_fields(
    agent: RollingAgent, data: dict[str, np.ndarray], fields: set[str]
) -> dict[str, np.ndarray]:
    state = {
        key[len("learn:") :]: data[key]
        for key in fields
        if key.startswith("learn:")
    }
    for old, name in _LEGACY_KEYS.items():
        if old not in fields:
            continue
        if name not in agent.learnables.params:
            raise KeyError(
                f"checkpoint holds legacy {old!r} counts but this agent does "
                f"not learn {name!r}"
            )
        if name in state:
            raise KeyError(
                f"checkpoint names learnable {name!r} through both "
                f"'learn:{name}' and legacy {old!r}"
            )
        state[name] = data[old]
    return state


def _restore_goals(
    agent: RollingAgent, data: dict[str, np.ndarray], fields: set[str]
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    restored = {
        key[len("goal:prior:") :]: data[key]
        for key in fields
        if key.startswith("goal:prior:")
    }
    pending = {
        key[len("goal:pending:") :]: data[key]
        for key in fields
        if key.startswith("goal:pending:")
    }
    if not agent.goal_priors:
        if restored or pending:
            raise KeyError(
                "checkpoint contains learned-goal state but this agent has "
                "learn_goal=False"
            )
        return {}, {}
    if set(restored) != set(agent.goal_priors):
        raise KeyError(
            "checkpoint learned-goal priors do not match this agent: "
            f"have {sorted(restored)}, expected {sorted(agent.goal_priors)}"
        )
    unknown_pending = sorted(set(pending) - set(agent.goal_priors))
    if unknown_pending:
        raise KeyError(f"checkpoint has unknown pending goal priors {unknown_pending}")
    if pending and pending.keys() != restored.keys():
        raise ValueError("checkpoint has incomplete pending goal priors")
    return (
        {
            name: _check_goal_counts(
                value,
                f"checkpoint goal prior {name!r}",
                agent.goal_priors[name].shape,
            )
            for name, value in restored.items()
        },
        {
            name: _check_goal_counts(
                value,
                f"checkpoint pending goal {name!r}",
                agent.goal_priors[name].shape,
            )
            for name, value in pending.items()
        },
    )


def _planning_inputs(
    agent: RollingAgent,
    learnables: Learnables,
    beliefs: dict[str, np.ndarray],
    goals: dict[str, np.ndarray],
):
    state = agent.plan.init_state()
    params = learnables.write(agent.plan, dict(state.params))
    priors = {b.prior: _log_of(beliefs[k]) for k, b in agent._plan_bindings.items()}
    state = _replace(state, params=with_log_priors(agent.plan, params, priors))
    return agent.plan.with_goal_priors(state, goals) if goals else state


def _agent_mode(agent: RollingAgent) -> str:
    return "functional_mu3" if agent.functional_mu3 else "analytic"


def _checkpoint_string(value: object, label: str) -> str:
    if value is None:
        raise KeyError(f"checkpoint is missing required field {label!r}")
    scalar = np.asarray(value)
    if scalar.shape != () or not isinstance(scalar.item(), (str, np.str_)):
        raise ValueError(f"checkpoint field {label!r} must be a string scalar")
    return str(scalar.item())


def _checkpoint_json(value: object, label: str) -> object:
    raw = _checkpoint_string(value, label)
    try:
        return json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"checkpoint field {label!r} is not valid JSON") from error


def _checkpoint_int(value: object, label: str) -> int:
    scalar = np.asarray(value)
    item = scalar.item() if scalar.shape == () else None
    if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
        raise ValueError(f"checkpoint field {label!r} must be an integer scalar")
    return int(item)


def _checkpoint_bool(value: object, label: str) -> bool:
    scalar = np.asarray(value)
    item = scalar.item() if scalar.shape == () else None
    if not isinstance(item, (bool, np.bool_)):
        raise ValueError(f"checkpoint field {label!r} must be a boolean scalar")
    return bool(item)


def _checkpoint_float(value: object, label: str) -> float:
    scalar = np.asarray(value)
    item = scalar.item() if scalar.shape == () else None
    if isinstance(item, (bool, np.bool_)) or not isinstance(item, (float, np.floating)):
        raise ValueError(f"checkpoint field {label!r} must be a float scalar")
    if not np.isfinite(item):
        raise ValueError(f"checkpoint field {label!r} must be finite")
    return float(item)


def _check_goal_counts(
    value: np.ndarray, label: str, expected_shape: tuple[int, ...]
) -> np.ndarray:
    value = np.asarray(value)
    if value.shape != expected_shape:
        raise ValueError(f"{label} shape {value.shape} != {expected_shape}")
    if value.dtype.kind not in "fiu" or not np.all(np.isfinite(value)) or np.any(value <= 0):
        raise ValueError(f"{label} must contain finite positive counts")
    return value.copy()
