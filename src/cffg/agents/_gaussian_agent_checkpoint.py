"""Typed checkpoints for Gaussian boundaries and named goal progress."""

from copy import copy
from dataclasses import asdict
import json

import numpy as np

from cffg.agents._feedback import _array
from cffg.agents._rolling import RollingDecision, _Pending
from cffg.agents.gaussian_agent import _moments
from cffg.agents import _boundary
from cffg.kernels.neural_artifacts import array_digest, write_artifact
from cffg.vm.carry import check_belief
from cffg.vm.failure_diagnostics import restore_diagnostic
from cffg.vm.runtime_types import RunStatus, SolverDispatch, fallback


_BASE_ARRAYS = {"mean", "cov", "applied", "proposal"}
_BASE_META = {"version", "identity", "tick", "episode_tick", "preview", "energy"}


def _digest(meta, arrays):
    encoded = np.asarray(json.dumps(meta, sort_keys=True, allow_nan=False))
    return array_digest({**arrays, "metadata": encoded})


def save(agent, path):
    pending = agent._pending
    decision = pending.decision if pending else None
    arrays = {
        "mean": agent._moments[0], "cov": agent._moments[1],
        "applied": agent._command_array(agent._applied),
        "proposal": agent._command_array(decision.command if decision else None),
    }
    arrays.update({f"carry:{k}": v for k, v in agent._other.items()})
    meta = dict(
        version=_format(agent), identity=agent._identity,
        tick=agent.tick, episode_tick=agent.episode_tick,
        preview=pending.preview if pending else None, energy=decision.free_energy if decision else None,
    )
    if pending and pending.execution is not None:
        meta["execution"] = pending.execution
    if not agent._legacy or (pending and pending.feedback is not None):
        probabilities = None if decision is None else decision.probabilities
        arrays["probabilities"] = np.empty(0, np.float64) if probabilities is None else probabilities
        arrays.update({f"learn:{key}": value for key, value in agent.learnables.state_dict().items()})
        meta.update(
            mode="hybrid" if agent._hybrid else "continuous",
            status=decision.status.value if decision else None,
            held=decision.held if decision else False,
            failure=asdict(decision.failure) if decision and decision.failure else None,
            feedback=pending.feedback if pending else None,
            rng=agent._rng.bit_generator.state,
        )
    if agent.planner != "bp":
        # v7 records the selected algorithm. The restored horizon supplies the objective.
        selected = decision.planner if decision else None
        meta.update(limits=_limits(agent), planner=agent.planner, max_paths=agent.max_paths,
                    planning_dispatch=asdict(decision.solver_dispatch) if decision and decision.solver_dispatch else None,
                    sweeps=agent._budget, selected="bp" if selected == "gfe" else selected)
    if agent._regime is not None:
        meta.update(approximation=agent.approximation, filter_energy=agent.filter_energy)
        arrays.update(agent._regime.current.arrays())
    if agent._alternatives:
        dispatch = fallback(agent.plan, agent._solver, agent._alternatives)
        meta.update(solver_dispatch=asdict(dispatch) if dispatch else None)
    if agent._progress is not None:
        meta["progress"] = agent._progress.state_dict()
        meta["last_progress"] = (
            None if agent._last_progress is None else agent._last_progress.state_dict()
        )
    if agent._clock is not None:
        meta["cursor"] = agent.cursor.checkpoint(agent._clock)
    if agent._clock is not None or agent._fixed_gfe:
        meta["filter_energy"] = agent.filter_energy
    if agent._options is not None:
        meta["option"] = (dict(selected=decision.option, scores=decision.option_scores)
                          if decision is not None else None)
    meta["boundary"] = _boundary.checkpoint(agent)
    meta["digest"] = _digest(meta, arrays)
    probe = copy(agent)
    probe._regime = copy(agent._regime)
    if agent._progress is not None:
        probe._plans = agent._plans.copy()
    write_artifact(path, meta, arrays, verify=lambda staged: restore(probe, staged))


def _hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _empty(value, dtype, label):
    _array(value, (0,), dtype, label, exact=True)
    return None


def _rng(data):
    rng = np.random.default_rng(0)
    if not isinstance(data, dict) or data.keys() != rng.bit_generator.state.keys():
        raise ValueError("invalid selection RNG state")
    state = data["state"]
    if (data["bit_generator"] != "PCG64" or not isinstance(state, dict)
            or set(state) != {"state", "inc"}
            or any(type(value) is not int or not 0 <= value < 2**128 for value in state.values())
            or not state["inc"] % 2
            or type(data["has_uint32"]) is not int or data["has_uint32"] not in (0, 1)
            or type(data["uinteger"]) is not int or not 0 <= data["uinteger"] < 2**32):
        raise ValueError("invalid selection RNG state")
    rng.bit_generator.state = data
    return rng


def _format(agent):
    """Choose one writer. v4 is read-only and predates planner dispatch records."""
    if agent._options is not None:
        return 8
    if agent._alternatives:
        return 6
    if agent._regime is not None:
        return 5
    if agent.planner != "bp":
        return 7
    return 3 if agent._progress is not None else 2


def _limits(agent, *, historical=False):
    from cffg.vm import hybrid_goal_planning as hybrid

    return {
        "exact_limit": agent.max_paths or (4096 if historical else hybrid._DEFAULT_MAX_PATHS),
        "auto_threshold": (64 if historical else hybrid._AUTO_EXACT_PATHS)
        if agent.planner == "auto" else None,
    }


def _validate_envelope(agent, meta, arrays):
    if (not isinstance(meta, dict) or type(meta.get("version")) is not int
            or meta.get("identity") != agent._identity):
        raise ValueError("incompatible Gaussian agent checkpoint")
    version = meta["version"]
    current = _format(agent)
    if version != current and (version, current) != (4, 7):
        raise ValueError(f"incompatible Gaussian agent checkpoint v{version}, expected v{current}")
    expected, fields = set(_BASE_ARRAYS), set(_BASE_META)
    expected.update(f"carry:{k}" for k in agent._other)
    if "boundary" in meta:
        fields.add("boundary")
    if "execution" in meta:
        if meta.get("preview") is None or meta["execution"] is None:
            raise ValueError("invalid pending execution")
        fields.add("execution")
    compact = "mode" not in meta
    if compact:
        if not agent._legacy or version != 2:
            raise ValueError("incompatible legacy Gaussian agent checkpoint")
    else:
        if meta["mode"] != ("hybrid" if agent._hybrid else "continuous"):
            raise ValueError("incompatible Gaussian checkpoint mode")
        fields.update({"mode", "status", "held", "failure", "feedback", "rng"})
        expected.update({"probabilities", *(f"learn:{k}" for k in agent.learnables.state_dict())})
    if agent._progress is not None:
        fields.update({"progress", "last_progress"})
    if agent._clock is not None:
        fields.add("cursor")
    if agent._clock is not None or agent._fixed_gfe:
        fields.add("filter_energy")
    if agent._regime is not None:
        fields.update({"approximation", "filter_energy"})
        expected.update(agent._regime.current.arrays())
        if meta.get("approximation") != agent.approximation:
            raise ValueError("incompatible regime projection")
    if agent._options is not None:
        fields.add("option")
        if (meta.get("option") is None) != (meta.get("preview") is None):
            raise ValueError("planning option differs from pending decision")
    if agent._alternatives:
        fields.add("solver_dispatch")
        dispatch = fallback(agent.plan, agent._solver, agent._alternatives)
        if meta.get("solver_dispatch") != (asdict(dispatch) if dispatch else None):
            raise ValueError("incompatible solver dispatch")
    if version in (4, 7):
        fields.update({"planner", "max_paths", "sweeps", "selected"})
        if version == 7:
            fields.add("planning_dispatch")
            if "limits" in meta:
                fields.add("limits")
        limits = meta.get("limits", _limits(agent, historical=True))
        if (meta.get("planner") != agent.planner or meta.get("max_paths") != agent.max_paths
                or type(meta.get("max_paths")) is not type(agent.max_paths)
                or type(meta.get("sweeps")) is not int or meta.get("sweeps") != agent._budget
                or json.dumps(limits, sort_keys=True) != json.dumps(_limits(agent), sort_keys=True)):
            raise ValueError("incompatible hybrid planning configuration or implicit defaults")
    if set(meta) != fields | {"digest"} or set(arrays) != expected:
        raise ValueError("invalid Gaussian agent checkpoint inventory")
    if meta.pop("digest") != _digest(meta, arrays):
        raise ValueError("incompatible Gaussian agent checkpoint")
    energy = meta.get("filter_energy")
    if energy is not None and (type(energy) is not float or not np.isfinite(energy)):
        raise ValueError("invalid rolling filter energy")
    return compact


def _pending_dispatch(agent, meta, held, plan):
    """Migrate v4 explicitly. v7 retains the actual exact, paired or BP selection."""
    version, selected = meta["version"], meta.get("selected", "bp")
    allowed = ("exact", "paired") if agent.planner == "auto" and not held else (agent.planner,)
    dispatch = agent._dispatch(plan)
    if version == 4 and not held:
        dispatch = SolverDispatch(agent.planner, selected, "exact" if selected == "exact" else "variational",
                                  "restored v4 switching-chain decision")
    if version == 7:
        fields = meta["planning_dispatch"]
        if fields is not None or not held:
            if (not isinstance(fields, dict) or set(fields) != set(SolverDispatch.__annotations__)
                    or any(not isinstance(value, str) for value in fields.values())
                    or fields["requested_mode"] != agent.planner
                    or (not held and fields["effective_mode"] != selected)):
                raise ValueError("invalid planning dispatch")
            dispatch = SolverDispatch(**fields)
        if agent.planner == "auto" and not held:
            allowed = (*allowed, "bp")
    if selected not in allowed:
        raise ValueError("invalid pending solver for the configured planner")
    if plan.has_gfe and not held:
        if selected != "bp":
            raise ValueError("a substituted prediction requires message passing")
        selected = "gfe"
    return selected, dispatch


def _stage_pending(agent, meta, arrays, *, legacy, cursor, plan):
    preview, energy = meta["preview"], meta["energy"]
    status = RunStatus.CONVERGED.value if legacy and preview is not None else meta.get("status")
    held, failure, feedback = meta.get("held", False), meta.get("failure"), meta.get("feedback")
    probability_array = arrays.get("probabilities", np.empty(0, np.float64))
    dtype = np.dtype(np.int64) if agent._hybrid else agent._dtype
    if preview is None:
        if meta.get("planning_dispatch") is not None:
            raise ValueError("unexpected pending planning dispatch")
        if meta.get("selected") is not None:
            raise ValueError("unexpected pending hybrid solver")
        if energy is not None or status is not None or held is not False or failure is not None or feedback is not None:
            raise ValueError("invalid pending Gaussian decision")
        _empty(arrays["proposal"], dtype, "proposal")
        _empty(probability_array, np.float64, "action probabilities")
        return None

    if (not _hash(preview) or (feedback is not None and not _hash(feedback))
            or type(held) is not bool or not isinstance(status, str)):
        raise ValueError("invalid pending Gaussian decision")
    status = RunStatus(status)
    command = agent._command(arrays["proposal"], "proposal", exact=True)
    failure = restore_diagnostic(failure, status)
    scheduled = agent._options is None and not cursor.can_renew(agent._clock)
    if scheduled and not held:
        raise ValueError("pending decision bypasses a scheduled hold")
    if held:
        if (energy is not None or (scheduled and (status is not RunStatus.CONVERGED or failure is not None))
                or (not scheduled and (agent._on_failure != "hold"
                                       or status is RunStatus.CONVERGED or failure is None))):
            raise ValueError("invalid held decision")
        expected = agent._initial_command if meta["episode_tick"] == 0 else arrays["applied"]
        if not np.array_equal(command, expected):
            raise ValueError("held decision differs from the last applied command")
    elif (status is not RunStatus.CONVERGED or type(energy) is not float
          or not np.isfinite(energy) or failure is not None):
        raise ValueError("invalid successful pending decision")

    if agent._hybrid and not held:
        q = _array(probability_array, (agent._nu,), np.float64, "action probabilities", exact=True)
        if np.any(q < 0) or abs(q.sum() - 1.) > 4 * len(q) * np.finfo(q.dtype).eps or q[command] == 0:
            raise ValueError("invalid pending categorical probabilities")
        if agent._select == "map" and command != int(np.argmax(q)):
            raise ValueError("pending command differs from the categorical mode")
    else:
        q = _empty(probability_array, np.float64, "action probabilities")
    selected, dispatch = _pending_dispatch(agent, meta, held, plan)
    decision = RollingDecision(meta["tick"], command, energy, status, q, held, failure, selected, agent.approximation,
                                dispatch)
    if agent._options is not None:
        decision = agent._options.restore(decision, meta["option"], cursor, agent._initial_option)
    return _Pending(preview, decision, feedback, meta.get("execution"))


def restore(agent, path):
    with np.load(path, allow_pickle=False) as record:
        fields = set(record.files)
        if len(fields) != len(record.files) or "metadata" not in fields:
            raise ValueError("invalid Gaussian agent checkpoint inventory")
        raw = record["metadata"]
        if raw.shape != () or raw.dtype.kind != "U":
            raise ValueError("invalid Gaussian agent checkpoint metadata")
        meta = json.loads(str(raw))
        arrays = {name: record[name] for name in fields - {"metadata"}}
    named = agent._progress is not None
    legacy = _validate_envelope(agent, meta, arrays)
    tick, episode = meta["tick"], meta["episode_tick"]
    if type(tick) is not int or type(episode) is not int or not 0 <= episode <= tick:
        raise ValueError("invalid Gaussian agent cadence")
    other = {key: check_belief(arrays[f"carry:{key}"], key, expected_shape=value.shape, normalized=True)
             for key, value in agent._other.items()}
    moments = _moments(arrays["mean"], arrays["cov"], agent._dim, agent._dtype, exact=True)
    applied_array = arrays["applied"]
    dtype = np.dtype(np.int64) if agent._hybrid else agent._dtype
    applied = (agent._command(applied_array, "previous action", exact=True) if episode
               else _empty(applied_array, dtype, "previous action"))
    cursor = agent._restore_cursor(tick, episode, meta.get("cursor"))
    cursor, receipt = _boundary.restore(agent, cursor, meta.get("boundary"))
    if cursor.execution is not None and not np.array_equal(
        agent._command(cursor.execution.primitive, "previous primitive"), applied
    ):
        raise ValueError("previous primitive differs from applied command")
    progress, last_progress = agent._progress, None
    if named:
        progress = progress.restored(meta["progress"], cursor=cursor)
        if progress.ticks != episode or (progress.closed and meta["preview"] is not None):
            raise ValueError("incompatible Gaussian goal progress cadence")
        if meta["last_progress"] is not None:
            last_progress = progress.restored(meta["last_progress"])
            if not last_progress.closed or last_progress.ticks > tick - episode:
                raise ValueError("incompatible prior Gaussian episode progress")
    learner, rng = agent.learnables, agent._rng
    if not legacy:
        learner = learner.copy()
        learner.load_state_dict({
            key.removeprefix("learn:"): value for key, value in arrays.items() if key.startswith("learn:")
        }, exact=True)
        rng = _rng(meta["rng"])
    if agent._regime is not None:
        agent._regime.validate_learning(agent, learner)
    if cursor.phase.deferred:
        from cffg.vm.ticks import resume_learning
        candidate = resume_learning(learner, cursor)
        if agent._regime is not None:
            agent._regime.validate_learning(agent, candidate)
    region = agent._regime.restored(arrays, moments) if agent._regime is not None else None
    plan = agent._planning_engine(progress) if named else agent.plan
    pending = _stage_pending(agent, meta, arrays, legacy=legacy, cursor=cursor, plan=plan)
    if agent._regime is not None:
        agent._regime.current = region
    agent._other = other
    agent.filter_energy = meta.get("filter_energy")
    agent._clear_plan()
    agent._moments, agent._applied, agent._pending = moments, applied, pending
    agent.learnables, agent._rng = learner, rng
    agent.plan, agent._progress, agent._last_progress = plan, progress, last_progress
    agent._cursor = cursor
    agent._receipt, agent._boundary_result = receipt, None
