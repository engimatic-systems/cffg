"""Checkpoint v1–5 and bundle format v1 for the deterministic categorical hierarchy."""

from dataclasses import replace
from hashlib import sha256
import io
import json
import zipfile

import jax.numpy as jnp
import numpy as np

from cffg.kernels.neural_artifacts import array_digest, atomic_output
from cffg.vm.bundle import bundle_bytes, load_bundle
from cffg.agents._agent_checkpoint import _check_goal_counts
from cffg.agents._rolling import GoalCounts
from cffg.agents.hierarchy_credit import _Frame
from cffg.agents.hierarchy_model import HierarchySpec
from cffg.core.clock import TickCursor


_ARRAYS = ("prior", "frontier", "cavity", "cost", "child_statistics", "parent_statistics",
           "cost_error", "cavity_error")


def checkpoint(runtime):
    state = runtime._state
    data = {k: np.array(getattr(state, k)) for k in _ARRAYS}
    data.update(version=np.array(2), artifact=np.array(runtime.artifact_hash),
                ticks=np.array(runtime.child_ticks), periods=np.array(runtime.parent_periods))
    if runtime._clock is not None:
        data.update(version=np.array(3),
                    cursor=np.array(json.dumps(runtime.cursor.checkpoint(runtime._clock))))
    goals = runtime._goal_counts
    if goals.priors:
        data.update(goal_episodes=np.array(goals.episodes), goal_pending=np.array(goals.pending is not None))
        for i, name in enumerate(sorted(goals.priors)):
            data[f"goal_prior_{i}"] = goals.priors[name].copy()
            if goals.pending is not None:
                data[f"goal_pending_{i}"] = goals.pending[name].copy()
    if state.learning:
        data.update(version=np.array(4), **_pack_credit(state.learning))
    if runtime.by_ending:
        data["version"] = np.array(5)
    if state.learning or runtime.by_ending:
        data["digest"] = np.array(array_digest(data))
    return data


def _pack_credit(learning):
    data = {f"active:{name}": np.array(value) for name, value in learning.active.items()}
    for level, learner in enumerate(learning.levels):
        if learner:
            data.update({f"level{level}:{k}": v for k, v in learner.state_dict().items()})
    frames = []
    for index, frame in enumerate(learning.frames):
        frames.append((frame.owner, frame.tick, frame.action, frame.pending))
        for name in ("reverse", "kernel", "filtered"):
            data[f"frame{index}:{name}"] = getattr(frame, name).copy()
    data["credit"] = np.array(json.dumps([learning.totals, frames], sort_keys=True))
    return data


def _unpack_credit(runtime, data, ticks, periods, last):
    initial = runtime._state.learning
    levels = tuple(level.copy() if level else None for level in initial.levels)
    for i, learner in enumerate(levels):
        if learner:
            prefix = f"level{i}:"
            learner.load_state_dict({k[len(prefix):]: v for k, v in data.items() if k.startswith(prefix)},
                                    exact=True)
    active = {}
    for name, ref in initial.active.items():
        value = np.asarray(data["active:" + name])
        norm = np.logaddexp.reduce(value.astype(float), axis=-2)
        if (value.shape != ref.shape or value.dtype != ref.dtype
                or not np.array_equal(np.isneginf(value), np.isneginf(ref))
                or not np.allclose(norm, 0, atol=32*np.finfo(value.dtype).eps)):
            raise ValueError("invalid frozen hierarchy kernel")
        active[name] = jnp.asarray(value)
    totals, records = json.loads(str(data["credit"]))
    frames = []
    r, x = runtime._state.frontier.shape
    if records:
        first = records[0][1]
        earliest = max(1, ticks + 1 - min(runtime.spec.credit_lag, len(records)))
        if type(first) is not int or not earliest <= first <= ticks:
            raise ValueError("invalid reverse history length")
        boundaries = {t for name, t, _, _ in records if name == "T"}
        if runtime.by_ending:
            if (len(boundaries) > periods or max(boundaries, default=0) > last
                    or (last >= first and last not in boundaries)):
                raise ValueError("inconsistent option history")
        else:
            boundaries = {t for t in range(first, ticks+1) if t % runtime.spec.thickness == 0}
        order = [(t, owner) for t in range(first, ticks+1)
                 for owner in (("B", "T") if t in boundaries else ("B",))]
        if [(t, name) for name, t, _, _ in records] != order[-len(records):]:
            raise ValueError("invalid reverse history")
    for i, (owner, due, action, pending) in enumerate(records):
        parent = owner == "T"
        if (type(pending) is not bool or (i == 0 and not pending) or (pending and owner not in active)
                or (parent and action is not None)
                or (not parent and (type(action) is not int or not 0 <= action < runtime._actions))):
            raise ValueError("invalid pending transition")
        rev, kernel, filtered = (np.array(data[f"frame{i}:{k}"]) for k in ("reverse", "kernel", "filtered"))
        shape = (r, r) if parent else (r, x, x)
        if (rev.shape != ((x, r, r) if parent else shape) or kernel.shape != shape or filtered.shape != shape
                or any(not np.isfinite(a).all() or (a < 0).any() for a in (rev, kernel, filtered))):
            raise ValueError("invalid transition summary")
        frames.append(_Frame(owner, due, action, rev, kernel, filtered, pending))
    if totals.keys() != active.keys():
        raise ValueError("inconsistent credit owners")
    for name, (due, committed, lost) in totals.items():
        pending = sum(f.owner == name and f.pending for f in frames)
        if (any(type(v) is not int or v < 0 for v in (due, committed, lost))
                or due != (periods if name == "T" else ticks) or due != committed + lost + pending):
            raise ValueError("inconsistent hierarchy credit clocks")
    return replace(initial, levels=levels, active=active, frames=tuple(frames),
                   totals={k: tuple(v) for k, v in totals.items()})


def _integer(data, key):
    item = np.asarray(data[key])
    if item.ndim or item.dtype.kind not in "iu" or int(item) < 0:
        raise ValueError(f"hierarchy checkpoint has invalid {key}")
    return int(item)


def restore(runtime, data, *, rolling=False):
    versions = (1, 2) if runtime._clock is None else (3,)
    learning = runtime._state.learning
    if learning or runtime.by_ending:
        versions = (5,) if runtime.by_ending else (4,)
        if str(data.get("digest")) != array_digest({k: v for k, v in data.items() if k != "digest"}):
            raise ValueError("hierarchy checkpoint digest mismatch")
    if "version" not in data or _integer(data, "version") not in versions:
        raise ValueError("unsupported or unversioned hierarchy checkpoint")
    if data["version"] == 1:
        if "cost_error" in data or "cavity_error" in data:
            raise ValueError("unexpected rounding state in legacy hierarchy checkpoint")
        data = dict(data, cost_error=np.zeros_like(runtime._state.cost),
                    cavity_error=np.zeros_like(runtime._state.cavity))
    required = set(_ARRAYS) | {"version", "artifact", "ticks", "periods"}
    if runtime._clock is not None:
        required.add("cursor")
    if not required.issubset(data) or np.asarray(data["artifact"]).shape != () or str(data["artifact"]) != runtime.artifact_hash:
        raise ValueError("hierarchy checkpoint is incomplete or belongs to a different artifact")
    ticks, periods = _integer(data, "ticks"), _integer(data, "periods")
    cursor = (TickCursor(ticks, ticks) if runtime._clock is None else
              TickCursor.restore(runtime._clock, json.loads(str(data["cursor"]))))
    if (cursor.tick != ticks or (not rolling and (cursor.episode_tick, cursor.episode) != (ticks, 0))
            or (rolling and bool(cursor.episode_tick) != (cursor.execution is not None))):
        raise ValueError("hierarchy checkpoint has inconsistent cursor")
    interval = cursor.phase.interval
    last = None
    if runtime.by_ending:
        last = (interval.end or interval.start) if interval else ticks
        if periods > last or bool(periods) != bool(last):
            raise ValueError("hierarchy checkpoint has inconsistent ending count")
        rolled = last == ticks
    else:
        if ticks // runtime.spec.thickness != periods:
            raise ValueError("hierarchy checkpoint has inconsistent child/parent clocks")
        rolled = ticks % runtime.spec.thickness == 0
    arrays = {}
    for key in _ARRAYS:
        actual = np.asarray(data[key])
        target = getattr(runtime._state, key)
        if actual.shape != target.shape or actual.dtype != target.dtype:
            raise ValueError(f"hierarchy checkpoint {key} shape or dtype differs")
        log_message = key in ("prior", "frontier", "cavity")
        valid = np.isfinite(actual) | (log_message & np.isneginf(actual))
        if not valid.all():
            raise ValueError(f"hierarchy checkpoint has nonfinite {key}")
        arrays[key] = actual
    # The two clocks count exactly one normalized statistic each time they advance.
    for k, n in (("child_statistics", ticks), ("parent_statistics", periods)):
        stat = arrays[k]
        eps = np.finfo(stat.dtype).eps
        if np.any(stat < 0) or abs(stat.sum(dtype=np.float64)-n) > 32*eps*max(n,1)*max(1,np.sqrt(n)):
            raise ValueError(f"hierarchy checkpoint {k} disagrees with clock")
    prior, cond, cavity = (arrays[k].astype(np.float64) for k in ("prior", "frontier", "cavity"))
    eps = np.finfo(arrays["prior"].dtype).eps
    # The low word represents only rounding in the final addition, never
    # additional model evidence. Reject a corrupted carry before continuation.
    for name in ("cost", "cavity"):
        high, low = arrays[name], arrays[name + "_error"]
        if np.any(np.abs(low) > eps * np.abs(high)) or np.any(low[~np.isfinite(high)]):
            raise ValueError("hierarchy checkpoint contains an invalid rounding remainder")
    rows = np.logaddexp.reduce(cond, axis=1)
    if (abs(np.logaddexp.reduce(prior)) > 32*eps or not np.isfinite(np.logaddexp.reduce(prior+cavity))
            or np.any(np.abs(rows[np.isfinite(cavity)]) > 32*eps)):
        raise ValueError("hierarchy checkpoint has improper boundary message")
    # Every supported endpoint stores E[log q(path|r,x) - log p(path,data|r)].
    # Its independently stored endpoint likelihood must be the same free energy.
    log_mass = cond + cavity[:, None]
    supported = np.isfinite(log_mass)
    terms = arrays["cost"].astype(np.float64)
    mismatch = np.abs(terms.sum(axis=-1)[supported] + log_mass[supported])
    scale = np.maximum(1, np.abs(terms).sum(axis=-1)[supported])
    if np.any(mismatch > 128 * eps * scale):
        raise ValueError("hierarchy checkpoint path costs disagree with the saved cavity")
    if rolled and np.any(cavity != 0):
        raise ValueError("hierarchy checkpoint contains evidence from a completed period")
    goals = runtime._goal_counts
    if goals.priors:
        required.update(("goal_episodes", "goal_pending"))
        if not required.issubset(data):
            raise ValueError("hierarchy checkpoint is missing goal rollover state")
        episodes = _integer(data, "goal_episodes")
        staged = np.asarray(data["goal_pending"])
        if staged.ndim or staged.dtype != bool:
            raise ValueError("hierarchy checkpoint has invalid goal rollover flag")
        priors, pending = {}, {}
        for i, name in enumerate(sorted(goals.priors)):
            key = f"goal_prior_{i}"
            required.add(key)
            if key not in data:
                raise ValueError("missing committed goal prior")
            priors[name] = _check_goal_counts(data[key], key, goals.priors[name].shape)
            if staged:
                key = f"goal_pending_{i}"
                required.add(key)
                if key not in data:
                    raise ValueError("missing staged goal posterior")
                pending[name] = _check_goal_counts(data[key], key, goals.priors[name].shape)
    if learning:
        try:
            learning = _unpack_credit(runtime, data, ticks, periods, last)
        except (KeyError, TypeError, IndexError, ValueError) as exc:
            raise ValueError("invalid hierarchy credit state") from exc
        required.update(_pack_credit(learning))
    if learning or runtime.by_ending:
        required.add("digest")
    if required != set(data):
        raise ValueError("hierarchy checkpoint has unknown or missing fields")
    state = replace(runtime._state, cursor=cursor, periods=periods, learning=learning, **{k: jnp.asarray(v) for k,v in arrays.items()})
    if goals.priors:
        runtime._goal_counts = GoalCounts(priors, pending if staged else None, episodes)
    runtime._state = state


def save(runtime, path):
    levels = {"parent": (runtime.parent_template, runtime._arrays[0]), "child": (runtime.child_template, runtime._arrays[1])}
    if runtime._goals is not None:
        levels["goals"] = runtime._goals.template, runtime._goals.arrays
    if runtime.preference is not None:
        levels["planning"] = runtime.preference.template, runtime.preference.arrays
    members = {"hierarchy.json": runtime.spec.to_json().encode()}
    buffer = io.BytesIO()
    np.savez(buffer, **checkpoint(runtime))
    members["checkpoint.npz"] = buffer.getvalue()
    learning = runtime._state.learning
    for name, (template, arrays) in levels.items():
        learner = learning.levels[int(name == "child")] if learning and name in ("parent", "child") else None
        members[name+".cffgz"] = bundle_bytes(template, arrays, learnables=learner)
    hashes = {k: sha256(v).hexdigest() for k,v in members.items()}
    members["manifest.json"] = json.dumps(dict(version=1, sha256=hashes, artifact=runtime.artifact_hash)).encode()
    with atomic_output(path, verify=lambda staged: load(type(runtime), staged)) as stream:
        with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
            for key, value in members.items():
                archive.writestr(key, value)


def load(cls, path):
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        required = {"manifest.json","hierarchy.json","parent.cffgz","child.cffgz","checkpoint.npz"}
        if names - {"goals.cffgz", "planning.cffgz"} != required or len(names) != len(archive.namelist()):
            raise ValueError("invalid hierarchy bundle member inventory")
        manifest = json.loads(archive.read("manifest.json"))
        if type(manifest.get("version")) is not int or manifest["version"] != 1:
            raise ValueError("unsupported hierarchy bundle version")
        raw = {k: archive.read(k) for k in names - {"manifest.json"}}
    if manifest.get("sha256") != {k: sha256(v).hexdigest() for k,v in raw.items()}:
        raise ValueError("hierarchy bundle digest mismatch")
    priors, saved_counts = {}, {}

    def level(name):
        model = load_bundle(io.BytesIO(raw[name+".cffgz"]))
        if name in ("parent", "child") and model.learnables:
            for k, values in model.learnables.initial_params.items():
                priors[k] = values["alpha"]
                saved_counts[k] = model.learnables.params[k]["alpha"]
        return model.template, model.arrays

    spec = HierarchySpec.from_json(raw["hierarchy.json"])
    runtime = cls(spec, *level("parent"), *level("child"), priors=priors,
                  goal_window=level("goals") if "goals.cffgz" in raw else None,
                  planning=level("planning") if "planning.cffgz" in raw else None)
    if runtime.artifact_hash != manifest["artifact"]:
        raise ValueError("hierarchy bundle declaration and tables differ from the manifest")
    with np.load(io.BytesIO(raw["checkpoint.npz"]), allow_pickle=False) as saved:
        restore(runtime, saved)
    if array_digest(saved_counts) != array_digest(runtime.concentrations):
        raise ValueError("hierarchy checkpoint and level learning states disagree")
    return runtime
