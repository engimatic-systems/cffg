"""Finite-lag D16 smoothing over realized transitions, independent of planning."""

from dataclasses import dataclass, replace

import jax.numpy as jnp
import numpy as np

from cffg.vm.learn import Learnables


@dataclass(frozen=True)
class Credit:
    """One owner's disposition at an evidence cutoff, in probability space."""

    owner: str
    due: int
    cutoff: int
    version: int
    status: str
    action: int | None
    filtered: np.ndarray
    smoothed: np.ndarray
    contribution: np.ndarray


@dataclass(frozen=True)
class _Frame:
    """Reverse axes [carried coordinate, destination, source]."""

    owner: str
    tick: int
    action: int | None
    reverse: np.ndarray
    kernel: np.ndarray
    filtered: np.ndarray
    pending: bool


@dataclass(frozen=True)
class CreditState:
    levels: tuple[Learnables | None, ...]
    active: dict
    totals: dict
    frames: tuple[_Frame, ...] = ()

    @classmethod
    def initial(cls, levels, logs):
        owners = {name for level in levels if level for name in level.plans}
        if owners:
            return cls(levels, {k: logs[k] for k in owners}, {k: (0, 0, 0) for k in owners})

    def parameters(self, *, initial=False):
        return {k: v["alpha"].copy() for level in self.levels if level
                for k, v in (level.initial_params if initial else level.params).items()}

    def stage(self, spec, tick, log_joint, reverse, b, slow, action, actions, reading, periods):
        """Condition old unresolved events once, then predict the new slow event."""
        levels = tuple(level.copy() if level else None for level in self.levels)
        owners = {name: level for level in levels if level for name in level.plans}
        totals = self.totals.copy()
        records = []
        joint = np.exp(np.asarray(log_joint, dtype=float))
        eps = np.finfo(log_joint.dtype).eps

        def record(owner, due, applied, filtered, smoothed, counts, version):
            if counts.any():
                status = "committed"
                learner = owners[owner]
                selected = counts
                if owner == "B":
                    selected = np.zeros_like(learner.params[owner]["alpha"])
                    selected[applied::actions] = counts
                learner.params[owner] = learner._fold(learner.plans[owner], {"n": selected})
            elif owner == "A" or tick - due >= spec.credit_lag:
                status = "censored"
            else:
                status = "pending"
            n, paid, lost = totals[owner]
            totals[owner] = n + (tick == due), paid + (status == "committed"), lost + (status == "censored")
            records.append(Credit(owner, due, tick, version, status, applied,
                                  filtered.copy(), smoothed.copy(), counts.copy()))
            return status == "pending"

        if "A" in owners:
            counts = np.zeros(self.active["A"].shape)
            if reading >= 0:
                counts[reading] = joint.sum(0)
            record("A", tick, None, counts, counts, counts, periods)

        # A completed transition may still be needed as a bridge to an older event.
        frames = list(self.frames)
        if frames or "B" in owners:
            fast = np.asarray(reverse, dtype=float)
            frames.append(_Frame("B", tick, action, fast, np.exp(np.asarray(b, dtype=float)),
                                 joint[:, :, None] * fast, "B" in owners))
        # The retained suffix contains every T bridge since its oldest
        # pending event. Crossing a bridge undoes one parameter rollover.
        endpoint, version = joint, periods
        for i in reversed(range(len(frames))):
            frame = frames[i]
            parent = frame.owner == "T"
            version -= int(parent)
            pair = (endpoint.T if parent else endpoint)[:, :, None] * frame.reverse
            previous = pair.sum(1)
            endpoint = previous.T if parent else previous
            if frame.pending:
                m = pair.sum(0) if parent else pair
                # Test each conditional column before pooling events. Source
                # evidence alone and deterministic columns have zero score.
                mass = m.sum(axis=-2, keepdims=True)
                score = m - frame.kernel * mass
                changed = np.any(np.abs(score) > 64 * eps * mass, axis=-2, keepdims=True)
                counts = np.where(changed & (reading >= 0), m, 0.)
                pending = record(frame.owner, frame.tick, frame.action, frame.filtered, m, counts, version)
                frames[i] = replace(frame, pending=pending)

        active = self.active
        if slow is not None:
            if frames or "T" in owners:
                t = np.asarray(slow, dtype=float)
                log_pair = np.asarray(log_joint, dtype=float).T[:, None, :] + t
                norm = np.logaddexp.reduce(log_pair, axis=-1, keepdims=True)
                back = np.exp(log_pair - np.where(np.isfinite(norm), norm, 0))
                predicted = np.exp(log_pair).sum(0)
                pending = "T" in owners and record("T", tick, None, predicted, predicted,
                                                   np.zeros_like(predicted), periods)
                frames.append(_Frame("T", tick, None, back, np.exp(t), predicted, pending))
            # A complete period alone switches the active parameter version.
            active = {}
            for name, learner in owners.items():
                means = learner.expected(name)
                dtype = self.active[name].dtype
                if np.any((means > 0) & (means < np.finfo(dtype).tiny)):
                    raise FloatingPointError("posterior mean loses support in the execution dtype")
                with np.errstate(divide="ignore"):
                    active[name] = jnp.asarray(np.log(means), dtype)
        first = next((i for i, frame in enumerate(frames) if frame.pending), len(frames))
        return CreditState(levels, active, totals, tuple(frames[first:])), tuple(records)
