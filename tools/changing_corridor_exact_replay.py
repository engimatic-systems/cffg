"""Replay the single failed 19511 warmup from its archived, fully observed moves."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.special import digamma, entr


ARCHIVE = Path(__file__).resolve().parents[1] / "notes/changing-corridor-readiness/v2"
MEMBER = "development/cells/19511/changing-change.jsonl"
TAPE_HASH = "eea5eb9562eab326b5c464c91baf0eeec37a4c5385a668f58f7b1c00da11992e"
PROTOCOL_HASH = "df84b1a8996c9f45c2d8a16e1a2b50bf70b4780c4afcada60eb35a7dba013f67"
READINESS_HASH = "4a65c5bd215bb470088abf35fb80231e7bf639dc2ab27b2392e95a70c7d8f5a1"


@dataclass(frozen=True)
class BetaMixture:
    weights: np.ndarray
    counts: np.ndarray  # Each row holds the Beta counts for outcomes 0 and 1.

    @classmethod
    def single(cls, counts):
        return cls(np.ones(1), np.asarray(counts, dtype=float).reshape(1, 2))

    def predict(self, hazard, prior):
        # Combine all histories resetting now into a single new component.
        return BetaMixture(
            np.append((1.0 - hazard) * self.weights, hazard),
            np.vstack((self.counts, prior)),
        )

    def observe(self, outcome):
        if outcome is None:
            return self
        weights = self.weights * self.counts[:, outcome] / self.counts.sum(axis=1)
        counts = self.counts.copy()
        counts[:, outcome] += 1
        return BetaMixture(weights / weights.sum(), counts)

    def readout(self):
        """Expected information about the current move probability from one observation."""
        totals = self.counts.sum(axis=1)
        probabilities = self.counts / totals[:, None]
        mean = self.weights @ probabilities
        conditional_entropy = digamma(totals + 1) - (
            probabilities * digamma(self.counts + 1)
        ).sum(axis=1)
        novelty = entr(mean).sum() - self.weights @ conditional_entropy
        return {"p_move": float(mean[1]), "novelty_nats": float(novelty)}

    def compress(self):
        # For a binary law, matching the variance of P(move) matches the covariance trace.
        totals = self.counts.sum(axis=1)
        means = self.counts[:, 1] / totals
        mean = self.weights @ means
        within = means * (1 - means) / (totals + 1)
        variance = self.weights @ (within + (means - mean) ** 2)
        concentration = mean * (1 - mean) / variance - 1
        return BetaMixture.single(concentration * np.array([1 - mean, mean]))


def checked_bytes(data, digest):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Archived input does not match SHA-256 {digest}")
    return data


def replay():
    protocol = json.loads(checked_bytes((ARCHIVE / "protocol.json").read_bytes(), PROTOCOL_HASH))
    with ZipFile(ARCHIVE / "development.zip") as archive:
        raw = checked_bytes(archive.read(MEMBER), TAPE_HASH)
    tape = [json.loads(line) for line in raw.splitlines()]
    if len(tape) != protocol["warmup"] or any(row["plan"] is not None for row in tape):
        raise ValueError("Expected only the prescribed warmup")

    mode, action, source = protocol["observed_column"]
    actions = len(protocol["action_prior"])
    table_row = mode * actions + action
    prior = np.full(2, protocol["reset_alpha"])
    hazard = protocol["hazard"]
    exact = compressed = stationary = BetaMixture.single(prior)
    trace = []
    errors = []
    for t, row in enumerate(tape):
        if row["t"] != t:
            raise ValueError("Warmup ticks must be consecutive")
        visited = (row["m"], row["u"], row["x"]) == (mode, action, source)
        outcome = row["x_next"] if visited else None
        # Score before seeing this move. Even an unvisited column advances its hazard clock.
        forecast = exact.predict(hazard, prior)
        branches = compressed.predict(hazard, prior)
        projected_forecast = branches.compress()
        native = np.asarray(row["forecast"][table_row])[:, source]
        native_score = BetaMixture.single(native).readout()
        projected_score = projected_forecast.readout()
        trace.append(
            {
                "t": t,
                "observed_target_outcome": outcome,
                "exact_change": forecast.readout(),
                "exact_stationary": stationary.readout(),
                "archived_change": native_score,
                "reconstructed_change": projected_score,
            }
        )
        # The learner updates the keep and reset branches before compressing them.
        exact = forecast.observe(outcome)
        compressed = branches.observe(outcome).compress()
        stationary = stationary.observe(outcome)
        for reconstructed, stored in (
            (projected_forecast.counts[0], native),
            (compressed.counts[0], np.asarray(row["after"][table_row])[:, source]),
        ):
            np.testing.assert_allclose(reconstructed, stored, rtol=1e-11, atol=1e-12)
        errors.append(abs(projected_score["novelty_nats"] - native_score["novelty_nats"]))

    window = trace[-protocol["saturation_window"]:]
    ceiling = protocol["saturation_max_d1"]
    visits = sum(row["observed_target_outcome"] is not None for row in trace)
    readiness_bytes = checked_bytes((ARCHIVE / "readiness.json").read_bytes(), READINESS_HASH)
    readiness = json.loads(readiness_bytes)["cells"]
    for key, arm in (("archived_change", "changing"), ("exact_stationary", "stationary")):
        receipt = readiness[f"19511/{arm}-change"]
        if visits != receipt["visits"]:
            raise ValueError("Visit count disagrees with archived readiness")
        np.testing.assert_allclose(
            [row[key]["novelty_nats"] for row in window], receipt["preaction_novelty_nats"],
            rtol=0, atol=1e-13,
        )
    summaries = {}
    for key in ("archived_change", "exact_change", "exact_stationary"):
        scores = [row[key]["novelty_nats"] for row in window]
        exceedances = [
            row["t"] for row, score in zip(window, scores, strict=True) if score > ceiling
        ]
        summaries[key] = {
            "peak_nats": max(scores),
            "ticks_above_ceiling": exceedances,
            "meets_readiness": visits >= protocol["saturation_min_visits"] and not exceedances,
        }
    return {
        "archive_member": MEMBER,
        "trace_sha256": TAPE_HASH,
        "protocol_sha256": PROTOCOL_HASH,
        "readiness_sha256": READINESS_HASH,
        "scope": "Pre-action scores on one fixed development warmup, seed 19511",
        "target_column_mode_action_source": [mode, action, source],
        "hazard_per_tick": hazard,
        "min_visits": protocol["saturation_min_visits"],
        "actual_visits": visits,
        "final_window_ticks": [window[0]["t"], window[-1]["t"]],
        "ceiling_nats": ceiling,
        "final_window": summaries,
        "max_native_score_reconstruction_error_nats": max(errors),
        "ticks": trace,
    }


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, allow_nan=False))
