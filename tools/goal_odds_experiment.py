"""Compare preference odds with the achievable success rate in a binary world."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import jax
import numpy as np

from cffg import Engine, compile_template, goals as g
from cffg.runtime_types import RunStatus
from cffg.core import BlobRef, FactorSpec, PortRole, PortSpec, Template, VariableSpec


def binary_world():
    """Action 0 succeeds with probability 0.2 and action 1 with probability 0.8."""
    template = Template(
        "odds_and_outcomes",
        variables={key: VariableSpec(key, 2) for key in ("action", "outcome")},
        factors={
            "habit": FactorSpec(
                "habit",
                "categorical",
                edges={"out": "action"},
                param_blobs={"statistic": "d"},
            ),
            "sensor": FactorSpec(
                "sensor",
                "matrix_cat",
                edges={"in": "action", "out": "outcome"},
                param_blobs={"matrix": "A"},
            ),
        },
        blobs={key: BlobRef(key, key + ".npy") for key in ("A", "d")},
        ports={"outcome": PortSpec("outcome", "outcome", PortRole.GLUE)},
    )
    return template, {
        "A": np.array([[0.8, 0.2], [0.2, 0.8]]),
        "d": np.array([0.5, 0.5]),
    }


def binary_oracle(log_odds):
    """Solve the strictly convex binary GFE directly in the probability of action 1."""
    lo, hi = 0.0, 1.0
    for _ in range(60):
        action = (lo + hi) / 2
        success = 0.2 + 0.6 * action
        derivative = math.log(action / (1 - action)) + 0.6 * (
            math.log(success / (1 - success)) - log_odds
        )
        if derivative > 0:
            hi = action
        else:
            lo = action
    prob = (lo + hi) / 2
    q = np.array([1 - prob, prob])
    y = np.array([0.8 - 0.6 * prob, 0.2 + 0.6 * prob])
    c = np.array([1.0, math.exp(log_odds)]) / (1 + math.exp(log_odds))
    channel = np.array([0.2, 0.8])
    energy = q @ np.log(q / 0.5) + y @ np.log(y / c) - channel @ np.log(channel)
    return q, float(energy)


def measure(name, parts):
    template, arrays = binary_world()
    labels = {"miss": 0, "success": 1}
    target = g.var("outcome", labels=labels)
    rules = {
        f"success_{i}": target.prefer_values({"success": utility}, otherwise=0)
        for i, utility in enumerate(parts)
    }
    source, points = g.lower(
        template,
        arrays,
        bindings={
            "outcome": {
                "role": "predicted_observation",
                "edge": "outcome",
                "labels": labels,
            }
        },
        goals=rules,
        dtype=np.float64,
    )
    with jax.enable_x64(True):
        eng = Engine(compile_template(source, arrays=points))
        result = eng.run(eng.init_state(), 100, tol=1e-10)
        record = {
            "name": name,
            "utility_parts_nats": parts,
            "status": result.status.value,
            "iterations": int(result.iterations),
        }
        if result.status != RunStatus.CONVERGED:
            return record
        state = result.require_converged()
        q = np.asarray(eng.marginals(state)["action"])
        f = float(eng.bfe(state))
    log_odds = sum(parts)
    expected, expected_f = binary_oracle(log_odds)
    record.update(
        preference_success=1 / (1 + math.exp(-log_odds)),
        action_probabilities=q.tolist(),
        success_if_sampled=float(arrays["A"][1] @ q),
        attainable_success_under_each_action=arrays["A"][1].tolist(),
        free_energy=f,
        oracle_probability_error=float(max(abs(q - expected))),
        oracle_free_energy_error=abs(f - expected_f),
        epistemic_owner_count=len(eng.arena.gfe_groups),
    )
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    log99 = math.log(99)
    controls = [
        ("Uniform target", [0.0]),
        ("3:1 target", [math.log(3)]),
        ("99:1 target", [log99]),
        ("Same 99:1 split over two goals", [log99 / 2, log99 / 2]),
    ]
    rows = [measure(name, parts) for name, parts in controls]
    passed = all(
        "oracle_probability_error" in r
        and r["oracle_probability_error"] < 1e-7
        and r["oracle_free_energy_error"] < 1e-8
        and r["epistemic_owner_count"] == 1
        for r in rows
    )
    data = {
        "experiment": "Preference odds versus attainable success",
        "status": "passed" if passed else "failed",
        "scope": "Four separate one-step plans. Success rates come from the known transition table. No actions executed.",
        "dtype": "float64",
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "cases": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    if not passed:
        raise SystemExit("Inspect the reported solver status and oracle errors.")


if __name__ == "__main__":
    main()
