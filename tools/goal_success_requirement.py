"""Check a minimum success probability in the report's two-action world."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import jax
import numpy as np
from goal_odds_experiment import binary_world, measure

from cffg import Engine, compile_template
from cffg import goals as g


def controlled_action(log_odds):
    """Native positive control: action 0 always misses and action 1 always succeeds."""
    template, points = binary_world()
    points["A"] = np.eye(2)
    goal = g.var("outcome", labels={"miss": 0, "success": 1})
    source, points = g.lower(
        template,
        points,
        bindings={"outcome": {"role": "predicted_observation", "edge": "outcome"}},
        goals={"target": goal.prefer_values({"success": log_odds}, otherwise=0)},
        dtype=np.float64,
    )
    with jax.enable_x64(True):
        engine = Engine(compile_template(source, arrays=points))
        result = engine.run(engine.init_state(), 100, tol=1e-10)
        state = result.require_converged()
        prob = float(engine.marginals(state)["action"][1])
    # With an identity channel and uniform habit, F = KL(q||habit) + KL(q||goal).
    oracle = 1 / (1 + math.exp(-log_odds / 2))
    np.testing.assert_allclose(prob, oracle, rtol=0, atol=1e-8)
    return prob


def minimum_success(q, low, high, target):
    """Minimize the same convex binary objective over feasible action mixtures."""
    if not (0 <= q <= 1 and 0 <= low < high <= 1 and 0 <= target <= 1):
        raise ValueError("Expected probabilities and a strictly better second action")
    if high < target:
        return {"status": "infeasible", "ceiling": high}
    # Success is low + (high - low)*q. Convexity puts an active optimum at the boundary.
    lower_bound = (target - low) / (high - low)
    selected = max(q, lower_bound)
    return {
        "status": "binding" if q < lower_bound else "already_met",
        "probability_of_better_action": selected,
        "success_if_sampled": low + (high - low) * selected,
    }


def success_by_deadline(p, attempts):
    """Enumerate independent outcome paths. Stop at the first success or the deadline."""
    # Summing every full path with a success is equivalent to stopping on its first hit.
    enumerated = math.fsum(
        math.prod(p if hit else 1 - p for hit in path)
        for path in itertools.product((False, True), repeat=attempts)
        if any(path)
    )
    np.testing.assert_allclose(enumerated, 1 - (1 - p) ** attempts, rtol=0, atol=1e-14)
    return enumerated


def check():
    odds = math.log(99)
    measured = measure("99:1 target", [odds])
    assert (
        measured["status"] == "converged"
        and measured["oracle_probability_error"] < 1e-8
    )
    low, high = measured["attainable_success_under_each_action"]
    q = measured["action_probabilities"][1]
    sampled = low * (1 - q) + high * q
    np.testing.assert_allclose(
        sampled, measured["success_if_sampled"], atol=1e-14, rtol=0
    )
    impossible = minimum_success(q, low, high, 0.99)
    attainable = minimum_success(q, low, high, 0.75)
    assert impossible == {"status": "infeasible", "ceiling": 0.8}
    assert attainable["status"] == "binding"
    np.testing.assert_allclose(attainable["probability_of_better_action"], 11 / 12)
    assert minimum_success(q, low, high, 0.7)["status"] == "already_met"
    assert minimum_success(q, low, high, high)["probability_of_better_action"] == 1

    direct = controlled_action(odds)
    required = minimum_success(direct, 0, 1, 0.99)
    calibrated = controlled_action(2 * odds)
    np.testing.assert_allclose(
        calibrated, required["success_if_sampled"], rtol=0, atol=1e-8
    )
    repeated = {
        policy: [success_by_deadline(p, n) for n in range(1, 5)]
        for policy, p in (
            ("always_better", high),
            ("resample_original_policy", sampled),
        )
    }
    assert repeated["always_better"][1] < 0.99 <= repeated["always_better"][2]
    assert (
        repeated["resample_original_policy"][2]
        < 0.99
        <= repeated["resample_original_policy"][3]
    )
    return {
        "scope": "Known binary action tables. Exact model probabilities, no sampled outcomes.",
        "original_one_attempt": {
            "native_99_to_1": measured,
            "minimum_99_percent": impossible,
            "minimum_75_percent": attainable,
        },
        "perfect_control_one_attempt": {
            "native_success_with_99_to_1": direct,
            "minimum_99_percent": required,
            "native_success_with_9801_to_1": calibrated,
        },
        "at_least_one_success_by_attempts_1_to_4": {
            "independent_attempts": repeated,
            "same_hidden_failure_on_every_attempt_always_better": [high] * 4,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = check()
    result["source_sha256"] = {
        name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ("goal_success_requirement.py", "goal_odds_experiment.py")
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
