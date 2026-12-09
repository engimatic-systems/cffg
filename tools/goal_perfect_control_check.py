"""Re-execute both deterministic action channels in the archived goal report."""

import json
import math
from pathlib import Path

import jax
import numpy as np
from goal_odds_experiment import binary_world

from cffg import Engine, compile_template, goals


def replay(working_action):
    template, arrays = binary_world()
    # Columns are actions. Rows are the two possible observations, miss and success.
    arrays["A"] = np.eye(2) if working_action == 1 else np.fliplr(np.eye(2))
    outcome = goals.var("outcome", labels={"miss": 0, "success": 1})
    source, points = goals.lower(
        template,
        arrays,
        bindings={"outcome": {"role": "predicted_observation", "edge": "outcome"}},
        goals={"target": outcome.prefer_values({"success": math.log(99)}, otherwise=0)},
        dtype=np.float64,
    )
    engine = Engine(compile_template(source, arrays=points))
    result = engine.run(engine.init_state(), 100, tol=1e-10)
    q = np.asarray(engine.marginals(result.require_converged())["action"])
    command = int(np.argmax(q))
    observation = ("miss", "success")[int(np.argmax(arrays["A"][:, command]))]
    return result.status.value, q, command, observation


def main():
    archive = Path(__file__).resolve().parents[1] / "notes/goal-formulation"
    record = json.loads((archive / "perfect-control-execution.json").read_text())
    assert record["preference_success"] == 0.99 and record["habit"] == [0.5, 0.5]
    assert record["execution"] == "argmax of variational action marginal"
    assert [r["working_action"] for r in record["runs"]] == [0, 1]
    with jax.enable_x64(True):
        for row in record["runs"]:
            working = row["working_action"]
            status, q, command, outcome = replay(working)
            assert status == row["status"] == "converged"
            np.testing.assert_allclose(q, row["q_action"], rtol=0, atol=1e-10)
            np.testing.assert_allclose(
                q[working], math.sqrt(99) / (1 + math.sqrt(99)), rtol=0, atol=1e-8
            )
            assert command == row["applied_action"] == working
            assert outcome == row["observed_outcome"] == "success"
            print(
                f"q(action {working}) = {q[working]:.9f}, applied {command}, observed {outcome}"
            )


if __name__ == "__main__":
    main()
