"""Run categorical goal-formulation experiments on a simulated two-condition task.

The H1 encoding comparison has sixteen noise channels. The reduced H2 model
has one revealing question, one noise question and a one-time verdict.
Only the episode drives an environment. Controls compare planning marginals.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from cffg import goals as g
from cffg.compiler import compile_template
from cffg.core import BlobRef, FactorSpec, PortRole, PortSpec, Template, VariableSpec
from cffg.engine import Engine
from cffg.runtime_types import RunStatus

ROOT = Path(__file__).resolve().parents[1]
BUDGET = 200
TOL = 1e-10
SEED = 279
ACTIONS = ("ask_informative", "ask_noise", "commit_0", "commit_1", "wait")
LAYERS = ("start", "seen_informative", "seen_noise", "committed_0", "committed_1", "settled")
CHANNELS = ("informative", "noise", "verdict")
VERDICTS = ("correct", "wrong", "pending")
BINARY = ("zero", "one")


def labels(names):
    return dict(zip(names, range(len(names)), strict=True))


def preference_rule(name, names, *, ask_cost=None, wrong=None):
    variable = g.var(name, labels=labels(names))
    if ask_cost is not None:
        rule = variable.one_of([n for n in names if n.startswith("ask_")]).penalize(nats=ask_cost)
    elif wrong is not None:
        rule = variable.prefer_values({"correct": 2.0, "wrong": wrong}, otherwise=0.0)
    else:
        rule = variable.allow()
    return rule


class Graph:
    """Small native template with explicit Forney equality wiring."""

    def __init__(self, name):
        self.t = Template(name)
        self.arrays = {}
        self.bindings = {}
        self.goals = {}

    def edge(self, name, size):
        self.t.variables[name] = VariableSpec(name, size)
        return name

    def factor(self, name, kind, edges, **parameters):
        blobs = {}
        for role, values in parameters.items():
            blob = f"{name}_{role}"
            self.t.blobs[blob] = BlobRef(blob, blob + ".npy")
            self.arrays[blob] = np.asarray(values, dtype=np.float64)
            blobs[role] = blob
        self.t.factors[name] = FactorSpec(name, kind, edges=edges, param_blobs=blobs)

    def branches(self, edge, size, count):
        copies = []
        tail = edge
        for i in range(count - 1):
            leaf = self.edge(f"{edge}_branch{i}", size)
            rest = self.edge(f"{edge}_rest{i}", size)
            self.factor(f"{edge}_eq{i}", "equality", {"a": tail, "b": leaf, "c": rest})
            copies.append(leaf)
            tail = rest
        return [*copies, tail]

    def prior(self, name, probs):
        edge = self.edge(name, len(probs))
        self.factor(f"{name}_prior", "categorical", {"out": edge}, statistic=probs)
        return edge

    def action(self, name, names, cost):
        edge = self.prior(name, np.full(len(names), 1.0 / len(names)))
        self.bindings[name] = {"edge": edge, "role": "action", "labels": labels(names)}
        self.goals[name] = preference_rule(name, names, ask_cost=cost)
        return edge

    def transition(self, name, previous, action, tables):
        edge = self.edge(name, tables.shape[1])
        self.factor(
            f"{name}_transition",
            "transition_mixture",
            {"out": edge, "in": previous, "selector": action},
            matrices=tables,
        )
        return edge

    def port(self, name, edge, role=PortRole.DATA):
        self.t.ports[name] = PortSpec(name, edge, role)

    def channel(self, name, source, likelihood, preference=None):
        edge = self.edge(name, len(likelihood))
        sensor = f"{name}_sensor"
        self.factor(sensor, "matrix_cat", {"in": source, "out": edge}, matrix=likelihood)
        if preference is None:
            self.port(name, edge)
        else:
            self.port(name, edge, PortRole.GLUE)
            self.bindings[name] = {
                "edge": edge,
                "role": "predicted_observation",
                "generator": (sensor, "out"),
            }
            self.goals[name] = preference

    def engine(self):
        template, arrays = self.t, self.arrays
        if self.goals:
            template, arrays = g.lower(
                template, arrays, bindings=self.bindings, goals=self.goals, dtype="float64"
            )
        return Engine(compile_template(template, arrays=arrays))


def finite(value):
    return float(value) if np.isfinite(value) else None


def solve(graph, output, observations=None):
    start = perf_counter()
    engine = graph.engine()
    state = engine.init_state()
    if observations is not None:
        state = engine.bind_data(state, observations)
    result = engine.run(state, BUDGET, tol=TOL)
    record = {
        "status": result.status.value,
        "iterations": result.iterations,
        "compiled_p_substituted_observations": sum(
            len(group.members) for group in engine.arena.gfe_groups
        ),
        "failure": None if result.failure is None else vars(result.failure),
        "termination": result.termination_reason.value,
        "outer_residual": finite(result.outer_residual),
        "inner_residual": finite(result.inner_residual),
        "free_energy": finite(engine.bfe(result.state)),
    }
    probs = None
    if result.status is RunStatus.CONVERGED:
        probs = np.asarray(engine.marginals(result.require_converged())[output], dtype=float)
        if not np.isfinite(probs).all() or abs(sum(probs) - 1) > 1e-8 or np.any(probs < 0):
            raise ValueError(f"invalid native marginal for {output}")
    record["build_solve_readout_s"] = perf_counter() - start
    return record, probs


def action_plan(graph, edge, actions, condition_prior, *, horizon, ask_cost, wrong):
    record, probs = solve(graph, edge)
    winner = int(np.argmax(probs)) if probs is not None else None
    return dict(
        **record,
        action_names=list(actions),
        action_probabilities=None if probs is None else probs.tolist(),
        selected_action=winner,
        selected_name=None if winner is None else actions[winner],
        condition_prior=list(condition_prior),
        horizon=horizon,
        ask_cost=ask_cost,
        wrong_utility=wrong,
        objective="native GFE (all targeted sensor and verdict outputs use P-substitution)",
        named_goals=len(graph.goals),
        selection="first exact MAP in the listed action order",
    )


def noise_control(unavailable):
    count = 16
    names = tuple(f"ask_{i}" for i in range(count)) + ("commit_0", "commit_1")
    prior = [0.99, 0.01]
    model = Graph("noise_gating")
    ds = model.branches(model.prior("d", prior), 2, count + 1)
    us = model.branches(model.action("u", names, 0.1), len(names), count + 1)
    for i in range(count):
        gates = np.zeros((len(names), 3, 2))
        gates[:, 2, :] = 1.0
        gates[i] = [[1, 0], [0, 1], [0, 0]]
        z = model.transition(f"z{i}", ds[i], us[i], gates)
        outcomes = (*BINARY, "unavailable") if unavailable else BINARY
        likelihood = (
            np.array([[0.5, 0.5, 0], [0.5, 0.5, 0], [0, 0, 1]]) if unavailable else np.full((2, 3), 0.5)
        )
        model.channel(f"symptom{i}", z, likelihood, preference_rule(f"symptom{i}", outcomes))
    gates = np.zeros((len(names), 3, 2))
    gates[:count, 2, :] = 1.0
    gates[count] = [[1, 0], [0, 1], [0, 0]]
    gates[count + 1] = [[0, 1], [1, 0], [0, 0]]
    z = model.transition("z_verdict", ds[-1], us[-1], gates)
    model.channel("verdict", z, np.eye(3), preference_rule("verdict", VERDICTS, wrong=-2.0))
    row = action_plan(model, "u", names, prior, horizon=1, ask_cost=0.1, wrong=-2.0)
    row["encoding"] = "separate_unavailable" if unavailable else "uniform_binary"
    q = row["action_probabilities"]
    row["ask_mass"] = sum(q[:count]) if q is not None else None
    row["single_ask_to_commit_0_odds"] = q[0] / q[count] if q is not None else None
    return row


def model_tables():
    """Latent index is mode * 2 + condition; an applied commit pays once."""
    size = 2 * len(LAYERS)
    transitions = np.zeros((len(ACTIONS), size, size))
    for old in range(size):
        mode, condition = divmod(old, 2)
        for action, new_mode in enumerate([1, 2, 3, 4, 0]):
            following = new_mode if mode < 3 else 5
            transitions[action, 2 * following + condition, old] = 1.0
    signal = np.full((2, size), 0.5)
    signal[:, 2:4] = np.eye(2)
    noise = np.full_like(signal, 0.5)
    verdict = np.zeros((3, size))
    verdict[2] = 1.0
    verdict[:, 6:8] = [[1, 0], [0, 1], [0, 0]]
    verdict[:, 8:10] = [[0, 1], [1, 0], [0, 0]]
    return transitions, (signal, noise, verdict)


def diagnostic_graph(prior, *, horizon, planning, ask_cost, wrong):
    model = Graph("diagnostic_plan" if planning else "diagnostic_filter")
    tables, likelihoods = model_tables()
    previous = model.prior("prior", prior)
    for k in range(1, horizon + 1):
        if planning:
            action = model.action(f"u{k}", ACTIONS, ask_cost)
        else:
            action = model.edge("applied", len(ACTIONS))
            model.port("applied", action)
        root = model.transition(f"state{k}", previous, action, tables)
        copies = model.branches(root, len(prior), 3 + int(k < horizon))
        for i, channel in enumerate(CHANNELS):
            name = f"{channel}{k}" if planning else channel
            preference = None
            if planning:
                preference = (
                    preference_rule(name, VERDICTS, wrong=wrong)
                    if channel == "verdict"
                    else preference_rule(name, BINARY)
                )
            model.channel(name, copies[i], likelihoods[i], preference)
        previous = copies[-1]
    return model


def initial(prior):
    return np.pad(np.array(prior, dtype=float), (0, 2 * (len(LAYERS) - 1)))


def condition(state):
    return np.reshape(state, (-1, 2)).sum(axis=0)


def plan_h2(prior, cost, wrong):
    model = diagnostic_graph(prior, horizon=2, planning=True, ask_cost=cost, wrong=wrong)
    return action_plan(model, "u1", ACTIONS, condition(prior), horizon=2, ask_cost=cost, wrong=wrong)


class DiagnosticWorld:
    """The simulator knows the condition. The planner receives only its filter posterior."""

    def __init__(self, seed, prior, cost, wrong):
        self.rng = np.random.default_rng(seed)
        self.condition = int(self.rng.choice(2, p=prior))
        self.cost, self.wrong = cost, wrong
        self.done = False

    def step(self, applied):
        if self.done or applied not in range(len(ACTIONS)):
            raise ValueError("invalid transition")
        reading = dict.fromkeys(CHANNELS)
        reading["verdict"] = 2  # Actual neutral 'pending' response on all non-verdict commands.
        reward = 0.0
        if applied in (0, 1):
            probability_one = self.condition if applied == 0 else 0.5
            reading[CHANNELS[applied]] = int(self.rng.random() < probability_one)
            reward = -self.cost
        elif applied in (2, 3):
            correct = applied - 2 == self.condition
            reading["verdict"] = 0 if correct else 1
            reward = 2.0 if correct else self.wrong
            self.done = True
        return reading, reward, self.done


def reference_filter(prior, applied, observation):
    """Enumerate the two fixed conditions using only observed fields."""
    weights = np.array(prior, dtype=float)
    for d in range(2):
        if observation["informative"] is not None:
            weights[d] *= (observation["informative"] == d) if applied == 0 else 0.5
        if observation["noise"] is not None:
            weights[d] *= 0.5
        if observation["verdict"] is not None:
            verdict = int(applied - 2 != d) if applied in (2, 3) else 2
            weights[d] *= verdict == observation["verdict"]
    mass = float(np.sum(weights))
    if mass <= 0:
        raise ValueError("actual observation has zero probability in the reference filter")
    return weights / mass, mass


def acted_episode(seed):
    cost, wrong = 0.1, -6.0
    prior = initial([0.5, 0.5])
    reference = condition(prior)
    world = DiagnosticWorld(seed, reference, cost, wrong)
    frames = []
    total_reward = 0.0
    limit = 4
    for tick in range(1, limit + 1):
        row = {
            "tick": tick,
            "belief_before": condition(prior).tolist(),
            "full_belief_before": prior.tolist(),
            "plan": plan_h2(prior, cost, wrong),
            "applied_action": None,
            "applied_name": None,
            "observation": None,
            "reward": None,
            "filter": None,
            "belief_after": None,
            "terminal": False,
        }
        frames.append(row)
        action = row["plan"]["selected_action"]
        if action is None:
            break
        reading, reward, done = world.step(action)
        total_reward += reward
        row.update(
            applied_action=action,
            applied_name=ACTIONS[action],
            observation=reading,
            reward=reward,
            terminal=done,
        )
        reference, mass = reference_filter(reference, action, reading)
        filt = diagnostic_graph(prior, horizon=1, planning=False, ask_cost=cost, wrong=wrong)
        info, result = solve(filt, "state1", {"applied": action, **reading})
        row["filter"] = {
            **info,
            "objective": "ordinary BFE, no goal factors",
            "reference_condition_posterior": reference.tolist(),
            "reference_observation_probability": mass,
        }
        if result is None:
            break
        prior = result
        belief = condition(prior)
        row.update(belief_after=belief.tolist(), full_belief_after=prior.tolist())
        row["filter"].update(
            condition_posterior=belief.tolist(),
            reference_max_abs_error=float(np.max(abs(belief - reference))),
        )
        if done:
            break
    if any(f["belief_after"] is None for f in frames):
        status = "inference_failed"
    else:
        status = "terminal" if world.done else "step_budget_exhausted"
    return {
        "seed": seed,
        "action_names": list(ACTIONS),
        "state_modes": list(LAYERS),
        "state_index": "2 * mode_index + condition",
        "step_limit": limit,
        "sensor_labels": {
            "informative": list(BINARY),
            "noise": list(BINARY),
            "verdict": list(VERDICTS),
        },
        "clock": "One native H2 plan per physical step, then applied command, then native H1 filter.",
        "frames": frames,
        "terminal": world.done,
        "result": {
            "status": status,
            "total_reward": total_reward,
            "simulator_condition_for_scoring": world.condition,
        },
    }


def lowering_control():
    # The scalar prediction and Bayes posterior below do not use graph messages.
    model = Graph("binary_control")
    p = np.array([0.7, 0.3])
    A = np.array([[0.9, 0.2], [0.1, 0.8]])
    latent = model.prior("hidden", p)
    edge = model.edge("report", 2)
    model.factor("sensor", "matrix_cat", {"in": latent, "out": edge}, matrix=A)
    model.port("output", edge, PortRole.GLUE)
    names = labels(("negative", "positive"))
    goal = g.var("report", labels=names).one_of(["positive"]).allow(objective="bfe")
    binding = {
        "role": "predicted_observation",
        "edge": edge,
        "labels": names,
        "generator": ("sensor", "out"),
    }
    model.t, model.arrays = g.lower(
        model.t,
        model.arrays,
        bindings={"report": binding},
        goals={"positive_report": goal},
        dtype="float64",
    )
    info, q = solve(model, latent)
    weight = p * A[1]
    reference = weight / weight.sum()
    reference_fe = -float(np.log(weight.sum()))
    return {
        **info,
        "method": "g.lower binary BFE",
        "condition_prior": p.tolist(),
        "likelihood": A.tolist(),
        "goal_weights": [0, 1],
        "native_posterior": None if q is None else q.tolist(),
        "reference_posterior": reference.tolist(),
        "reference_free_energy": reference_fe,
        "posterior_max_abs_error": None if q is None else float(np.max(abs(q - reference))),
        "free_energy_abs_error": None
        if info["free_energy"] is None
        else abs(info["free_energy"] - reference_fe),
    }


def fingerprint():
    paths = [*sorted((ROOT / "src/cffg").rglob("*.py")), Path(__file__).resolve(), ROOT / "uv.lock"]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def comparisons():
    rows = {
        "reference": plan_h2(initial([0.5, 0.5]), 0.1, -6.0),
        "expensive_question": plan_h2(initial([0.5, 0.5]), 2.5, -6.0),
        "symmetric_verdict": plan_h2(initial([0.5, 0.5]), 0.1, -2.0),
        "confident_prior": plan_h2(initial([0.99, 0.01]), 0.1, -6.0),
    }
    return rows


def assess(result):
    tol = result["numerics"]["reference_absolute_tolerance"]
    noise = result["controls"]["noise_encoding"]
    panel = result["controls"]["paired_h2"]
    reference = panel["reference"]
    lowering = result["controls"]["lowering"]
    episode = result["episode"]
    frames = episode["frames"]
    odds = [r["single_ask_to_commit_0_odds"] for r in noise]
    plans = [*noise, *panel.values(), *(r["plan"] for r in frames)]
    expensive = panel["expensive_question"]
    symmetric = panel["symmetric_verdict"]

    def probability(row, name):
        if row["action_probabilities"] is None:
            return float("nan")
        return row["action_probabilities"][row["action_names"].index(name)]

    result["contrasts"] = {
        "separate_to_binary_noise_odds_ratio": None if None in odds else odds[0] / odds[1],
        "question_cost": {
            "cases": ["reference", "expensive_question"],
            "question_probability_delta": finite(
                probability(expensive, ACTIONS[0]) - probability(reference, ACTIONS[0])
            ),
        },
        "wrong_verdict": {
            "cases": ["reference", "symmetric_verdict"],
            "combined_commit_probability_delta": finite(
                sum(probability(symmetric, a) - probability(reference, a) for a in ACTIONS[2:4])
            ),
        },
    }
    return {
        "declared_goals_lowered": len(noise) == 2
        and all(
            r["named_goals"] == 18 and r["compiled_p_substituted_observations"] == 17 for r in noise
        )
        and all(
            r["named_goals"] == 8 and r["compiled_p_substituted_observations"] == 6
            for r in panel.values()
        ),
        "all_plans_converged": all(r["status"] == "converged" for r in plans),
        "lower_matches_enumeration": lowering["status"] == "converged"
        and lowering["posterior_max_abs_error"] < tol
        and lowering["free_energy_abs_error"] < tol,
        "noise_gate_increases_single_ask_odds": None not in odds and odds[0] > odds[1],
        "question_probability_decreases_with_cost": probability(expensive, ACTIONS[0])
        < probability(reference, ACTIONS[0]),
        "committed_verdict_mass_higher_when_wrong_is_cheaper": sum(
            probability(symmetric, a) for a in ACTIONS[2:4]
        )
        > sum(probability(reference, a) for a in ACTIONS[2:4]),
        "episode_finished": episode["terminal"] and episode["result"]["status"] == "terminal",
        "observed_first_question": len(frames) >= 2
        and frames[0]["applied_name"] == "ask_informative"
        and frames[0]["observation"]["informative"] in (0, 1),
        "replan_received_filtered_carry": all(
            a.get("full_belief_after") == b["full_belief_before"] for a, b in itertools.pairwise(frames)
        ),
        "replan_committed_correct_verdict": frames[-1]["terminal"]
        and frames[-1]["observation"]["verdict"] == 0,
        "filter_matches_enumeration": all(
            r["filter"] is not None and r["filter"].get("reference_max_abs_error", 1.0) < tol
            for r in frames
        ),
    }


def run(output):
    if Path(g.__file__).resolve() != ROOT / "src/cffg/goals/__init__.py":
        raise RuntimeError("goal API must come from the same checkout as the experiment driver")
    sha = fingerprint()
    revision = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    result = {
        "schema_version": 1,
        "status": "incomplete",
        "scope": "Synthetic development only. H1 compares two 16-noise-sensor graphs; H2 compares a smaller "
        "fixed graph across utility or prior changes. Episode uses a seeded simulator, observes only "
        "the applied question and verdict port, and replans after real feedback. Unqueried binary "
        "forecasts are a model convention; unqueried ports are missing during filtering.",
        "model": {
            "condition_values": [0, 1],
            "verdict_labels": list(VERDICTS),
            "encoding_control": "All 16 queried channels are fair coins for both conditions; "
            "each unqueried channel uses the encoding named on the row.",
            "paired_control": "Every H2 row has the same two-stage model. Only the named "
            "cost, wrong-verdict utility, or condition prior changes from reference.",
            "episode": "The informative question returns the simulator's fixed hidden bit. The noise "
            "question returns an independent fair coin. Non-commit steps return pending. "
            "Reward is minus the ask cost, zero for waiting, or the applied verdict utility.",
            "energy": "The native planning ledger includes normalized preferences. Different "
            "alphabets and preference normalizers change absolute free energies.",
        },
        "provenance": {
            "git_head": revision,
            "source_sha256": sha,
            "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "api_sha256": {
                str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted((ROOT / "src/cffg/goals").glob("*.py"))
            },
            "jax": jax.__version__,
            "numpy": np.__version__,
            "backend": jax.default_backend(),
            "started_utc": datetime.now(UTC).isoformat(),
        },
        "numerics": {
            "dtype": "float64",
            "max_iterations": BUDGET,
            "requested_tolerance": TOL,
            "reference_absolute_tolerance": 1e-8,
        },
        "controls": {},
        "checks": {},
    }
    try:
        result["controls"]["lowering"] = lowering_control()
        result["controls"]["noise_encoding"] = [noise_control(True), noise_control(False)]
        result["controls"]["paired_h2"] = comparisons()
        result["episode"] = acted_episode(SEED)
        result["checks"] = assess(result)
        result["checks"]["source_unchanged"] = sha == fingerprint()
        result["status"] = "ok" if all(result["checks"].values()) else "failed_checks"
    except Exception as exc:
        result.update(status="error", error={"type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        result["provenance"]["finished_utc"] = datetime.now(UTC).isoformat()
        save(output, result)
    return result


def save(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path.home() / "agent-share/cffg-goal-formulation/experiments.json",
    )
    output = parser.parse_args().output
    jax.config.update("jax_enable_x64", True)
    result = run(output)
    print(json.dumps({"status": result["status"], "checks": result["checks"], "output": str(output)}))
    raise SystemExit(0 if result["status"] == "ok" else 1)
