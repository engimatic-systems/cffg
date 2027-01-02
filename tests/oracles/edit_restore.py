"""Reconstruct a held decision from model bundles, a checkpoint and the next inputs."""

from dataclasses import asdict, replace
from importlib.metadata import version
import json
from pathlib import Path

import jax
import numpy as np

from cffg import RollingAgent, load_bundle
from cffg.core import Event, EventId, ScopedAddress, expand_plates
from cffg.core.metadata import kernel_identity
from cffg.kernels.neural_artifacts import array_digest
from cffg.vm.params import with_log_priors
from cffg.vm.readouts.predictive import log_predictive
from cffg.vm.runtime_types import InferenceError


def versions(templates):
    names = {f.type for t in templates for f in expand_plates(t).factors.values()}
    return {"packages": {p: version(p) for p in ("cffg", "jax", "jaxlib", "numpy")},
            "kernels": {n: list(k) for n in sorted(names) if (k := kernel_identity(n))}}


def read_event(row):
    return Event(EventId(**row["id"]), row["capture"], row["delivery"], row["value"])


def next_step(agent, model, row):
    decision = agent.propose(expected=agent.boundary())
    applied = row["applied"]
    event = read_event(row["event"])
    engine = agent.filter
    state = engine.init_state()
    params = agent.learnables.write(engine, state.params)
    priors = {b.prior: np.log(agent.beliefs[b.name]) for b in model.agent.beliefs}
    state = replace(state, params=with_log_priors(engine, params, priors))
    state = engine.bind_data(state, {model.agent.action_port: applied})
    missing = engine.run(state, 50, tol=1e-5).require_converged()
    port = next(s.port for s in model.clock.sources if s.name == event.id.source)
    predictive = log_predictive(engine, missing, port, event.value)
    agent.observe(applied, events=[event], expected=agent.boundary())
    result = agent.last_filter_result
    ledger = engine.fe_breakdown(result.require_converged())
    entries = sorted((e.owner_kind, e.owner_name, e.total, e.bound_direction) for e in ledger.entries)
    return dict(logp=predictive, probabilities=decision.probabilities.tolist(),
                request=decision.command, applied=agent.cursor.execution.applied,
                status=result.status.value, tick=agent.tick, total=ledger.total, entries=entries,
                learned={name: p["alpha"].tolist() for name, p in agent.learnables.params.items()},
                rng=agent.rng.bit_generator.state)


def failure(agent, model, row):
    agent.propose(expected=agent.boundary())
    before = agent.cursor, array_digest(agent.learnables.state_dict()), agent.rng.bit_generator.state
    belief = agent.belief.copy()
    try:
        agent.observe(row["applied"], events=[read_event(row["impossible"])], expected=agent.boundary())
    except InferenceError as error:
        result = error.result
        proof = result.support_witness
        addresses = [ScopedAddress.resolve(model, name, "factors").record() for name in proof.factors]
        after = agent.cursor, array_digest(agent.learnables.state_dict()), agent.rng.bit_generator.state
        if before != after or not np.array_equal(belief, agent.belief):
            raise ValueError("failed tick changed the cutoff")
        return dict(status=result.status.value, failure=asdict(result.failure), proof=asdict(proof),
                    declarations=addresses)
    raise ValueError("expected empty support")


def restore(directory):
    row = json.loads((directory/"inputs.json").read_text())
    with jax.enable_x64(row["x64"]):
        paths = [directory/f"{w}.cffgz" for w in ("plan", "filter")]
        templates = [load_bundle(path).template for path in paths]
        if versions(templates) != row["versions"]:
            raise ValueError("implementation differs")

        def resume():
            agent = RollingAgent.from_bundles(*paths, select=row["select"], seed=0)
            agent.restore(directory/"boundary.npz")
            return agent

        return [f(resume(), templates[1], row) for f in (next_step, failure)]


if __name__ == "__main__":
    print(json.dumps(restore(Path.cwd()), allow_nan=False))
