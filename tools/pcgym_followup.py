"""Paired numerical controls on one retained CSTR window and a static UA tape."""

from __future__ import annotations

import argparse
from dataclasses import replace
from functools import cache
from hashlib import file_digest
import json
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import quad
from scipy.special import logsumexp, ndtr

import cstr_runtime_fixture as reactor
from cffg import Engine, FunctionSpec, RollingAgent, compile_template, save_bundle
from cffg.kernels import MeanImplementation, register_mean_function
from cffg.agents.bounded_actions import BoundStatus
from cffg.agents.bounded_chain import BoundedChainRegion, BoundedCoordinate
from cffg.agents.colony import Colony
from cffg.core import BlobRef, FactorSpec, GaussianFilterSpec, GaussianPlanSpec
from cffg.core import PortRole, PortSpec, Template, VariableSpec
from cffg.kernels.finite_hypotheses import FiniteHypotheses
from cffg.kernels.static_parameter_particles import StaticParameterParticles


HORIZON = 2
REACTOR_ROOT = Path.home() / "agent-share" / "cffg-reactor-paired"
WINDOW = REACTOR_ROOT / "run/seed-01/directed/decision-20.json"
ACTION = f"s{reactor.PAST}c"
UA_TRUE = 48300.
UA_BOUNDS = (46000., 54000.)
UA_SEED = 7130


def timed(operation, synchronize=jax.block_until_ready):
    start = perf_counter()
    value = operation()
    synchronize(value)
    return value, perf_counter() - start


def prepared(dtype):
    template, arrays = reactor.model(horizon=HORIZON)
    return template, {key: np.asarray(value, dtype=dtype) for key, value in arrays.items()}


def tangent(x, parameters):
    def predict(value):
        return reactor.cstr_rk4(value, parameters, reactor.CONFIGURATION)

    a = np.asarray(jax.jacfwd(predict)(x))
    return a, np.asarray(predict(x)) - a @ x


def fixed_model(template, arrays, expansion_point):
    a, b = tangent(expansion_point, arrays["theta"])
    values = {**arrays, "A": a, "b": b}
    del values["theta"]
    factors = {
        name: replace(factor, type="gaussian_linear", function=None,
                      param_blobs={"matrix": "A", "offset": "b", "cov": factor.param_blobs["cov"]})
        if factor.type == "gaussian_nonlinear" else factor
        for name, factor in template.factors.items()
    }
    blobs = {key: BlobRef(key, f"blobs/{key}.npy") for key in values}
    return replace(template, factors=factors, constraints=[], blobs=blobs), values


def gaussian_observation(mean, covariance, matrix, noise, reading):
    innovation = reading - matrix @ mean
    cross = covariance @ matrix.T
    total = matrix @ cross + noise
    gain = np.linalg.solve(total, cross.T).T
    evidence = .5 * (len(reading) * np.log(2 * np.pi) + np.linalg.slogdet(total)[1]
                     + innovation @ np.linalg.solve(total, innovation))
    return mean + gain @ innovation, covariance - gain @ cross.T, evidence


def affine_oracle(arrays, data):
    """Chronological Kalman update followed by independent RTS smoothing."""
    a = {key: np.asarray(value, dtype=np.float64) for key, value in arrays.items()}
    mean, covariance = a["m0"], a["P0"]
    predicted, filtered = [], []
    evidence = 0.
    for index in range(reactor.PAST + HORIZON + 1):
        predicted.append((mean, covariance))
        reading = data[f"e{index}"]
        if reading is not None:
            kind = "past" if index < reactor.PAST else "now" if index == reactor.PAST else "goal"
            mean, covariance, energy = gaussian_observation(
                mean, covariance, a[f"G_{kind}"], a[f"R_{kind}"], reading
            )
            evidence += energy
        filtered.append((mean, covariance))
        mean = a["A"] @ mean + a["b"]
        covariance = a["A"] @ covariance @ a["A"].T + a["Q" if index < reactor.PAST else "Qp"]

    mean, covariance = filtered[-1]
    for index in range(len(filtered) - 2, reactor.PAST - 1, -1):
        previous, old_covariance = filtered[index]
        prediction, predicted_covariance = predicted[index + 1]
        gain = np.linalg.solve(predicted_covariance, a["A"] @ old_covariance).T
        mean = previous + gain @ (mean - prediction)
        covariance = old_covariance + gain @ (covariance - predicted_covariance) @ gain.T
    return mean, covariance, evidence


def window_run(engine, data):
    initial, setup = timed(engine.init_state)
    bound, binding = timed(lambda: engine.bind_data(initial, data))
    result, inference = timed(lambda: engine.run(bound, reactor.BUDGET, tol=reactor.TOLERANCE),
                              lambda value: jax.block_until_ready(value.state))
    result.require_converged()
    assert result.free_energies and np.isfinite(result.free_energies[-1])
    value, readout = timed(lambda: engine.gaussian_marginal(result.state, ACTION))
    mean, covariance = value
    raw = float(mean[3])
    residual = float(result.outer_residual) if np.isfinite(result.outer_residual) else None
    timeline = {"init_s": setup, "bind_s": binding, "inference_s": inference, "readout_s": readout}
    report = dict(status=result.status.value, reason=result.termination_reason.value,
                  iterations=result.iterations, outer_residual=residual,
                  free_energy=float(result.free_energies[-1]), directed_attempts=result.directed_attempts,
                  raw_command=raw, applied_command=float(np.clip(raw, -1., 1.)), timings=timeline)
    return result, mean, covariance, report


def box_mass(mean, covariance):
    variance = covariance[0, 0]
    sd = np.sqrt(covariance[1, 1] - covariance[1, 0]**2 / variance)

    def integrand(first):
        x = first - mean[0]
        center = mean[1] + covariance[1, 0] / variance * x
        density = np.exp(-x*x / (2*variance)) / np.sqrt(2*np.pi*variance)
        return density * (ndtr((1. - center) / sd) - ndtr((-1. - center) / sd))

    return quad(integrand, -1., 1., epsabs=1e-12, epsrel=1e-12)[0]


def bounded_readout(region, engine, result, report, dtype):
    if report["reason"] != "directed_chain_certified":
        return dict(status="unavailable", reason=report["reason"], command=None)
    decision, seconds = timed(lambda: region.evaluate(engine, result))
    bounded = decision.bounded
    assert bounded.status == BoundStatus.SUCCESS
    assert -1. <= float(bounded.command) <= 1.
    tol = max(512 * np.finfo(dtype).eps, 2e-9)
    reference = box_mass(np.asarray(decision.gaussian_mean[:2], dtype=np.float64),
                         np.asarray(decision.gaussian_covariance[:2, :2], dtype=np.float64))
    np.testing.assert_allclose(float(bounded.log_mass), np.log(reference), atol=tol, rtol=tol)
    np.testing.assert_allclose(float(bounded.free_energy), report["free_energy"] - float(bounded.log_mass),
                               atol=tol, rtol=tol)
    return dict(status=BoundStatus(int(bounded.status)).name, box_readout_s=seconds,
                command=float(bounded.command), log_mass=float(bounded.log_mass),
                reference_log_mass=float(np.log(reference)), free_energy=float(bounded.free_energy))


def planning(data, dtype):
    (template, arrays), fixture_s = timed(lambda: prepared(dtype))
    center = np.r_[data[f"e{reactor.PAST}"], 0., 0.].astype(dtype)
    (fixed, constants), tangent_s = timed(lambda: fixed_model(template, arrays, center))
    coordinates = tuple(BoundedCoordinate(f"s{i}c", 3, -1., 1.)
                        for i in range(reactor.PAST, reactor.PAST + HORIZON))
    region = BoundedChainRegion(template, coordinates)
    adaptive, adaptive_compile_s = timed(lambda: region.compile(arrays=arrays))
    fixed_engine, fixed_compile_s = timed(lambda: Engine(compile_template(fixed, arrays=constants)))
    outcomes = {}
    for label, engine in (("adaptive", adaptive), ("fixed_tangent", fixed_engine)):
        result, mean, covariance, report = window_run(engine, data)
        _, warm_mean, warm_covariance, warm = window_run(engine, data)
        np.testing.assert_array_equal(warm_mean, mean)
        np.testing.assert_array_equal(warm_covariance, covariance)
        assert warm["free_energy"] == report["free_energy"]
        report["first_s"] = report.pop("timings")
        report["warm_from_fresh_state_s"] = warm["timings"]
        point = center.copy()
        point[3] = report["applied_command"]
        successor = np.asarray(reactor.cstr_rk4(point, arrays["theta"], reactor.CONFIGURATION))
        report["next_Ca_error"] = .15 * float(abs(successor[0] - data[f"e{reactor.PAST + 1}"][0]))
        outcomes[label] = report
        if engine is fixed_engine:
            ref_mean, ref_cov, ref_fe = affine_oracle(constants, data)
            tol = max(512 * np.finfo(dtype).eps, 2e-9)
            np.testing.assert_allclose(mean, ref_mean, atol=tol, rtol=tol)
            np.testing.assert_allclose(covariance, ref_cov, atol=tol, rtol=tol)
            np.testing.assert_allclose(report["free_energy"], ref_fe, atol=tol, rtol=tol)
            report["oracle"] = dict(mean_abs=float(np.max(abs(mean - ref_mean))),
                                    covariance_abs=float(np.max(abs(covariance - ref_cov))),
                                    free_energy_abs=float(abs(report["free_energy"] - ref_fe)))
        else:
            bounds = bounded_readout(region, engine, result, report, dtype)
    return dict(arms=outcomes, setup_s=dict(fixture=fixture_s, frozen_tangent=tangent_s,
                                          adaptive_compile=adaptive_compile_s, fixed_compile=fixed_compile_s),
                bounds=bounds)


def ua_shape(input_dim, output_dim, configuration):
    if (input_dim, output_dim) != (4, 2) or configuration:
        raise ValueError("static UA uses augmented CSTR input and two sensor coordinates")
    return (1,)


def ua_mean(x, ua, configuration):
    params = jnp.asarray(reactor.PARAMETERS, dtype=x.dtype).at[2].set(jnp.log(ua[0]))
    physics = {**reactor.CONFIGURATION,
               "x_lo": jnp.asarray(reactor.CONFIGURATION["x_lo"], dtype=x.dtype),
               "x_hi": jnp.asarray(reactor.CONFIGURATION["x_hi"], dtype=x.dtype)}
    return reactor.cstr_rk4(x, params, physics)[:2]


@cache
def ua_implementation():
    function = FunctionSpec("pcgym.cstr.static_ua", "1.0.0")
    register_mean_function(MeanImplementation(function.impl_id, function.version, ua_shape, ua_mean))
    return function


def reference_reactor(inputs, ua):
    """Independent NumPy RK4 for the retained conditional observation model."""
    ca, temp = (.85 + .15 * inputs[0], 325. + 25. * inputs[1])
    coolant = 298.5 + 3.5 * inputs[3]
    ua = np.atleast_1d(ua).astype(np.float64)
    x = np.tile([ca, temp], (len(ua), 1))

    def rhs(y):
        concentration, temperature = y.T
        reaction = 7.2e10 * np.exp(-8750. / temperature) * concentration
        return np.column_stack((
            1. - concentration - reaction,
            350. - temperature + 5e4 / 239. * reaction + ua * (coolant - temperature) / 23900.,
        ))

    step = (26. / 60.) / 4.
    for _ in range(4):
        first = rhs(x)
        second = rhs(x + step / 2. * first)
        third = rhs(x + step / 2. * second)
        last = rhs(x + step * third)
        x += step / 6. * (first + 2. * second + 2. * third + last)
    return (x - [0.85, 325.]) / [.15, 25.] + [inputs[2], 0.]


def static_ua(dtype):
    inputs = np.asarray([
        [-.27, .12, 0., -.65], [.11, .28, 0., .50],
        [.23, .13, 0., .00], [.19, .18, 0., .75], [.03, .04, 0., -.20],
    ], dtype=dtype)
    sensor = np.asarray([.012, .015], dtype=dtype)
    covariance = np.diag(sensor**2)
    errors = np.random.default_rng(UA_SEED).normal(size=(len(inputs), 2))
    observations = (np.stack([reference_reactor(x, UA_TRUE)[0] for x in inputs]) + sensor*errors).astype(dtype)
    lower, upper = UA_BOUNDS
    width = upper - lower
    log_normalizer = np.log(2 * np.pi) + np.log(sensor.astype(np.float64)).sum()

    def score(y, predicted):
        residual = (y - predicted) / sensor
        return -.5 * (residual**2).sum(axis=-1) - log_normalizer

    nodes, weights = np.polynomial.legendre.leggauss(64)
    q = (nodes + 1.) / 2.
    grid = (np.arange(64) + .5) / 64
    candidates = (lower + width * grid).astype(dtype)
    exact_parameters = lower + width * q
    exact_logs = np.log(weights / 2 * 6 * q * (1 - q))
    for x, y in zip(inputs, observations, strict=True):
        exact_logs += score(y, reference_reactor(x, exact_parameters))
    exact_evidence = logsumexp(exact_logs)
    exact_weights = np.exp(exact_logs - exact_evidence)
    exact_mean = exact_weights @ exact_parameters
    exact_sd = np.sqrt(exact_weights @ (exact_parameters - exact_mean)**2)

    finite, finite_setup = timed(lambda: FiniteHypotheses(candidates[:, None], covariance,
                                                          prior=6 * grid * (1 - grid), dtype=dtype))
    particles, particle_setup = timed(lambda: StaticParameterParticles(
        ua_implementation(), [UA_BOUNDS], [[2., 2.]], covariance, input_dim=4,
        n_particles=1024, key=jax.random.key(UA_SEED), dtype=dtype,
    ))
    predict = jax.jit(jax.vmap(lambda x, ua: ua_mean(x, ua, {}), in_axes=(None, 0)))
    finite_s, prediction_s, particle_s, counts = [], [], [], []
    for x, y in zip(inputs, observations, strict=True):
        prediction, latency = timed(lambda: predict(x, candidates[:, None]))
        prediction_s.append(latency)
        np.testing.assert_allclose(prediction, reference_reactor(x, candidates),
                                   atol=max(2e-10, 128*np.finfo(dtype).eps), rtol=0.)
        _, latency = timed(lambda: finite.update(prediction, y))
        finite_s.append(latency)
        report, latency = timed(lambda: particles.update(x, y))
        particle_s.append(latency)
        counts.append(dict(ess=report.ess, resampled=report.ancestors is not None, accepted=report.accepted))

    arms = {}
    for name, bank, values, setup, steps in (
        ("fixed_grid", finite, candidates, finite_setup, finite_s),
        ("particles", particles, particles.particles[:, 0], particle_setup, particle_s),
    ):
        weights = np.exp(bank.log_weights)
        mean = weights @ values
        sd = np.sqrt(weights @ (values - mean)**2)
        mean_error, sd_error, evidence_error = abs(mean-exact_mean), abs(sd-exact_sd), abs(bank.log_evidence-exact_evidence)
        assert bank.n_observed == len(inputs)
        if name == "fixed_grid":
            assert mean_error <= .02 * exact_sd and sd_error <= .02 * exact_sd and evidence_error <= .01
        else:
            assert mean_error <= .15 * exact_sd and sd_error <= .15 * exact_sd and evidence_error <= .15
        arms[name] = dict(mean=float(mean), sd=float(sd), log_evidence=bank.log_evidence,
                          mean_abs_error=float(mean_error), sd_abs_error=float(sd_error),
                          log_evidence_abs_error=float(evidence_error), setup_s=setup, update_s=steps)
    arms["fixed_grid"]["prediction_s"] = prediction_s
    arms["particles"]["counts"] = counts
    return dict(inputs=inputs.tolist(), observations=observations.tolist(), true_UA=UA_TRUE,
                covariance=covariance.tolist(), prior_bounds=UA_BOUNDS, seed=UA_SEED, arms=arms,
                oracle=dict(mean=float(exact_mean), sd=float(exact_sd), log_evidence=float(exact_evidence)))


def facade_window(plan, matrix, offset, center, dtype):
    name = "goal" if plan else "reading"
    sensor = np.eye(4, dtype=dtype)[[0] if plan else [0, 1]]
    inputs = ("Ca", "T", "bias", "coolant")
    template = Template(
        "CSTR frozen tangent " + name,
        variables={"x": VariableSpec("x", dim=4), "next": VariableSpec("next", dim=4),
                   "y": VariableSpec("y", dim=len(sensor))},
        factors={
            "prior": FactorSpec("prior", "gaussian", {"out": "x"}, param_blobs={"mean": "m", "cov": "P"}),
            "motion": FactorSpec("motion", "gaussian_linear", {"in": "x", "out": "next"},
                                 param_blobs={"matrix": "A", "offset": "b", "cov": "Q"}),
            "sense": FactorSpec("sense", "gaussian_linear", {"in": "next", "out": "y"},
                                param_blobs={"matrix": "H", "offset": "z", "cov": "R"}),
        },
        ports={name: PortSpec(name, "y", PortRole.DATA)},
    )
    # The carried fourth coordinate is the next free coolant command.
    a, b = matrix.copy(), offset.copy()
    a[3], b[3] = 0., 0.
    cov = np.diag(np.array([.02, .02, .001, .25], dtype=dtype))
    process = np.diag(np.array([1e-4, 1e-4, 4e-6, .25], dtype=dtype))
    values = dict(m=center, P=cov, A=a, b=b, Q=process, H=sensor,
                  z=np.zeros(len(sensor), dtype=dtype), R=np.eye(len(sensor), dtype=dtype) * .002)
    if plan:
        template.agent = GaussianPlanSpec(inputs, "prior", ("coolant",), "x", (3,), (name,))
    else:
        values["B"] = a[:, 3:].copy()
        a[:, 3] = 0.
        template.agent = GaussianFilterSpec(inputs, "prior", ("coolant",), "next", "motion", "B", name)
    template.blobs = {key: BlobRef(key, f"blobs/{key}.npy") for key in values}
    return template, values


def facade(data, dtype):
    center = np.r_[data[f"e{reactor.PAST}"], 0., 0.].astype(dtype)
    a, b = tangent(center, reactor.PARAMETERS.astype(dtype))
    plan, values = facade_window(True, a, b, center, dtype)
    filt, parameters = facade_window(False, a, b, center, dtype)
    preview = {"goal": data[f"e{reactor.PAST + 1}"][:1]}
    engine, engine_setup = timed(lambda: Engine(compile_template(plan, arrays=values)))
    initial, bind = timed(lambda: engine.bind_data(engine.init_state(), preview))
    result, engine_s = timed(lambda: engine.run(initial, 20, tol=reactor.TOLERANCE),
                             lambda value: jax.block_until_ready(value.state))
    result.require_converged()
    (mean, cov), readout_s = timed(lambda: engine.gaussian_marginal(result.state, "x"))

    colony = Colony()
    one, spawn = timed(lambda: colony.spawn(plan, values, observations=preview))
    different = {**values, "m": values["m"] + np.array([.03, .01, 0., 0.], dtype=dtype)}
    two, reuse = timed(lambda: colony.spawn(plan, different, observations=preview))
    assert len(colony.engines) == 1
    result_by_instance, colony_s = timed(lambda: colony.run(20, tol=reactor.TOLERANCE),
                                        lambda value: jax.block_until_ready([r.state for r in value.values()]))
    first = result_by_instance[one]
    for member in (one, two):
        result_by_instance[member].require_converged()
    batch_mean, batch_cov = colony.gaussian_marginals(one, edges=("x",))["x"]
    tol = 128 * np.finfo(dtype).eps
    np.testing.assert_allclose(batch_mean, mean, atol=tol, rtol=0.)
    np.testing.assert_allclose(batch_cov, cov, atol=tol, rtol=0.)
    np.testing.assert_allclose(first.free_energies[-1], result.free_energies[-1],
                               atol=tol, rtol=0.)
    sensor = values["H"]
    observation = preview["goal"] - sensor @ values["b"]
    noise = sensor @ values["Q"] @ sensor.T + values["R"]
    for member, source in ((one, values), (two, different)):
        expected_mean, expected_cov, energy = gaussian_observation(
            source["m"], source["P"], sensor @ source["A"], noise, observation
        )
        measured_mean, measured_cov = colony.gaussian_marginals(member, edges=("x",))["x"]
        np.testing.assert_allclose(measured_mean, expected_mean, atol=tol, rtol=0.)
        np.testing.assert_allclose(measured_cov, expected_cov, atol=tol, rtol=0.)
        np.testing.assert_allclose(result_by_instance[member].free_energies[-1], energy, atol=tol, rtol=0.)

    with TemporaryDirectory() as folder:
        path = Path(folder)
        paths = (path / "plan.cffgz", path / "filter.cffgz")
        save_bundle(paths[0], plan, values)
        save_bundle(paths[1], filt, parameters)
        agent, agent_setup = timed(lambda: RollingAgent.from_gaussian_bundles(*paths))
        decision, propose_s = timed(lambda: agent.propose(preview))
        np.testing.assert_allclose(decision.command, mean[3:4], atol=tol, rtol=0.)
        np.testing.assert_allclose(decision.free_energy, result.free_energies[-1], atol=tol, rtol=0.)
        receipt = path / "agent.npz"
        agent.checkpoint(receipt)
        resumed = RollingAgent.from_gaussian_bundles(*paths)
        resumed.restore(receipt)
        np.testing.assert_array_equal(resumed.propose(preview).command, decision.command)

        applied = np.array([.25], dtype=dtype)
        forecast = parameters["A"] @ center + parameters["b"] + parameters["B"] @ applied
        reading = forecast[:2] + np.array([.025, -.018], dtype=dtype)
        forecast_cov = parameters["A"] @ parameters["P"] @ parameters["A"].T + parameters["Q"]
        expected_m, expected_cov, _ = gaussian_observation(forecast, forecast_cov, parameters["H"],
                                                            parameters["R"], reading)
        (new_m, new_cov), observe_s = timed(lambda: agent.observe(applied, reading, tick=decision.tick))
        saved_m, saved_cov = resumed.observe(applied, reading, tick=decision.tick)
        np.testing.assert_array_equal(saved_m, new_m)
        np.testing.assert_array_equal(saved_cov, new_cov)
        np.testing.assert_allclose(new_m, expected_m, atol=tol, rtol=0.)
        np.testing.assert_allclose(new_cov, expected_cov, atol=tol, rtol=0.)
    return dict(command=np.asarray(decision.command).tolist(), applied=applied.tolist(), reading=reading.tolist(),
                belief_mean_abs=float(np.max(abs(new_m-expected_m))),
                belief_covariance_abs=float(np.max(abs(new_cov-expected_cov))),
                status=result.status.value, energy=float(decision.free_energy),
                timings=dict(engine_setup_s=engine_setup, bind_s=bind, engine_inference_s=engine_s,
                             readout_s=readout_s, colony_spawn_s=spawn, colony_reuse_s=reuse,
                             colony_inference_s=colony_s, facade_setup_s=agent_setup,
                             facade_propose_s=propose_s, facade_observe_s=observe_s))


def check(data, dtype):
    with jax.enable_x64(dtype is np.float64):
        return dict(planning=planning(data, dtype), static_ua=static_ua(dtype), facade=facade(data, dtype))


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", type=Path, default=WINDOW)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dtype", choices=("float32", "float64"), required=True)
    args = parser.parse_args()
    dtype = np.dtype(args.dtype).type
    archive = json.loads(args.window.read_text())
    if (archive["seed"], archive["tick"], archive["status"]) != (1, 20, "checked"):
        raise ValueError("expected the archived certified seed 1 tick 20 window")
    data = {name: np.asarray(archive["data"][name], dtype=dtype) if archive["data"][name] is not None else None
            for name in (f"e{i}" for i in range(reactor.PAST + HORIZON + 1))}
    start = perf_counter()
    report = check(data, dtype)
    report["wall_s"] = perf_counter() - start
    report["provenance"] = dict(
        head=subprocess.check_output(("git", "rev-parse", "HEAD"), text=True).strip(),
        script_sha256=sha256(Path(__file__)), window_sha256=sha256(args.window),
        platform=platform.platform(), backend=jax.default_backend(), jax=jax.__version__,
        python=platform.python_version(), numpy=np.__version__, dtype=args.dtype,
    )
    report["protocol"] = dict(seed=1, tick=20, horizon=HORIZON, past=reactor.PAST,
                              budget=reactor.BUDGET, tolerance=reactor.TOLERANCE,
                              conditional_model="CSTR normalized RK4, nominal constants", window=str(args.window))
    payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    with args.output.open("x") as stream:
        stream.write(payload + "\n")


if __name__ == "__main__":
    main()
