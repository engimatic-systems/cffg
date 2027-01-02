"""Linear Gaussian predictive information against dense and scalar oracles."""

from dataclasses import replace

import jax
import numpy as np
import pytest
from scipy.linalg import block_diag

from cffg import Engine
from cffg.core import FactorSpec, PortRole, PortSpec, Template, VariableSpec, observe_interior
from cffg.models import lgssm
from test_multiparent_gaussian import factor, gaussian_tree, joint_prior


def chain(n=3, d=1, gain=1., noise=1.):
    return lgssm(n_steps=n, f=.99*np.eye(d), q=.25*np.eye(d), h=gain*np.eye(d),
                 r=noise*np.eye(d), m0=np.arange(d), p0=np.eye(d))


def dense_information(cov, query, sensor, known):
    def log_det(given):
        cross = cov[np.ix_(sensor, given)]
        conditional = cov[np.ix_(sensor, sensor)] - cross @ np.linalg.solve(
            cov[np.ix_(given, given)], cross.T)
        sign, value = np.linalg.slogdet(conditional)
        assert sign > 0
        return value
    return .5 * (log_det(known) - log_det([*known, *query]))


@pytest.mark.parametrize("x64", [True, False])
@pytest.mark.parametrize("scale", [1., 1000.])
def test_dense_smoother_direct_reverse_remote_and_rank_one_sensor(x64, scale):
    n, d = 4, 2
    f = np.array([[.8, .2], [.1, .7]])
    h = np.array([[1., -.3], [2., -.6]]) / scale
    q = scale**2 * np.array([[.25, .1], [.1, .5]])
    p = scale**2 * np.diag([2., .25])
    r = np.array([[1., .3], [.3, .5]])
    model, arrays = lgssm(n_steps=n, f=f, q=q, h=h, r=r, m0=np.zeros(d), p0=p)
    # Order all latent states first, then all readings. Each block has its own noise.
    dynamics = np.kron(np.eye(n, k=-1), f)
    latent = np.linalg.solve(np.eye(n*d)-dynamics, np.eye(n*d))
    transform = np.block([[latent, np.zeros_like(latent)],
                          [np.kron(np.eye(n), h) @ latent, np.eye(n*d)]])
    cov = transform @ block_diag(p, *[q]*(n-1), *[r]*n) @ transform.T
    blocks = np.arange(2*n*d).reshape(2*n, d)
    with jax.enable_x64(x64):
        engine = Engine.from_template(model, arrays=arrays, reserve=not x64)
        state = engine.bind_data(engine.init_state(), {"y1": np.array([.2, -.7])})
        for i in range(n):
            info = engine.eig(state, f"x{i}", ["y3", "y0", "y2", "y0"])
            assert list(info) == ["y3", "y0", "y2"]
            for j in (0, 2, 3):
                expected = dense_information(cov, blocks[i], blocks[n+j], blocks[n+1])
                assert info[f"y{j}"] == pytest.approx(expected, rel=2e-6 if not x64 else 2e-12)


@pytest.mark.parametrize("x64,schedule,host", [(True, "flood", False), (False, "auto", True)])
def test_readout_before_and_after_run_and_clear(x64, schedule, host):
    model, arrays = chain(n=2)
    with jax.enable_x64(x64), jax.disable_jit(host):
        engine = Engine.from_template(model, arrays=arrays, reserve=True, schedule=schedule)
        initial = engine.init_state()
        prior = engine.eig(initial, "x1", "y0")
        state = engine.bind_data(initial, {"y1": np.array([.2])})
        known = engine.eig(state, "x1", "y0")
        assert 0 < known["y0"] < prior["y0"]
        solved = engine.run(state, 15, tol=2e-5).require_converged()
        assert engine.eig(solved, "x1", "y0") == known
        assert engine.eig(engine.bind_data(solved, {"y1": None}), "x1", "y0") == prior
        assert engine.eig(initial, "x1", "y0") == prior


def test_vector_affine_siblings_with_different_widths():
    t, a = gaussian_tree()
    _, cov = joint_prior(a)
    engine = Engine.from_template(t, arrays=a, reserve=True)
    state = engine.init_state()
    for edge, columns in {"p": [0, 1], "q": [2], "r": [3, 4], "z": [5, 6]}.items():
        reference = dense_information(cov, columns, [7, 8], [])
        assert engine.eig(state, edge, "data")["data"] == pytest.approx(reference, rel=2e-13)


def test_conditioning_on_a_common_effect_opens_the_path_between_its_causes():
    t, a = Template("collider"), {}
    for name in ("q", "x", "x_leg", "x_sensor", "y", "z"):
        t.variables[name] = VariableSpec(name, dim=1)
    for name in ("q", "x"):
        factor(t, a, name, "gaussian", {"out": name}, mean=[0.], cov=[[1.]])
    t.factors["copy"] = FactorSpec("copy", "equality", {"a": "x", "b": "x_leg", "c": "x_sensor"})
    factor(t, a, "y", "gaussian_affine", {"out": "y", "x0": "q", "x1": "x_leg"},
           matrix=[[1., 1.]], offset=[.1], cov=[[1.]])
    factor(t, a, "z", "gaussian_linear", {"out": "z", "in": "x_sensor"},
           matrix=[[1.]], offset=[.2], cov=[[1.]])
    for name in "yz":
        t.ports[name] = PortSpec(name, name, PortRole.DATA)
    engine = Engine.from_template(t, arrays=a)
    state = engine.init_state()
    assert engine.eig(state, "q", ["y", "z"]) == pytest.approx({"y": .5*np.log(3/2), "z": 0.})
    y = engine.bind_data(state, {"y": np.array([10.])})
    z = engine.bind_data(state, {"z": np.array([-3.])})
    assert engine.eig(y, "q", "z")["z"] == pytest.approx(.5*np.log(10/9))
    assert engine.eig(z, "q", "y")["y"] == pytest.approx(.5*np.log(5/3))


def test_tap_clamps_the_whole_equality_class_and_screens_distant_sensors():
    model, arrays = chain()
    model, tap = observe_interior(model, "x1c")
    engine = Engine.from_template(model, arrays=arrays)
    state = engine.init_state()
    assert engine.eig(state, "x0o", "y2")["y2"] > 0
    with pytest.raises(ValueError, match="noiseless"):
        engine.eig(state, "x0", tap)
    fixed = engine.bind_data(state, {tap: np.array([.3]), "y1": np.array([.2])})
    info = engine.eig(fixed, "x0", ["y0", "y2"])
    assert info["y0"] == pytest.approx(.5*np.log1p(.25/(.25+.99**2)))
    assert info["y2"] == 0
    with pytest.raises(ValueError, match="singular"):
        engine.eig(fixed, "x1o", "y0")
    with pytest.raises(ValueError, match="missing"):
        engine.eig(fixed, "x0", "y1")


@pytest.mark.parametrize("x64", [True, False])
@pytest.mark.parametrize("gain,noise", [(1.e-9, 1.), (1., 1.e-18), (0., 2.)])
def test_tiny_information_and_almost_deterministic_sensors(x64, gain, noise):
    t, a = chain(1, gain=gain, noise=noise)
    with jax.enable_x64(x64):
        engine = Engine.from_template(t, arrays=a)
        score = engine.eig(engine.init_state(), "x0", "y0")["y0"]
        assert score == pytest.approx(.5*np.log1p(gain**2/noise), abs=0, rel=2e-6 if not x64 else 2e-14)


def test_live_precision_reverses_ranking_and_invalid_values_fail_closed():
    t, a = chain(2)
    engine = Engine.from_template(t, arrays=a)
    state = engine.init_state()
    info = engine.eig(state, "x0", ["y0", "y1"])
    assert info["y0"] > info["y1"]
    group = next(g for g in engine.arena.gauss_groups if "emis1" in g.members)
    key = dict(group.parameter_paths)["W"]

    def updated(value):
        precision = state.params[key].at[group.members.index("emis1")].set(value)
        return replace(state, params={**state.params, key: precision})

    sharper = engine.eig(updated(20.), "x0", ["y0", "y1"])
    assert sharper["y1"] > sharper["y0"] == info["y0"]
    for bad in (0., np.nan, -1.):
        with pytest.raises(ValueError, match="emis1"):
            engine.eig(updated(bad), "x0", "y0")
    row, _ = engine.arena.gauss_data["y0"]
    with pytest.raises(ValueError, match="mask"):
        engine.eig(replace(state, g_mask=state.g_mask.at[row].set(.5)), "x0", "y1")


@pytest.mark.parametrize("x64", [False, True])
def test_long_chain_uses_only_local_width(monkeypatch, x64):
    n, d = 100, 16
    t, a = chain(n, d)
    with jax.enable_x64(x64):
        engine = Engine.from_template(t, arrays=a)
        state = engine.init_state()
        qr = np.linalg.qr

        def local_qr(matrix, *args, **kwargs):
            assert max(matrix.shape) <= 2*d
            return qr(matrix, *args, **kwargs)

        monkeypatch.setattr(np.linalg, "qr", local_qr)
        info = engine.eig(state, "x0", ["y0", f"y{n-1}"])
        gain = .99**(n-1)
        noise = 1. + .25*(1-gain**2)/(1-.99**2)
        assert info["y0"] == pytest.approx(d/2*np.log(2.))
        assert info[f"y{n-1}"] == pytest.approx(d/2*np.log1p(gain**2/noise),
                                               rel=4e-6 if not x64 else 5e-13)


def test_cycle_and_unanchored_cavity_rejections():
    t, a = chain(2)
    del t.factors["prior"]
    t.ports["free"] = PortSpec("free", "x0", PortRole.GLUE)
    engine = Engine.from_template(t, arrays=a)
    with pytest.raises(ValueError, match="singular|vacuous"):
        engine.eig(engine.init_state(), "x0", "y1")
    del t.ports["free"], t.ports["y1"], t.factors["emis1"]
    del t.variables["x1"], t.variables["y1"]
    t.factors["trans1"].edges["out"] = "x0"
    engine = Engine.from_template(t, arrays=a)
    with pytest.raises(ValueError, match="acyclic"):
        engine.eig(engine.init_state(), "x0", "y0")


def test_side_factor_excludes_its_component_only():
    from test_gaussian_interval import interval_model

    t, a = interval_model()
    for name in ("leg", "input", "reading"):
        t.variables[name] = VariableSpec(name, dim=2)
    t.factors["plant"].edges["in"] = "leg"
    t.factors["copy"] = FactorSpec("copy", "equality", {"a": "state", "b": "leg", "c": "input"})
    factor(t, a, "sensor", "gaussian_linear", {"out": "reading", "in": "input"},
           matrix=np.eye(2), offset=np.zeros(2), cov=np.eye(2))
    t.ports["port"] = PortSpec("port", "reading", PortRole.DATA)
    for name in ("x0", "y0"):
        t.variables[name] = VariableSpec(name, dim=1)
    factor(t, a, "independent", "gaussian", {"out": "x0"}, mean=[0.], cov=[[1.]])
    factor(t, a, "obs", "gaussian_linear", {"out": "y0", "in": "x0"},
           matrix=[[1.]], offset=[0.], cov=[[1.]])
    t.ports["y0"] = PortSpec("y0", "y0", PortRole.DATA)
    engine = Engine.from_template(t, arrays=a)
    state = engine.init_state()
    with pytest.raises(ValueError, match="bound.*outside"):
        engine.eig(state, "state", "port")
    with pytest.raises(ValueError, match="disconnected"):
        engine.eig(state, "x0", "port")
    assert engine.eig(state, "x0", "y0")["y0"] == pytest.approx(.5*np.log(2.))
