"""Structural diagnostics use declarations and leave execution opt-in."""

from dataclasses import replace
import warnings

import numpy as np
import pytest
import jax

from cffg import Engine, compile_template
from cffg.core import (
    BlobRef, ConstraintKind, ConstraintSpec, FactorSpec, ModelError, PlateSpec, PortRole,
    PortSpec, Template, VariableSpec, lint,
)
from cffg.core.serialize import from_json, to_json


def pair():
    arrays = {"A": np.array([[0.8, 0.3], [0.2, 0.7]]), "p": np.array([0.6, 0.4])}
    template = Template(
        name="pair",
        variables={v: VariableSpec(v, 2) for v in ("s", "o")},
        factors={
            "center": FactorSpec("center", "categorical", {"out": "s"}, param_blobs={"statistic": "p"}),
            "camera": FactorSpec("camera", "matrix_cat", {"in": "s", "out": "o"}, param_blobs={"matrix": "A"}),
            "target": FactorSpec("target", "categorical", {"out": "o"}, param_blobs={"statistic": "p"}),
        },
        blobs={name: BlobRef(name, name + ".npy") for name in arrays},
    )
    return template, arrays


def test_lint_names_each_scoped_goal_pair_and_preserves_input():
    template = Template("many", plates={"trial": PlateSpec(pair()[0], (256,))})
    before = to_json(template)
    findings = lint(template)
    assert before == to_json(template)
    assert lint(from_json(before)) == findings
    names = sorted(f"trial/{i}/camera" for i in range(256))
    assert [f.owner for f in findings] == names
    assert all(f.code == "missing_p_substitution" and f.owner in f.message
               and f.owner.replace("camera", "target") in f.message
               and "no P-substitution epistemic term" in f.message
               and "Ordinary KL-control remains valid" in f.message for f in findings)


def test_lint_skips_substituted_pairs_data_ports_and_stochastic_parameter_edges():
    t, _ = pair()
    t.constraints.append(ConstraintSpec(ConstraintKind.P_SUBSTITUTION, "camera", (("substituted_role", "out"),)))
    assert lint(t) == ()
    t.constraints.clear()
    t.factors.pop("target")
    t.ports["reading"] = PortSpec("reading", "o", PortRole.DATA)
    assert lint(t) == ()
    t.constraints.extend(ConstraintSpec(ConstraintKind.MEAN_FIELD, name) for name in ("camera", "center"))
    assert [(f.code, f.owner) for f in lint(t)] == [("unary_mean_field", "center")]
    t.variables["parameter"] = VariableSpec("parameter", 2)
    t.factors["center"] = replace(t.factors["center"], param_edges={"statistic": "parameter"}, param_blobs={})
    t.factors["base"] = FactorSpec("base", "dirichlet", {"out": "parameter"}, param_blobs={"counts": "p"})
    assert lint(t) == ()


def test_compile_emits_the_same_findings_only_after_success():
    t, arrays = pair()
    t.constraints.append(ConstraintSpec(ConstraintKind.MEAN_FIELD, "center"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quiet = compile_template(t, arrays=arrays)
    with pytest.warns(UserWarning) as emitted:
        checked = compile_template(t, arrays=arrays, lint=True)
    assert [str(w.message) for w in emitted] == [f"[{f.code}] {f.message}" for f in lint(t)]
    assert quiet.edges == checked.edges
    assert quiet.member_of == checked.member_of
    plain, advised = Engine(quiet), Engine(checked)
    initial, checked_initial = plain.init_state(), advised.init_state()
    for a, b in zip(jax.tree.leaves(initial), jax.tree.leaves(checked_initial), strict=True):
        np.testing.assert_array_equal(a, b)
    assert plain.bfe(initial) == advised.bfe(checked_initial)
    del t.variables["o"]
    with warnings.catch_warnings(), pytest.raises(ModelError):
        warnings.simplefilter("error")
        compile_template(t, arrays=arrays, lint=True)


def test_delta_run_warning_depends_on_the_arena_and_hardening_phase():
    t, arrays = pair()
    for constrained in (False, True):
        if constrained:
            t.constraints.append(ConstraintSpec(ConstraintKind.DELTA, "s"))
        engine = Engine(compile_template(t, arrays=arrays))
        state = engine.init_state()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            quiet = engine.run(state, 4, harden_last=0)
            engine.run(state, 4, harden_last=2, lint=True)
            if not constrained:
                engine.run(state, 4, harden_last=0, lint=True)
        if constrained:
            with pytest.warns(UserWarning, match=r"delta_hardening_disabled.*pair.*1 DELTA"):
                checked = engine.run(state, 4, harden_last=0, lint=True)
            assert checked.status == quiet.status
            np.testing.assert_array_equal(checked.state.messages, quiet.state.messages)


def substituted_pair(channel, goal, *, learned=False):
    template, _ = pair()
    n_out, n_in = channel.shape
    template.variables = {"s": VariableSpec("s", n_in), "o": VariableSpec("o", n_out)}
    template.blobs["c"] = BlobRef("c", "goal.npy")
    template.factors["target"] = replace(template.factors["target"], param_blobs={"statistic": "c"})
    details = {"substituted_role": "out"}
    if learned:
        details["parameter_uncertainty"] = "dirichlet"
    template.constraints.append(ConstraintSpec(ConstraintKind.P_SUBSTITUTION, "camera", tuple(details.items())))
    return template, {"A": channel, "p": np.full(n_in, 1.0 / n_in), "c": np.asarray(goal)}


def test_crossover_bounds_fixed_channel_and_dirichlet_parameter_information():
    goal = np.array([0.5, 0.3, 0.2])  # log(2.5) falls between log(2) and log(3).
    channel = np.array([[0.99, 0.005], [0.005, 0.005], [0.005, 0.99]])
    fixed, arrays = substituted_pair(channel, goal)
    assert lint(fixed, arrays=arrays) == ()
    uncertain, counts = substituted_pair(channel * 4, goal, learned=True)
    finding, = lint(uncertain, arrays=counts)
    assert finding.code == "goal_epistemic_crossover" and finding.owner == "camera"
    assert "0.916291 nats" in finding.message and "1.09861 nats" in finding.message
    with pytest.warns(UserWarning, match="state and channel-parameter information") as records:
        compile_template(uncertain, arrays=counts, lint=True)
    assert str(records[0].message) == f"[{finding.code}] {finding.message}"
    # Swapping two equally valued outcomes is informative without changing expected utility.
    neutral, swapped = substituted_pair(np.array([[0.125, 0.125], [0.875, 0], [0, 0.875]]),
                                        [0.8, 0.1, 0.1])
    finding, = lint(neutral, arrays=swapped)
    assert "Finite outcome preference span 2.07944 nats" in finding.message
    assert "Expected preference span across finite-cost columns 0 nats" in finding.message
    # The mean of every fixed column is identical, so the exact state information is zero.
    fixed, arrays = substituted_pair(np.full((2, 4), 0.5), [0.5, 0.5])
    assert lint(fixed, arrays=arrays) == ()
    missing, = lint(fixed, arrays={"c": arrays["c"]})
    assert missing.code == "goal_epistemic_crossover" and "0.693147 nats" in missing.message


def test_hard_zero_uses_finite_cost_columns_and_distinguishes_unreachable_rows():
    channel = np.diag([1., 1., 1.])
    channel = np.vstack([channel, np.zeros(3)])
    model, arrays = substituted_pair(channel, [0.5, 0.5, 0, 0])
    mask, finite = lint(model, arrays=arrays)
    assert mask.code == "goal_hard_zero"
    assert "channel reaches 1 of 2 masked outcomes" in mask.message
    assert "2 of 3 columns avoid all" in mask.message
    assert finite.code == "goal_epistemic_crossover" and "0.693147 nats" in finite.message
    missing, = lint(model, arrays={"c": arrays["c"]})
    assert "determine reachability" in missing.message
    for learned in (False, True):
        model, arrays = substituted_pair(np.full((4, 3), 0.25), [0.5, 0.5, 0, 0], learned=learned)
        mask, = lint(model, arrays=arrays)
        assert ("Dirichlet channel mean" if learned else "0 of 3 columns avoid all") in mask.message


def test_learned_goal_reports_posterior_ownership():
    from test_goal_hyperprior import _arrays, _model

    model, arrays = _model(), _arrays()
    finding, = lint(model, arrays=arrays)
    assert finding.code == "learned_goal_crossover_unavailable"
    assert "E[log c]" in finding.message
    assert lint(model) == ()
    with pytest.warns(UserWarning, match="posterior") as records:
        compile_template(model, arrays=arrays, lint=True)
    assert str(records[0].message) == f"[{finding.code}] {finding.message}"


def test_compile_lints_the_single_resolved_snapshot_with_scoped_owners(tmp_path, monkeypatch):
    from cffg.compiler import inits
    from cffg.compiler.resolution import sources

    fragment, arrays = substituted_pair(np.eye(2), [0.4, 0.6])
    fragment.blobs["c"] = BlobRef("c", "goal-{index}.npy", init=inits.spec("uniform"))
    plate = Template("scoped", plates={"trial": PlateSpec(fragment, (3,), per_copy_blobs=("c",))})
    # Copy 0 uses a file, 1 an initializer and 2 an explicit override of an existing file.
    np.save(tmp_path / "goal-0.npy", [0.01, 0.99])
    np.save(tmp_path / "goal-2.npy", [0.01, 0.99])
    overrides = {"p": arrays["p"], "A": arrays["A"], "trial/2/c": arrays["c"]}
    supplied = {**overrides, "trial/0/c": np.array([0.01, 0.99]), "trial/1/c": np.array([0.5, 0.5])}
    expected = lint(plate, arrays=supplied)
    assert [f.owner for f in expected] == ["trial/1/camera", "trial/2/camera"]

    loaded, initialized = [], []
    read, initialize = sources.load_blob, inits.from_spec

    def read_once(path, name):
        loaded.append(name)
        return read(path, name)

    def initialize_once(spec, shape):
        initialized.append(shape)
        return initialize(spec, shape)

    monkeypatch.setattr(sources, "load_blob", read_once)
    monkeypatch.setattr(inits, "from_spec", initialize_once)
    with pytest.warns(UserWarning) as records:
        compile_template(plate, arrays=overrides, root=tmp_path, lint=True)
    assert [str(w.message) for w in records] == [f"[{f.code}] {f.message}" for f in expected]
    assert loaded == ["trial/0/c"] and initialized == [(2,)]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_standalone_probability_tolerance_matches_fixed_compiler(dtype):
    template, arrays = substituted_pair(np.eye(2, dtype=dtype), np.array([0.5, 0.5], dtype=dtype))
    arrays["c"][0] += dtype(5e-6)  # Within the compiler's atol=1e-6 plus its relative tolerance.
    finding, = lint(template, arrays=arrays)
    with pytest.warns(UserWarning) as records:
        compile_template(template, arrays=arrays, lint=True)
    assert str(records[0].message) == f"[{finding.code}] {finding.message}"
    arrays["c"][0] += dtype(1e-4)
    with pytest.raises(ValueError, match="sum to one"):
        lint(template, arrays=arrays)
    with pytest.raises(ValueError, match="not column-stochastic"):
        compile_template(template, arrays=arrays, lint=True)
