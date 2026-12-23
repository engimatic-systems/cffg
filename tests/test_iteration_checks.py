"""Compare staged iteration checks with enumeration and the host contracts."""

from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cffg.compiled import NEG
from cffg.compiler import compile_template
from cffg.core import (
    BlobRef,
    ConstraintKind,
    ConstraintSpec,
    FactorSpec,
    PortRole,
    PortSpec,
    Template,
    VariableSpec,
)
from cffg.engine import Engine, RunStatus
from cffg.iteration_checks import make_iteration_support
from cffg.runtime_types import _replace


def _constraint_engine(kind, cards, payload, *, semiring="sum", harden=False):
    names = tuple(f"x{i}" for i in range(len(cards)))
    role = "table" if kind == "table" else "k"
    arrays = {} if payload is None else {"value": np.asarray(payload)}
    template = Template(
        "iteration-support",
        variables={name: VariableSpec(name, card) for name, card in zip(names, cards, strict=True)},
        factors={
            "constraint": FactorSpec(
                "constraint", kind, {name: name for name in names},
                param_blobs={} if payload is None else {role: "value"},
            )
        },
        ports={name: PortSpec(name, name, PortRole.DATA) for name in names},
        blobs={} if payload is None else {"value": BlobRef("value", "value.npy")},
        constraints=[ConstraintSpec(ConstraintKind.DELTA, "x0")] if harden else [],
    )
    return Engine(compile_template(template, arrays=arrays, semiring=semiring), schedule="flood")


def _constraint_state(engine, supports, payload, dtype):
    state = engine.init_state()
    plan, = engine.arena.constraint_groups
    messages = state.messages.astype(dtype)
    for slot, support in zip(plan.gather, supports, strict=True):
        indices = engine.arena.message_indices(slot, len(support))
        # Even an extreme finite value below NEG has exact support by contract.
        messages = messages.at[indices].set(jnp.where(support, -2e30, NEG).astype(dtype))
    params = dict(state.params)
    if plan.parameter_key is not None:
        params[plan.parameter_key] = jnp.asarray(payload, dtype=params[plan.parameter_key].dtype)
    return _replace(state, messages=messages, params=params)


def _enumerate_support(kind, supports, payload):
    for assignment in product(*(np.flatnonzero(row) for row in supports)):
        if kind == "exactly_k" and sum(assignment) == payload:
            return True
        if kind == "at_most_k" and sum(assignment) <= payload:
            return True
        if kind == "table" and tuple(assignment) in tuple(map(tuple, payload)):
            return True
        if kind == "alldifferent" and len(set(assignment)) == len(assignment):
            return True
    return False


@pytest.mark.parametrize("kind, cards, payloads", [
    ("exactly_k", (2, 2, 2), (0, 1, 3)),
    ("at_most_k", (2, 2, 2), (0, 1, 3)),
    ("table", (2, 3, 4), ([(1, 1, 3),(1, 2, 0)], [(0, 1, 3),(1, 2, 0)])),
    ("alldifferent", (3, 3, 3), (None,)),
])
def test_mapped_constraint_support_matches_live_payload_and_tuple_enumeration(kind, cards, payloads):
    engine = _constraint_engine(kind, cards, payloads[0])
    rng = np.random.default_rng(193)
    supports = [
        tuple(np.ones(card, dtype=bool) for card in cards),
        tuple(np.arange(card) == 0 for card in cards),
        tuple(np.arange(card) < 2 for card in cards),
        tuple(np.arange(card) > 0 for card in cards),
        tuple(np.zeros(card, dtype=bool) for card in cards),
        *(tuple(rng.random(card) < 0.55 for card in cards) for _ in range(12)),
    ]
    # For all-different, this Hall violation has no empty domain and no
    # pair forced to the same value. A greedy or pairwise test misses it.
    if kind == "alldifferent":
        assert all(sum(row) == 2 for row in supports[2])
        assert not _enumerate_support(kind, supports[2], None)

    check = jax.jit(jax.vmap(make_iteration_support(engine.arena)))
    for dtype in (jnp.float32, jnp.float64):
        cases = [(rows, payload) for rows in supports for payload in payloads]
        states = [_constraint_state(engine, rows, data, dtype) for rows, data in cases]
        expected = [not _enumerate_support(kind, rows, data) for rows, data in cases]
        np.testing.assert_array_equal(expected, [engine._has_zero_support(s) for s in states])
        batch = jax.tree.map(lambda *leaves: jnp.stack(leaves), *states)
        np.testing.assert_array_equal(check(batch), expected)


def test_all_different_at_the_compiler_capacity():
    engine = _constraint_engine("alldifferent", (10,) * 10, None)
    check = jax.jit(make_iteration_support(engine.arena))
    labels = np.arange(10)
    disjoint = tuple(labels == i for i in range(10))
    # Ten variables fit ten values, but this subset violates Hall's condition.
    hall = tuple(labels < 3 if i < 4 else labels == i for i in range(10))
    for rows, empty in ((disjoint, False), (hall, True)):
        state = _constraint_state(engine, rows, None, jnp.float32)
        assert bool(check(state)) == engine._has_zero_support(state) == empty


def test_edge_support_requires_two_facing_messages_and_checks_sentinel_exactly():
    engine = _constraint_engine("exactly_k", (2, 2), 0)
    state = engine.init_state()
    edge = engine.arena.edges["x0"]
    left = engine.arena.message_indices(edge.slot0, 2)
    right = engine.arena.message_indices(edge.slot1, 2)
    check = jax.jit(make_iteration_support(engine.arena))
    for supported in (False, True):
        # With [-2e30, NEG] on the left and [0, -1e30] on the right the
        # logits' sum is equal at the two values, but only label zero lives.
        facing = jnp.array([0, NEG]) if supported else jnp.array([NEG, 0])
        messages = state.messages.at[left].set(jnp.array([-2e30, NEG])).at[right].set(facing)
        marked = _replace(state, messages=messages)
        assert bool(check(marked)) == engine._has_zero_support(marked) == (not supported)


@pytest.mark.parametrize("harden", (False, True))
def test_max_stationarity_certifies_the_host_probability_tie(harden):
    table = [(0, 0),(1, 1)]
    engine = _constraint_engine("table", (3, 2), table, semiring="max", harden=harden)
    state = engine.init_state()
    edge = engine.arena.edges["x0"]
    left = engine.arena.message_indices(edge.slot0, 3)
    right = engine.arena.message_indices(edge.slot1, 3)
    # These distinct float32 logits can produce equal host probabilities.
    # Even with a stationary sweep, only one of the two assignments is legal.
    logits = np.array([-8.7424112e-08, 0, -1.4377002], dtype=np.float32)
    messages = state.messages.astype(jnp.float32).at[left].set(logits).at[right].set(0)
    state = _replace(state, messages=messages)
    assert np.argmax(logits) == 1
    # Isolate the probability tie at a fixed point without freezing
    # the solver by damping. Keep the actual hard phase for the last sweep.
    original = engine._iter_step

    def stationary(messages, eta, lam, obs, mask, ef, fo, fm, params, damp, hard):
        if hard:
            return original(messages, eta, lam, obs, mask, ef, fo, fm, params, damp, hard)
        return messages, eta, lam, ef, 0., 0

    engine._iter_step = stationary
    host_decode = engine.decode(state)["x0"]
    assert np.isfinite(engine.objective(state)) == (host_decode == 0)
    plan, = engine.arena.constraint_groups
    for table in ([(0, 0),(1, 1)], [(0, 1),(1, 0)]):
        payload = jnp.asarray(table, dtype=state.params[plan.parameter_key].dtype)
        params = {**state.params, plan.parameter_key: payload}
        candidate = _replace(state, params=params)
        assert not engine._has_zero_support(candidate)
        result = engine.run(candidate, 2, harden_last=int(harden), tol=1e-6)
        finite = np.isfinite(engine.objective(candidate))
        if finite and harden:
            assert result.status is RunStatus.BUDGET_EXHAUSTED
            assert result.iterations == 2
            # Compare against a direct hard sweep after soft certification.
            expected = engine.step(candidate, harden=True)
            np.testing.assert_array_equal(result.state.messages, expected.messages)
            assert np.count_nonzero(engine.marginals(result.state)["x0"]) == 1
        else:
            assert result.status is (RunStatus.CONVERGED if finite else RunStatus.DIVERGED)
            assert result.iterations == 1
            assert result.residual == (0.0 if finite else np.inf)
            np.testing.assert_array_equal(result.state.messages, candidate.messages)


def test_assignment_separates_clamps_from_invalid_and_conflicting_data():
    from cffg.csp import clamp_edge

    engine = _constraint_engine("exactly_k", (2, 2), 1, semiring="max")
    state = clamp_edge(engine, engine.init_state(), "x0", 0)
    candidate = {"x0": 1, "x1": 0}
    score = engine.score_assignment(state, candidate)
    assert score.conflicting_clamps == ("x0",) and not score.conflicting_data
    assert score.energy == np.inf

    state = engine.bind_data(state, {"x0": 0, "x1": 0})
    start = engine.arena.message_starts[engine.arena.data_slots["x1"]]
    state = _replace(state, messages=state.messages.at[start + 1].set(np.nan))
    score = engine.score_assignment(state, candidate)
    assert score.conflicting_clamps == score.conflicting_data == ("x0",)
    assert score.invalid_data == ("x1",)
    assert np.isnan(score.energy)


@pytest.mark.parametrize("x64", (False, True))
def test_invalid_data_takes_precedence_over_rejected_tuple(x64):
    with jax.enable_x64(x64):
        engine = _constraint_engine("exactly_k", (2, 2), 1, semiring="max")
        labels = {"x0": 0, "x1": 1}
        state = engine.bind_data(engine.init_state(), labels)
        start = engine.arena.message_starts[engine.arena.data_slots["x0"]]
        for value in (np.nan, np.inf):
            for label in (0, 1):
                corrupt = _replace(state, messages=state.messages.at[start + label].set(value))
                for candidate in (labels, dict(labels, x1=0)):
                    score = engine.score_assignment(corrupt, candidate)
                    assert np.isnan(score.energy)
                    assert score.invalid_data == ("x0",)
                assert score.rejected_factors == ("constraint",)
                assert score.conflicting_data == ("x1",)

        for zero in (NEG, -np.inf):
            excluded = _replace(state, messages=state.messages.at[start].set(zero))
            score = engine.score_assignment(excluded, labels)
            assert score.energy == np.inf and score.conflicting_data == ("x0",)
            assert score.invalid_data == ()


@pytest.mark.parametrize("kind,payload", [
    ("alldifferent", None), ("exactly_k", 1), ("at_most_k", 1), ("table", [[0, 1]]),
])
def test_candidate_rejection_and_contradictory_data_match_mapped_support(kind, payload):
    engine = _constraint_engine(kind, (2, 2), payload, semiring="max")
    state = engine.init_state()
    valid = {"x0": 0, "x1": 1}
    invalid = dict(valid, x0=1)
    assert engine.score_assignment(state, valid).energy == 0.0
    rejected = engine.score_assignment(state, invalid)
    assert rejected.energy == np.inf and rejected.rejected_factors == ("constraint",)
    bound = engine.bind_data(state, valid)
    conflict = engine.score_assignment(bound, invalid)
    assert conflict.conflicting_data == ("x0",)
    contradictory = engine.bind_data(bound, invalid)
    conflict = engine.score_assignment(contradictory, valid)
    assert conflict.energy == np.inf and not conflict.rejected_factors
    batch = jax.tree.map(lambda *xs: jnp.stack(xs), bound, contradictory, state)
    check = jax.jit(jax.vmap(make_iteration_support(engine.arena)))
    np.testing.assert_array_equal(check(batch), [False, True, False])
    assert engine.run(contradictory, 3).status is RunStatus.INFEASIBLE


@pytest.mark.parametrize("schedule", ["auto", "flood"])
@pytest.mark.parametrize("diagonal", [.1, 0.])
def test_tree_certificate_rejects_injected_assignment(monkeypatch, schedule, diagonal):
    from test_csp import opposing_tree
    from cffg.runtime_types import InferenceError

    engine = opposing_tree(diagonal, schedule=schedule)
    reference = engine.run(engine.init_state(), 20, tol=1e-7)
    state = reference.require_converged()
    proof = reference.map_certificate
    assert proof.optimal and proof.gap == 0 and proof.assignment == engine.decode(state)
    assert proof.assignment_energy == engine.objective(state)
    monkeypatch.setattr(engine, "decode", lambda state: {"x": 0, "y": 0})
    rejected = engine.run(state, 20, tol=1e-7)
    assert rejected.status is RunStatus.DIVERGED
    assert not rejected.map_certificate.empty_support
    assert rejected.map_certificate.gap == pytest.approx(np.log(9.) if diagonal else np.inf)
    with pytest.raises(InferenceError):
        rejected.require_converged()


def test_stationarity_is_separate_from_tree_optimality():
    from test_csp import opposing_tree
    engine = opposing_tree(schedule="flood")
    with pytest.raises(ValueError, match="damp"):
        engine.run(engine.init_state(), 10, tol=1e-5, damp=1.)
    initial = engine.init_state()
    indices = engine.arena.message_indices(engine.arena.edges["x"].slot0, 2)
    stale = _replace(initial, messages=initial.messages.at[indices].set(jnp.log(jnp.array([.9, .1]))))
    result = engine.run(stale, 2, tol=1e-5, damp=.999999)
    assert result.map_certificate.optimal
    assert result.status is RunStatus.BUDGET_EXHAUSTED
    assert result.residual > 1e-5


def test_tree_certificate_rechecks_rebound_data_and_distinguishes_empty_support():
    from test_constraint_data import constraint_model
    t, arrays = constraint_model("table", [(0, 1), (1, 0)])
    engine = Engine(compile_template(t, arrays=arrays, semiring="max"))
    first = engine.run(engine.bind_data(engine.init_state(), {"a": 0}), 12, tol=1e-6)
    rebound = engine.bind_data(first.require_converged(), {"a": 1})
    updated = engine.run(rebound, 12, tol=1e-6)
    assert engine.decode(updated.require_converged()) == {"a": 1, "b": 0}
    impossible = engine.run(engine.bind_data(updated.state, {"b": 1}), 12, tol=1e-6)
    assert impossible.status is RunStatus.INFEASIBLE
    assert impossible.map_certificate.empty_support and not impossible.map_certificate.optimal


@pytest.mark.parametrize("x64", [False, True])
def test_rebound_tree_zero_budget_preserves_messages_and_certificate(x64):
    from test_constraint_data import constraint_model
    from test_engine_contracts import assert_state_equal
    from cffg.runtime_types import InferenceError

    with jax.enable_x64(x64):
        template, arrays = constraint_model("table", [(0, 1), (1, 0)])
        engine = Engine(compile_template(template, arrays=arrays, semiring="max"))
        initial = engine.bind_data(engine.init_state(), {"a": 0, "b": 1})
        warm = engine.run(initial, 12, tol=1e-6).require_converged()
        flipped = {"a": 1, "b": 0}
        rebound = engine.bind_data(warm, flipped)
        result = engine.run(rebound, 0, tol=1e-6)
        assert result.status is RunStatus.BUDGET_EXHAUSTED
        assert result.failure == engine.run(initial, 0, tol=1e-6).failure
        assert result.iterations == 0 and result.free_energies == result.message_deltas == ()
        assert_state_equal(result.state, rebound)
        assert result.map_certificate.optimal and result.map_certificate.assignment == flipped
        with pytest.raises(InferenceError):
            result.require_converged()
        impossible = engine.run(engine.bind_data(rebound, {"b": 1}), 0, tol=1e-6)
        assert impossible.status is RunStatus.INFEASIBLE and impossible.map_certificate.empty_support


@pytest.mark.parametrize("x64", [False, True])
def test_batched_max_tree_rebind_matches_scalar_per_member(x64, monkeypatch):
    from test_constraint_data import constraint_model
    from test_engine_contracts import assert_result_equal, record_compiled_batches
    from cffg.colony import Colony

    with jax.enable_x64(x64):
        template, arrays = constraint_model("table", [(0, 1), (1, 0)])
        colony = Colony()
        initial = {"a": 0, "b": 1}
        changed, unchanged, impossible = [
            colony.spawn(template, arrays, observations=initial) for _ in range(3)
        ]
        engine = Engine(compile_template(template, arrays=arrays, semiring="max"))
        colony.engines[colony.instances[changed].key] = engine
        for result in colony.run(12, tol=1e-6).values():
            result.require_converged()
        colony.bind(changed, {"a": 1, "b": 0})
        colony.bind(impossible, {"a": 1})
        batches = record_compiled_batches(monkeypatch)
        for budget in (0, 12):
            expected = {
                iid: engine.run(colony.instances[iid].state, budget, tol=1e-6)
                for iid in (changed, unchanged)
            }
            actual = colony.run(budget, tol=1e-6)
            for iid, reference in expected.items():
                assert_result_equal(actual[iid], reference)
            assert actual[impossible].status is RunStatus.INFEASIBLE
            assert actual[impossible].map_certificate.empty_support
        assert [(len(states), n) for states, n in batches] == [(3, 0), (3, 12)]
        assert actual[changed].status is actual[unchanged].status is RunStatus.CONVERGED
        assert actual[changed].map_certificate.assignment == {"a": 1, "b": 0}
        assert actual[unchanged].map_certificate.assignment == initial


def test_empty_messages_after_a_sweep_do_not_invalidate_an_optimal_assignment(monkeypatch):
    from test_csp import opposing_tree

    engine = opposing_tree(schedule="flood")
    step = engine._iter_step

    def collapse(*args):
        messages, *rest = step(*args)
        return jnp.full_like(messages, NEG), *rest

    monkeypatch.setattr(engine, "_iter_step", collapse)
    result = engine.run(engine.init_state(), 3, tol=1e-6)
    assert result.status is RunStatus.DIVERGED and result.iterations == 1
    assert result.failure.reason == "empty_message_support"
    assert result.failure.iteration == 1 and result.failure.phase == "soft"
    assert result.map_certificate.optimal and result.map_certificate.gap == 0


@pytest.mark.parametrize("kind", ["table", "alldifferent", "exactly_k", "at_most_k", "noisy_max"])
def test_support_across_mean_field(kind):
    """Two locally feasible relations force opposite ends of a VMP identity."""
    from cffg.models.factored import _Graph
    from test_compiled_iteration import host

    graph = _Graph("support chain")
    graph.port("px", "x", 2, PortRole.DATA)
    graph.port("py", "y", 2, PortRole.DATA)
    graph.factor("identity", "matrix_cat", {"in": ("u", 2), "out": ("v", 2)},
                 param_blobs={"matrix": graph.blob("matrix", np.eye(2))})
    for name, src, dst in (("left", "x", "u"), ("right", "v", "y")):
        relation = "table" if kind == "at_most_k" and name == "right" else kind
        roles = {"x0": (src, 2), "x1": (dst, 2)}
        params = {}
        if relation == "table":
            params["table"] = graph.blob("equal", [[0, 0], [1, 1]])
        elif relation in ("exactly_k", "at_most_k"):
            params["k"] = graph.blob("limit", 1)
        elif relation == "noisy_max":
            roles = {"out": (dst, 2), "x0": (src, 2), "x1": (name, 2)}
            graph.factor(name + "_off", "categorical", {"out": (name, 2)},
                         param_blobs={"statistic": graph.blob("off", [1., 0.])})
            params = {"leak": "off", "causes": graph.blob("causes", np.tile(np.eye(2), 2))}
        graph.factor(name, relation, roles, param_blobs=params)

    template, _ = graph.materialize()
    template.constraints.append(ConstraintSpec(ConstraintKind.MEAN_FIELD, "identity"))
    engine = Engine(compile_template(template, arrays=graph.arrays))
    # Two negations preserve x. The at-most-one case forces u=0 when x=1.
    impossible_y = int(kind == "at_most_k")
    state = engine.bind_data(engine.init_state(), {"px": 1, "py": impossible_y})
    result = engine.run(state, 8)
    reference = engine._finalize_messages(host(engine, state, 8))
    assert result.status is reference.status is RunStatus.INFEASIBLE
    assert result.failure.reason == "empty_support"
    feasible = engine.bind_data(engine.init_state(), {"px": 1, "py": 1 - impossible_y})
    assert engine.run(feasible, 8, tol=1e-5).status is RunStatus.CONVERGED
