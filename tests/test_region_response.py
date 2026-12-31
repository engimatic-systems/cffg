"""D25 §§5–6. Boundaries where a fixed unary replacement is insufficient."""

import jax
import numpy as np
import pytest
from scipy.special import rel_entr

from cffg import Engine, RunStatus, compile_template
from cffg.core import PortRole
from region_reference import entropy, outgoing, signed
from test_gfe import make_model
from test_mu3 import _arrays, _model
from test_sensing_information import add_channel, make_engine, prior_model
from test_shared_goals import mixed_goals


def require_whole(arena, selected, cuts=(), *, fixed_likelihood=False):
    """Admission oracle only for the named composite families in this proof."""
    def endpoints(edges):
        return {factor for edge in edges for factor, _ in arena.endpoints[edge]}

    def check(kind, members, internal):
        if set(cuts).intersection(internal) or (selected & members and members - selected):
            raise ValueError(f"split {kind}")

    for edge in arena.gfe_x_edges:
        owners = endpoints([edge])
        check("GFE", owners, [edge])
        if fixed_likelihood and selected & owners:
            raise ValueError("require a boundary response or expand the substituted region")
    for plan in arena.goal_parameter_plans:
        check("goal", endpoints(plan.parameter_edges), plan.parameter_edges)
    for plan in arena.mu3_groups:
        check("mu3", set(plan.members), ())


def test_group_closure_across_shapes_and_distinct_owners_with_equal_values():
    t, a = mixed_goals(states=(2, 3, 2))
    tied = compile_template(t, arrays=a)
    row = {"obs0", "goal0", "cprior0"}
    all_rows = {f"{owner}{i}" for owner in ("obs", "goal", "cprior") for i in range(3)}
    require_whole(tied, all_rows)
    with pytest.raises(ValueError, match="GFE"):
        require_whole(tied, {"obs0"})
    with pytest.raises(ValueError, match="GFE"):
        require_whole(tied, all_rows, cuts=["x1"])
    with pytest.raises(ValueError, match="goal"):
        require_whole(tied, row)
    with pytest.raises(ValueError, match="goal"):
        require_whole(tied, all_rows, cuts=["cparam2"])
    t, a = mixed_goals(owners=("Cc", "independent"))
    np.testing.assert_array_equal(a["Cc"], a["independent"])
    require_whole(compile_template(t, arrays=a), row)
    particles = compile_template(_model(slices=2), arrays=_arrays(slices=2))
    require_whole(particles, {"obs0", "goal0", "obs1", "goal1"})
    with pytest.raises(ValueError, match="mu3"):
        require_whole(particles, {"obs0", "goal0"})


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_predictive_boundary_needs_a_function_of_the_incoming_belief(dtype):
    with jax.enable_x64(dtype is np.float64):
        tol = 512*np.finfo(dtype).eps
        channel = np.eye(2, dtype=dtype)
        c = np.full(2, .5, dtype)
        scores = []
        for p in (0., .5, 1., .75):
            q = np.array([p, 1-p])
            # The identity-channel stationary condition is q proportional to sqrt(d*c).
            d = (q**2 / (q @ q)).astype(dtype)
            t = make_model(channel, c, d)
            engine = Engine.from_template(t, arrays={"A": channel, "c": c, "d": d})
            state = engine.run(engine.init_state(), 32, tol=tol).require_converged()
            for edge in ("z", "x"):
                np.testing.assert_allclose(engine.marginals(state)[edge], q, atol=tol)
            owners = signed(engine, state)
            assert owners == pytest.approx({
                ("factor", "prior"): rel_entr(q, d).sum(),
                ("observation_gfe", "obs"): np.log(2)-2*entropy(q),
                ("edge_entropy", "z"): entropy(q),
            }, abs=tol)
            value = owners["observation_gfe", "obs"] + owners["edge_entropy", "z"]
            scores.append(value)
            assert value == pytest.approx(np.log(2)-entropy(q), abs=tol)
            if 0 < p < 1:
                np.testing.assert_allclose(outgoing(engine, state, "z", "obs"), q[::-1], atol=tol)
            if p == .5:
                with pytest.raises(ValueError, match="expand"):
                    require_whole(engine.arena, {"obs", "goal"}, fixed_likelihood=True)
                ordinary = make_model(channel, c, d, p_substitute=False)
                ref = Engine.from_template(ordinary, arrays={"A": channel, "c": c, "d": d})
                live = ref.run(ref.init_state(), 16, tol=tol).require_converged()
                for edge in ("z", "x"):
                    np.testing.assert_allclose(ref.marginals(live)[edge], q, atol=tol)
                assert ref.bfe(live) == pytest.approx(np.log(2), abs=tol)
                assert engine.bfe(state) == pytest.approx(0., abs=tol)
            if p == .75:
                assert engine.bfe(state) == pytest.approx(np.log(5/4), abs=tol)
                assert not np.allclose(q, d)
        # Even fitting both endpoints forces the wrong midpoint for any fixed log likelihood.
        assert (scores[0]+scores[2])/2 - scores[1] == pytest.approx(np.log(2), abs=tol)


@pytest.mark.parametrize("host", [False, True])
def test_equal_scores_after_rebinding_do_not_certify_the_old_solution(host):
    t, a = prior_model([.5, .5])
    add_channel(t, a, "reading", "query", np.array([[.9, .1], [.1, .9]]), port_role=PortRole.DATA)
    e = make_engine(t, a, float, "flood")
    tol = 128*np.finfo(float).eps
    with jax.disable_jit(host):
        first = e.run(e.bind_data(e.init_state(), {"reading": 0}), 12, tol=tol).require_converged()
        rebound = e.bind_data(first, {"reading": 1})
        trial = e.run(rebound, 1, tol=tol)
        assert trial.status is RunStatus.BUDGET_EXHAUSTED and trial.residual > tol
        finished = e.run(rebound, 12, tol=tol)
        last = finished.require_converged()
        assert e.bfe(first) == pytest.approx(e.bfe(last), abs=tol)
        assert finished.residual <= tol
        np.testing.assert_allclose(e.marginals(first)["query"], [.9, .1])
        np.testing.assert_allclose(e.marginals(last)["query"], [.1, .9])
