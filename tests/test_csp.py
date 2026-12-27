"""Constraint / optimization tier (cff-e8zk): min-sum semiring + the hard-
constraint factor library (alldifferent, exactly_k/at_most_k, table). Every
target is brute-forceable so BP/max-product is pinned against enumeration:

  (a) Viterbi identity on trees      (e) exactly_k marginals + MAP
  (b) 4-rooks / alldifferent         (f) mixed soft+hard: MAP + BFE = -log Z
  (c) LatinSquare table constraint   (g) ledger API: bfe raises in max mode
  (d) 4x4 mini-Sudoku via decimation (h) bipartite matching exactness
                                     (i) f32 smoke + 100-var chain vs Viterbi DP
"""

import itertools

import numpy as np
import pytest

from cffg.vm import csp
from cffg.compiler import CompileError, compile_template
from cffg.core import FactorSpec, PortRole, PortSpec, Template, VariableSpec
from cffg.core.ir import BlobRef
from cffg.vm.engine import Engine, RunStatus


# --- builders ---------------------------------------------------------------


def _cat(name, out, blob):
    return FactorSpec(name, "categorical", edges={"out": out}, param_blobs={"statistic": blob})


def priors_plus_constraints(n, cards, priors, constraint, extra_blobs=None):
    """n edges x0..x{n-1} each carrying a categorical prior, tied into one
    constraint factor (degree 2 per edge). `cards` is per-edge cardinality."""
    if isinstance(cards, int):
        cards = [cards] * n
    variables = {f"x{i}": VariableSpec(f"x{i}", cards[i]) for i in range(n)}
    factors = {f"p{i}": _cat(f"p{i}", f"x{i}", f"d{i}") for i in range(n)}
    factors["c"] = constraint
    blobs = {f"d{i}": BlobRef(f"d{i}", f"d{i}.npy") for i in range(n)}
    if extra_blobs:
        blobs.update(extra_blobs)
    t = Template(name="cspmodel", variables=variables, factors=factors, blobs=blobs)
    arrays = {f"d{i}": priors[i] for i in range(n)}
    return t, arrays


def enumerate_marginals(n, cards, priors, feasible):
    """Exact marginals + log Z over the assignments passing `feasible`."""
    if isinstance(cards, int):
        cards = [cards] * n
    tot = [np.zeros(cards[i]) for i in range(n)]
    Z = 0.0
    for a in itertools.product(*(range(cards[i]) for i in range(n))):
        if not feasible(a):
            continue
        w = float(np.prod([priors[i][a[i]] for i in range(n)]))
        Z += w
        for i in range(n):
            tot[i][a[i]] += w
    return [t / Z for t in tot], np.log(Z)


def brute_map(n, cards, priors, feasible):
    if isinstance(cards, int):
        cards = [cards] * n
    best, best_w = None, -np.inf
    for a in itertools.product(*(range(cards[i]) for i in range(n))):
        if not feasible(a):
            continue
        w = float(np.prod([priors[i][a[i]] for i in range(n)]))
        if w > best_w:
            best_w, best = w, a
    return list(best), -np.log(best_w)


# --- (a) Viterbi identity on trees ------------------------------------------


@pytest.mark.parametrize(
    "seed", [pytest.param(seed, marks=pytest.mark.slow if seed >= 2 else ()) for seed in range(5)]
)
def test_viterbi_identity_on_tree(seed):
    """Random categorical/matrix_cat tree, max mode: decode == brute-force MAP
    and objective == -log f at the MAP exactly."""
    rng = np.random.default_rng(seed)
    K = 3
    d0 = rng.dirichlet(np.ones(K))

    def colstoch():
        m = rng.uniform(0.1, 1.0, (K, K))
        return m / m.sum(0, keepdims=True)

    T1, T2, T3 = colstoch(), colstoch(), colstoch()
    # tree: prior on z0; equality branches z0 into z0a/z0b; z0a -> z1 (T1),
    # z0b -> z2 (T2), z2 -> z3 (T3). Branching goes through an equality node so
    # every edge keeps FFG degree <= 2.
    variables = {f"z{i}": VariableSpec(f"z{i}", K) for i in range(4)}
    variables["z0a"] = VariableSpec("z0a", K)
    variables["z0b"] = VariableSpec("z0b", K)
    factors = {
        "p": _cat("p", "z0", "d0"),
        "eq": FactorSpec("eq", "equality", edges={"a": "z0", "b": "z0a", "c": "z0b"}),
        "t1": FactorSpec("t1", "matrix_cat", edges={"out": "z1", "in": "z0a"}, param_blobs={"matrix": "T1"}),
        "t2": FactorSpec("t2", "matrix_cat", edges={"out": "z2", "in": "z0b"}, param_blobs={"matrix": "T2"}),
        "t3": FactorSpec("t3", "matrix_cat", edges={"out": "z3", "in": "z2"}, param_blobs={"matrix": "T3"}),
    }
    ports = {
        "b1": PortSpec("b1", "z1", PortRole.DATA),
        "b3": PortSpec("b3", "z3", PortRole.DATA),
    }
    t = Template("vtree", variables=variables, factors=factors, ports=ports,
                 blobs={b: BlobRef(b, b) for b in ("d0", "T1", "T2", "T3")})
    arrays = {"d0": d0, "T1": T1, "T2": T2, "T3": T3}
    eng = Engine(compile_template(t, arrays=arrays, semiring="max"))
    st = eng.run(eng.init_state(), 20, harden_last=0).state
    dec = eng.decode(st)

    best, best_w = None, -np.inf
    for a in itertools.product(range(K), repeat=4):
        w = d0[a[0]] * T1[a[1], a[0]] * T2[a[2], a[0]] * T3[a[3], a[2]]
        if w > best_w:
            best_w, best = w, a
    assert [dec[f"z{i}"] for i in range(4)] == list(best)
    np.testing.assert_allclose(eng.objective(st), -np.log(best_w), atol=1e-12)


# --- (b) 4-rooks: alldifferent permutation ----------------------------------


def _alldiff(n):
    return FactorSpec("c", "alldifferent", edges={f"x{i}": f"x{i}" for i in range(n)})


def test_alldifferent_marginals_and_map():
    """4 vars, domain 4 (256 states): sum-mode marginals match enumeration; the
    max-mode decode is a valid permutation; distinct solutions across restarts."""
    n = K = 4
    feasible = lambda a: len(set(a)) == n
    seen = set()
    for seed in range(6):
        rng = np.random.default_rng(seed)
        priors = [rng.dirichlet(np.ones(K)) for _ in range(n)]
        t, arrays = priors_plus_constraints(n, K, priors, _alldiff(n))

        eng = Engine(compile_template(t, arrays=arrays))
        st, deltas = eng.run(
            eng.init_state(), 40, tol=1e-13
        ).require_converged_with_trace()
        marg, logZ = enumerate_marginals(n, K, priors, feasible)
        for i in range(n):
            np.testing.assert_allclose(eng.marginals(st)[f"x{i}"], marg[i], atol=1e-9)
        np.testing.assert_allclose(eng.bfe(st), -logZ, atol=1e-9)

        engm = Engine(compile_template(t, arrays=arrays, semiring="max"))
        stm = engm.run(engm.init_state(), 40, harden_last=0).state
        dec = tuple(engm.decode(stm)[f"x{i}"] for i in range(n))
        assert len(set(dec)) == n  # a valid permutation (rooks non-attacking)
        assert dec == tuple(brute_map(n, K, priors, feasible)[0])
        seen.add(dec)
    assert 1 < len(seen) <= 24  # several distinct optima, at most 4! permutations


# --- (c) LatinSquare2-style table constraint --------------------------------


def test_table_constraint_latin_square():
    """A tiny 4-variable table (weighted) CSP: the MAP equals brute force.

    Vendored allowed-tuple set inline — the structure of toulbar2's LatinSquare2
    tutorial instance (a 2x2 Latin square read row-major as x0..x3, each row and
    column a permutation of {0,1}); source: toulbar2 CFN tutorial, LatinSquare2
    (github.com/toulbar2/toulbar2 web/TUTORIALS)."""
    n = 4
    cards = [2, 2, 2, 2]
    # 2x2 Latin squares (rows [x0 x1], [x2 x3]); rows and cols each a permutation
    allowed = np.array([[0, 1, 1, 0], [1, 0, 0, 1]])
    rng = np.random.default_rng(11)
    priors = [rng.dirichlet(np.ones(2)) for _ in range(n)]
    t, arrays = priors_plus_constraints(
        n, cards, priors,
        FactorSpec("c", "table", edges={f"x{i}": f"x{i}" for i in range(n)},
                   param_blobs={"table": "tab"}),
        extra_blobs={"tab": BlobRef("tab", "tab")},
    )
    arrays["tab"] = allowed
    feasible = lambda a: any(np.array_equal(a, row) for row in allowed)

    eng = Engine(compile_template(t, arrays=arrays))
    st = eng.run(eng.init_state(), 20, tol=1e-13).require_converged()
    marg, logZ = enumerate_marginals(n, cards, priors, feasible)
    for i in range(n):
        np.testing.assert_allclose(eng.marginals(st)[f"x{i}"], marg[i], atol=1e-9)
    np.testing.assert_allclose(eng.bfe(st), -logZ, atol=1e-9)

    engm = Engine(compile_template(t, arrays=arrays, semiring="max"))
    stm = engm.run(engm.init_state(), 20, harden_last=0).state
    dec = [engm.decode(stm)[f"x{i}"] for i in range(n)]
    assert dec == brute_map(n, cards, priors, feasible)[0]


# --- (d) 4x4 mini-Sudoku via BP + decimation --------------------------------


def _sudoku_template(givens):
    """16 cells (domain 4): each cell fans through two equality factors into its
    row, column, and box alldifferent constraints, plus a `g` DATA port used to
    clamp givens. `givens` maps (r, c) -> value in 0..3."""
    K = 4
    variables, factors, ports, blobs = {}, {}, {}, {}
    row_edges = {r: [] for r in range(4)}
    col_edges = {c: [] for c in range(4)}
    box_edges = {b: [] for b in range(4)}
    for r in range(4):
        for c in range(4):
            for tag in ("r", "cc", "b", "tmp", "g"):
                v = f"{tag}_{r}_{c}"
                variables[v] = VariableSpec(v, K)
            factors[f"eq1_{r}_{c}"] = FactorSpec(
                f"eq1_{r}_{c}", "equality",
                edges={"a": f"r_{r}_{c}", "b": f"cc_{r}_{c}", "c": f"tmp_{r}_{c}"})
            factors[f"eq2_{r}_{c}"] = FactorSpec(
                f"eq2_{r}_{c}", "equality",
                edges={"a": f"tmp_{r}_{c}", "b": f"b_{r}_{c}", "c": f"g_{r}_{c}"})
            ports[f"g_{r}_{c}"] = PortSpec(f"g_{r}_{c}", f"g_{r}_{c}", PortRole.DATA)
            row_edges[r].append(f"r_{r}_{c}")
            col_edges[c].append(f"cc_{r}_{c}")
            box_edges[(r // 2) * 2 + c // 2].append(f"b_{r}_{c}")
    for group, edges in [("row", row_edges), ("col", col_edges), ("box", box_edges)]:
        for key, es in edges.items():
            factors[f"{group}{key}"] = FactorSpec(
                f"{group}{key}", "alldifferent",
                edges={f"x{i}": e for i, e in enumerate(es)})
    t = Template("sudoku4", variables=variables, factors=factors, ports=ports, blobs=blobs)
    obs = {f"g_{r}_{c}": givens.get((r, c)) for r in range(4) for c in range(4)}
    return t, obs


def _brute_sudoku(givens):
    cells = [(r, c) for r in range(4) for c in range(4)]

    def ok(g):
        for i in range(4):
            if len(set(g[i, :])) < 4 or len(set(g[:, i])) < 4:
                return False
        for br in (0, 2):
            for bc in (0, 2):
                if len(set(g[br:br + 2, bc:bc + 2].flatten())) < 4:
                    return False
        return True

    sols = []

    def bt(g, idx):
        if idx == 16:
            if ok(g):
                sols.append(g.copy())
            return
        r, c = cells[idx]
        if (r, c) in givens:
            g[r, c] = givens[(r, c)]
            bt(g, idx + 1)
        else:
            for v in range(4):
                g[r, c] = v
                bt(g, idx + 1)
        g[r, c] = -1

    bt(-np.ones((4, 4), dtype=int), 0)
    return sols


@pytest.mark.slow
def test_mini_sudoku_decimation():
    solution = np.array([[0, 1, 2, 3], [2, 3, 0, 1], [1, 0, 3, 2], [3, 2, 1, 0]])
    givens = {(0, 0): 0, (0, 2): 2, (1, 1): 3, (1, 3): 1,
              (2, 0): 1, (2, 2): 3, (3, 1): 2, (3, 3): 0}
    sols = _brute_sudoku(givens)
    assert len(sols) == 1 and np.array_equal(sols[0], solution)  # unique in-test

    t, obs = _sudoku_template(givens)
    eng = Engine(compile_template(t))
    st = eng.bind_data(eng.init_state(), obs)
    st, decoded = csp.decimate(eng, st, n_sweeps=30, tol=1e-10)
    grid = np.array([[eng.decode(st)[f"g_{r}_{c}"] for c in range(4)] for r in range(4)])
    assert np.array_equal(grid, solution)


# --- (e) exactly_k ----------------------------------------------------------


def test_exactly_k_marginals_and_map():
    n, k = 6, 3
    rng = np.random.default_rng(21)
    priors = [rng.dirichlet(np.ones(2)) for _ in range(n)]
    t, arrays = priors_plus_constraints(
        n, 2, priors,
        FactorSpec("c", "exactly_k", edges={f"x{i}": f"x{i}" for i in range(n)},
                   param_blobs={"k": "kk"}),
        extra_blobs={"kk": BlobRef("kk", "kk")},
    )
    arrays["kk"] = np.array(k)
    feasible = lambda a: sum(a) == k

    eng = Engine(compile_template(t, arrays=arrays))
    st = eng.run(eng.init_state(), 40, tol=1e-13).require_converged()
    marg, logZ = enumerate_marginals(n, 2, priors, feasible)
    for i in range(n):
        np.testing.assert_allclose(eng.marginals(st)[f"x{i}"], marg[i], atol=1e-9)
    np.testing.assert_allclose(eng.bfe(st), -logZ, atol=1e-9)

    engm = Engine(compile_template(t, arrays=arrays, semiring="max"))
    stm = engm.run(engm.init_state(), 40, harden_last=0).state
    assert [engm.decode(stm)[f"x{i}"] for i in range(n)] == brute_map(n, 2, priors, feasible)[0]


def test_at_most_k_marginals():
    n, k = 5, 2
    rng = np.random.default_rng(22)
    priors = [rng.dirichlet(np.ones(2)) for _ in range(n)]
    t, arrays = priors_plus_constraints(
        n, 2, priors,
        FactorSpec("c", "at_most_k", edges={f"x{i}": f"x{i}" for i in range(n)},
                   param_blobs={"k": "kk"}),
        extra_blobs={"kk": BlobRef("kk", "kk")},
    )
    arrays["kk"] = np.array(k)
    feasible = lambda a: sum(a) <= k
    eng = Engine(compile_template(t, arrays=arrays))
    st = eng.run(eng.init_state(), 40, tol=1e-13).require_converged()
    marg, logZ = enumerate_marginals(n, 2, priors, feasible)
    for i in range(n):
        np.testing.assert_allclose(eng.marginals(st)[f"x{i}"], marg[i], atol=1e-9)
    np.testing.assert_allclose(eng.bfe(st), -logZ, atol=1e-9)


# --- (f) mixed soft + hard: MAP and BFE = -log Z ----------------------------


def test_mixed_soft_hard_tree():
    """Soft categorical priors + one alldifferent hub (a tree: the constraint
    node is the single cycle-free hub). MAP matches enumeration and the sum-mode
    BFE equals -log Z of the constrained model exactly."""
    n = K = 4
    rng = np.random.default_rng(31)
    priors = [rng.dirichlet(np.ones(K)) for _ in range(n)]
    t, arrays = priors_plus_constraints(n, K, priors, _alldiff(n))
    feasible = lambda a: len(set(a)) == n

    eng = Engine(compile_template(t, arrays=arrays))
    st = eng.run(eng.init_state(), 40, tol=1e-13).require_converged()
    marg, logZ = enumerate_marginals(n, K, priors, feasible)
    np.testing.assert_allclose(eng.bfe(st), -logZ, atol=1e-9)

    engm = Engine(compile_template(t, arrays=arrays, semiring="max"))
    stm = engm.run(engm.init_state(), 40, harden_last=0).state
    _, map_energy = brute_map(n, K, priors, feasible)
    np.testing.assert_allclose(engm.objective(stm), map_energy, atol=1e-12)


# --- (g) ledger API ---------------------------------------------------------


def test_bfe_raises_in_max_mode():
    n = K = 4
    rng = np.random.default_rng(41)
    priors = [rng.dirichlet(np.ones(K)) for _ in range(n)]
    t, arrays = priors_plus_constraints(n, K, priors, _alldiff(n))
    engm = Engine(compile_template(t, arrays=arrays, semiring="max"))
    stm = engm.run(engm.init_state(), 20, harden_last=0).state
    with pytest.raises(RuntimeError, match="objective value, not a free energy"):
        engm.bfe(stm)
    # objective is meaningful in both semirings — sum mode decodes too.
    eng = Engine(compile_template(t, arrays=arrays))
    st = eng.run(eng.init_state(), 20, tol=1e-13).require_converged()
    assert isinstance(eng.objective(st), float)


def test_max_mode_rejects_vmp_and_gaussian():
    from cffg.models.kalman import lgssm

    tk, ar = lgssm(n_steps=2, f=np.eye(1), q=np.eye(1), h=np.eye(1), r=np.eye(1), m0=np.zeros(1), p0=np.eye(1))
    with pytest.raises(CompileError, match="Gaussian"):
        compile_template(tk, arrays=ar, semiring="max")


# --- (h) bipartite matching exactness (Bayati-Shah-Sharma) ------------------


@pytest.mark.parametrize(
    "seed", [pytest.param(seed, marks=pytest.mark.slow if seed >= 2 else ()) for seed in range(4)]
)
def test_bipartite_matching_exact(seed):
    """K_{4,4} with random distinct weights as a mixed model (soft unary weights
    + alldifferent): max-product decode == the optimal assignment (Hungarian)."""
    from scipy.optimize import linear_sum_assignment

    n = K = 4
    rng = np.random.default_rng(100 + seed)
    W = rng.uniform(0.0, 5.0, (n, K))  # W[i, j] = weight of matching left i to right j
    # unary priors ∝ exp(W): max Π priors[i][x_i] == max Σ W subject to permutation
    priors = [np.exp(W[i]) / np.exp(W[i]).sum() for i in range(n)]
    t, arrays = priors_plus_constraints(n, K, priors, _alldiff(n))

    engm = Engine(compile_template(t, arrays=arrays, semiring="max"))
    stm = engm.run(engm.init_state(), 40, harden_last=0).state
    dec = [engm.decode(stm)[f"x{i}"] for i in range(n)]
    _, opt = linear_sum_assignment(-W)  # max-weight assignment
    assert dec == list(opt)


# --- (i) scale + dtype ------------------------------------------------------


def test_f32_smoke_alldifferent():
    """Runs under JAX's default float32 without NaNs (the _norm_pad / NEG floor
    survive single precision on a constraint node)."""
    import jax

    was = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", False)
    try:
        n = K = 4
        rng = np.random.default_rng(7)
        priors = [rng.dirichlet(np.ones(K)).astype(np.float32) for _ in range(n)]
        t, arrays = priors_plus_constraints(n, K, priors, _alldiff(n))
        eng = Engine(compile_template(t, arrays=arrays))
        st = eng.run(eng.init_state(), 30).state
        for i in range(n):
            assert np.all(np.isfinite(eng.marginals(st)[f"x{i}"]))
        assert np.isfinite(eng.bfe(st))
    finally:
        jax.config.update("jax_enable_x64", was)


@pytest.mark.parametrize("n", [100, pytest.param(1000, marks=pytest.mark.slow)])
def test_100_variable_chain_vs_viterbi_dp(n):
    """A length-100 categorical/matrix_cat chain at max mode decodes to the same
    path as a plain numpy Viterbi DP (scale case, tree, exact)."""
    K = 4
    rng = np.random.default_rng(3)
    d0 = rng.dirichlet(np.ones(K))
    Ts = [rng.uniform(0.1, 1.0, (K, K)) for _ in range(n - 1)]
    Ts = [T / T.sum(0, keepdims=True) for T in Ts]

    variables = {f"z{i}": VariableSpec(f"z{i}", K) for i in range(n)}
    factors = {"p": _cat("p", "z0", "d0")}
    blobs = {"d0": BlobRef("d0", "d0")}
    for i in range(n - 1):
        factors[f"t{i}"] = FactorSpec(
            f"t{i}", "matrix_cat", edges={"out": f"z{i + 1}", "in": f"z{i}"},
            param_blobs={"matrix": f"T{i}"})
        blobs[f"T{i}"] = BlobRef(f"T{i}", f"T{i}")
    ports = {"last": PortSpec("last", f"z{n - 1}", PortRole.DATA)}
    t = Template("chain100", variables=variables, factors=factors, ports=ports, blobs=blobs)
    arrays = {"d0": d0, **{f"T{i}": Ts[i] for i in range(n - 1)}}
    eng = Engine(compile_template(t, arrays=arrays, semiring="max"))
    result = eng.run(eng.init_state(), 2 * n, tol=1e-12, harden_last=0)
    assert result.status is RunStatus.CONVERGED
    st = result.state
    assignment = eng.decode(st)
    dec = [assignment[f"z{i}"] for i in range(n)]

    # numpy Viterbi in log space
    logd = np.log(d0)
    logT = [np.log(T) for T in Ts]
    delta = logd.copy()
    back = []
    for i in range(n - 1):
        scores = logT[i] + delta[None, :]  # [K_next, K_prev]
        back.append(np.argmax(scores, axis=1))
        delta = scores.max(axis=1)
    path = [int(np.argmax(delta))]
    for i in range(n - 2, -1, -1):
        path.append(int(back[i][path[-1]]))
    path = path[::-1]
    assert dec == path


# --- viz --------------------------------------------------------------------


def test_constraint_glyphs_and_diagram(viz_gallery):
    from cffg.viz import derive
    from cffg.viz.diagram import GLYPHS

    assert GLYPHS["alldifferent"] == "!="
    n = K = 4
    rng = np.random.default_rng(0)
    priors = [rng.dirichlet(np.ones(K)) for _ in range(n)]
    t, _ = priors_plus_constraints(n, K, priors, _alldiff(n))
    d = derive(t)
    assert d.nodes["c"].glyph == "!="
    viz_gallery(t, tag="alldifferent over four categorical priors")


@pytest.mark.parametrize("schedule", ["auto", "flood"])
@pytest.mark.parametrize("enabled", [False, True])
def test_commitments_survive_sweeps_and_mixed_batch_permutations(enabled, schedule):
    import jax
    from cffg.agents.colony import Colony, _batch_signature

    p = [np.array([.1, .9]), np.array([.8, .2])]
    template, arrays = priors_plus_constraints(2, 2, p, _alldiff(2))
    with jax.enable_x64(enabled):
        for order in ((1, 0, 2), (2, 1, 0)):
            colony = Colony(schedule=schedule)
            ids = {label: colony.spawn(template, arrays) for label in order}
            engine = next(iter(colony.engines.values()))
            for choice, iid in ids.items():
                instance = colony.instances[iid]
                original = instance.state
                state = csp.clamp_edge(engine, original, "x0", choice % 2)
                if choice == 2:
                    state = csp.clamp_edge(engine, state, "x1", 0)
                assert _batch_signature(state) == _batch_signature(original)
                assert not original.clamp_mask.any()
                instance.state = state
            for _ in range(2):
                results = colony.run(16, tol=1e-5)
                assert results[ids[2]].status is RunStatus.INFEASIBLE
                for choice in (0, 1):
                    state = results[ids[choice]].require_converged()
                    assert engine.decode(state) == {"x0": choice, "x1": 1-choice}
                    assert engine.decode(engine.step(state)) == engine.decode(state)
                    wrong = {"x0": 1-choice, "x1": choice}
                    assert engine.score_assignment(state, wrong).conflicting_clamps == ("x0",)
                    assert engine.bfe(state) == pytest.approx(-np.log(p[0][choice]*p[1][1-choice]),
                                                              abs=128*np.finfo(state.messages.dtype).eps)


def test_decimation_exhaustion_is_not_a_proof_and_retry_preserves_data():
    from test_constraint_data import constraint_model

    template, arrays = constraint_model("table", [[1, 0]])
    engine = Engine(compile_template(template, arrays=arrays))
    original = engine.bind_data(engine.init_state(), {"b": 0})
    # A zero-sweep proposal follows the initial tie to a=0. The next branch works.
    options = dict(n_sweeps=0, backtrack=True)
    found = csp.decimate(engine, original, **options)
    assert found.status is csp.DecimationStatus.SATISFIED
    assert found.assignment == {"a": 1, "b": 0}
    assert np.isfinite(engine.score_assignment(original, found.assignment).energy)
    for cap in (dict(max_nodes=found.nodes - 1), dict(max_rounds=1), dict(backtrack=False)):
        failed = csp.decimate(engine, original, **(options | cap))
        assert failed.status is csp.DecimationStatus.SEARCH_FAILED
        assert failed.assignment is None and failed.state is original
    contradictory = engine.bind_data(original, {"a": 0})
    proven = csp.decimate(engine, contradictory, backtrack=True)
    assert proven.status is csp.DecimationStatus.INFEASIBLE_PROVEN
    assert proven.state is contradictory


def test_persistent_clamp_at_an_internal_tree_edge():
    from test_ledger import _binary_chain

    for schedule in ("auto", "flood"):
        engine = _binary_chain(20, schedule)
        state = csp.clamp_edge(engine, engine.init_state(), "x10", 1)
        for _ in range(2):
            state = engine.run(state, 32, tol=1e-6).require_converged()
            np.testing.assert_array_equal(engine.marginals(state)["x10"], [0, 1])
            assert engine.decode(state) == {f"x{i}": 1 - i % 2 for i in range(21)}
        with pytest.raises(ValueError, match="conflicting clamp"):
            csp.clamp_edge(engine, state, "x10", 0)


def test_clamp_does_not_override_rebound_data():
    import jax
    from test_constraint_data import constraint_model

    template, arrays = constraint_model("table", [[0, 1], [1, 0]])
    engine = Engine(compile_template(template, arrays=arrays))
    state = csp.clamp_edge(engine, engine.init_state(), "a", 1)
    impossible = jax.jit(lambda s: engine.bind_data(s, {"a": 0}))(state)
    assert engine.run(impossible, 8).status is RunStatus.INFEASIBLE
    assert engine.score_assignment(impossible, {"a": 1, "b": 0}).conflicting_data == ("a",)
    restored = engine.bind_data(impossible, {"a": None})
    assert engine.run(restored, 8, tol=1e-6).status is RunStatus.CONVERGED
    assert engine.decode(restored)["a"] == 1


@pytest.mark.parametrize("schedule", ["auto", "flood"])
def test_mean_field_is_not_an_infeasibility_proof(schedule):
    from test_compiled_iteration import host

    from cffg.core import ConstraintKind, ConstraintSpec
    from cffg.models.factored import _Graph
    from cffg.vm.estimate import estimate

    graph = _Graph("two anti-diagonal likelihoods")
    for name in ("x", "y"):
        graph.factor("prior_" + name, "categorical", {"out": (name, 2)},
                     param_blobs={"statistic": graph.blob(name, [.9, .1])})
    for name in ("left", "right"):
        graph.factor(name, "matrix_cat", {"in": ("x", 2), "out": ("y", 2)},
                     param_blobs={"matrix": graph.blob(name, np.eye(2)[::-1])})
    template, edges = graph.materialize()
    template.constraints = [ConstraintSpec(ConstraintKind.MEAN_FIELD, name)
                            for name in ("left", "right")]
    engine = Engine(compile_template(template, arrays=graph.arrays), schedule=schedule)
    state = engine.init_state()
    witness = {name: int(name.startswith("y")) for name in template.variables}
    assert engine.score_assignment(state, witness).energy == pytest.approx(-np.log(.09))
    collapsed = engine.run(state, 10, tol=1e-6)
    assert collapsed.status is RunStatus.VARIATIONAL_COLLAPSE
    reference = engine._finalize_messages(host(engine, state, 10, tol=1e-6))
    assert (reference.status, reference.failure) == (collapsed.status, collapsed.failure)
    assert collapsed.failure.reason == "empty_variational_support"
    assert collapsed.failure.iteration == collapsed.iterations > 0
    assert np.isposinf(collapsed.free_energies[-1])
    assert np.isposinf(engine.bfe(collapsed.state))
    assert engine.fe_breakdown(collapsed.state).entries[0].owner_name == collapsed.failure.reason
    if schedule == "flood":
        timing = estimate(engine, state=state, sample_iters=10, batch_size=2)
        assert timing.calibration_status is collapsed.status and timing.predict_seconds(2) is None
    retry = engine.run(collapsed.state, 10)
    assert retry.status is RunStatus.VARIATIONAL_COLLAPSE
    assert retry.failure.iteration == 0 and retry.failure.phase == "initialization"
    limited = csp.decimate(engine, state, backtrack=True, max_nodes=1)
    assert limited.status is csp.DecimationStatus.SEARCH_FAILED and limited.state is state
    result = csp.decimate(engine, state, backtrack=True)
    assert result.status is csp.DecimationStatus.SATISFIED
    assert engine.score_assignment(state, result.assignment).energy == pytest.approx(-np.log(.09))

    # A direct contradiction in the committed evidence is still a proof.
    for role in ("in", "out"):
        state = csp.clamp_edge(engine, state, edges["factor", "left", role], 0)
    refused = engine.run(state, 10)
    assert refused.status is RunStatus.INFEASIBLE and refused.failure.reason == "empty_support"
    impossible = csp.decimate(engine, state, backtrack=True, max_nodes=1)
    assert impossible.status is csp.DecimationStatus.INFEASIBLE_PROVEN


@pytest.mark.parametrize("kind", ["alldifferent", "exactly_k", "at_most_k", "table"])
@pytest.mark.parametrize("schedule", ["auto", "flood"])
def test_tied_constraint_traceback(kind, schedule):
    k = 3 if kind == "alldifferent" else 2
    params = {} if k == 3 else ({"table": "v"} if kind == "table" else {"k": "v"})
    node = FactorSpec("c", kind, {f"x{i}": f"x{i}" for i in range(3)}, param_blobs=params)
    t, arrays = priors_plus_constraints(3, k, np.full((3, k), 1/k), node,
                                        {"v": BlobRef("v", "v")} if params else None)
    if params:
        arrays["v"] = np.array([[1, 0, 0], [0, 1, 0]]) if kind == "table" else np.array(1)
    engine = Engine(compile_template(t, arrays=arrays, semiring="max"), schedule=schedule)
    result = engine.run(engine.init_state(), 20, tol=1e-6)
    labels = engine.decode(result.require_converged())
    assert engine.objective(result.state) == pytest.approx(3 * np.log(k))
    if kind == "alldifferent":
        assert sorted(labels.values()) == [0, 1, 2]
    elif kind != "at_most_k":
        assert sum(labels.values()) == 1
    else:
        assert sum(labels.values()) <= 1


def opposing_tree(diagonal=.1, *, near=False, schedule="auto"):
    t = Template("opposing", variables={key: VariableSpec(key, 2) for key in "xy"})
    t.factors = {"a": _cat("a", "x", "prior"), "b": _cat("b", "y", "prior"),
                 "m": FactorSpec("m", "matrix_cat", {"in": "x", "out": "y"}, param_blobs={"matrix": "m"})}
    t.blobs = {name: BlobRef(name, name) for name in ("m", "prior")}
    w = np.float32(.9) if near else 1 - diagonal
    z = np.nextafter(w, np.float32(1)) if near else w
    arrays = {"m": np.array([[1-z, w], [z, 1-w]]), "prior": np.full(2, .5)}
    return Engine(compile_template(t, arrays=arrays, semiring="max"), schedule=schedule)


@pytest.mark.parametrize("diagonal,near", [(.1, False), (0., False), (.1, True)])
def test_opposing_conditional_traceback(diagonal, near):
    import jax
    with jax.enable_x64(not near):
        engine = opposing_tree(diagonal, near=near)
        state = engine.run(engine.init_state(), 10, tol=1e-6).require_converged()
        assert engine.decode(state) == {"x": 0, "y": 1}
        assert engine.objective(state) == pytest.approx(-np.log(.25 * (1-diagonal)))
        for q in engine.marginals(state).values():
            np.testing.assert_allclose(q, [.5, .5], atol=1e-6)


@pytest.mark.parametrize("x64", [False, True])
def test_self_loop_traceback_requires_fixed_label(x64):
    import jax

    from cffg.vm.tree_map import traceback

    template = Template("self_loop", variables={"x": VariableSpec("x", 2)})
    template.blobs["m"] = BlobRef("m", "m.npy")
    template.factors["m"] = FactorSpec(
        "m", "matrix_cat", {"in": "x", "out": "x"}, param_blobs={"matrix": "m"}
    )
    # The best off-diagonal tuples assign two different labels to the same wire.
    with jax.enable_x64(x64):
        matrix = np.array([[0.2, 0.95], [0.8, 0.05]])
        engine = Engine(compile_template(template, arrays={"m": matrix}, semiring="max"))
        assert engine.schedule.kind == "colored"
        state = engine.run(engine.init_state(), 20, damp=0.5, tol=1e-6).require_converged()
        assert engine.decode(state) == {"x": 0}
        assert traceback(engine.arena, state) is None

        fixed = csp.clamp_edge(engine, state, "x", 1)
        trace = traceback(engine.arena, fixed)
        assert trace is not None and trace.assignment == {"x": 1}
        assert float(trace.energy) == pytest.approx(-np.log(matrix[1, 1]))
        assert engine.decode(fixed) == {"x": 1}
