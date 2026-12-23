"""Hard-constraint (indicator) factor library and min-sum helpers (cff-e8zk).

Constraint factors are indicator functions over a runtime-chosen number of
discrete edges x0..x{n-1}: log-potential entries live in {0, NEG}. Their
messages are computed COMBINATORIALLY — the full potential tensor is never
materialized (K^n). Each type ships a message function and a node-energy
function, mirroring cffg.rules conventions:

  * message fn (inc [n, k_max] log-messages, cards, k_max, op) -> [n, k_max]
    normalized+padded outgoing log-messages. `k_max` is local to this
    constraint, never a model-wide arena width. `op` is the marginalization
    reduction: logsumexp for sum-product / max for min-sum (max-product). The
    engine passes op = arena's semiring reduction, so one code path serves both
    the BFE ledger (sum) and MAP inference (max).

  * node-energy fn (inc [n, k_max], cards) -> scalar Bethe node term for the
    sum-product ledger. An indicator has log f = 0 on its support, so its node
    term is E_q[log q_a] on the support: F_a = E_q[weight] - log Z_a where
    weight(x) = Σ_j M[j][x_j] and Z_a is the constraint's (sum-semiring)
    partition function — both read off the SAME exact DP, no enumeration of the
    K^n joint (the -log Z_a on the support is exactly what makes the constrained
    BFE report -log Z of the constrained model, cff-e8zk spec note 3).

alldifferent uses an exact bitmask DP over used-value subsets (a submatrix
permanent in the sum semiring; the assignment problem in max) — O(2^K) in the
shared cardinality K, validated K, n <= 10 at compile. Larger n is the
permanent-approximation regime (Huang & Jebara, arXiv:0908.1769); the exact DP
here is the anchor those approximations are measured against. Max-product on
alldifferent is exact and convergent for max-weight bipartite matching iff the
MAP is unique (Bayati, Shah & Sharma, IEEE-IT 54(3) 2008).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import isfinite
from operator import index

import numpy as np

import jax.numpy as jnp
from jax.scipy.special import logsumexp

from cffg.compiled import NEG
from cffg.runtime_types import RunStatus, State, _replace


def _norm_pad(x: jnp.ndarray, card: int, k_max: int) -> jnp.ndarray:
    """Normalize a [card] log-message and NEG-pad to k_max (constant shift; the
    normalizer is arbitrary for max-product, so logsumexp serves both)."""
    x = x - logsumexp(x)
    pad = jnp.full((k_max - card,), NEG, dtype=x.dtype)
    return jnp.concatenate([x, pad])


# --- alldifferent -----------------------------------------------------------


def _alldiff_raw(inc: jnp.ndarray, K: int, op) -> jnp.ndarray:
    """Raw (unnormalized) outgoing messages [n, K] for alldifferent over n edges
    of shared cardinality K. Message to edge i at value v = op over injective
    assignments of the OTHER n-1 edges to distinct values != v of the sum of
    their incoming messages. Bitmask DP over used-value subsets: for target i,
    dp[S] = op over injective assignments of edges != i using exactly value-set
    S; msg_to_i(v) = op over S not containing v of dp[S]."""
    n = inc.shape[0]
    full = 1 << K
    Sar = jnp.arange(full)
    bit_in = jnp.stack([((Sar >> v) & 1) == 1 for v in range(K)])  # [K, full]
    src = jnp.stack([Sar ^ (1 << v) for v in range(K)])  # [K, full]: S with v removed
    outs = []
    for i in range(n):
        dp = jnp.full((full,), NEG).at[0].set(0.0)
        for j in range(n):
            if j == i:
                continue
            mj = inc[j, :K]
            # newdp[S'] = op_v [ v in S' ] ( dp[S' \ v] + mj[v] )
            per_v = jnp.where(bit_in, dp[src] + mj[:, None], NEG)  # [K, full]
            dp = op(per_v, axis=0)
        msg_v = [op(jnp.where(bit_in[v], NEG, dp), axis=0) for v in range(K)]
        outs.append(jnp.stack(msg_v))
    return jnp.stack(outs)  # [n, K]


def alldifferent_messages(inc, cards, k_max, op):
    K = cards[0]  # shared cardinality (validated equal at compile)
    raw = _alldiff_raw(inc, K, op)
    return jnp.stack([_norm_pad(raw[i], K, k_max) for i in range(raw.shape[0])])


def alldifferent_energy(inc, cards):
    K = cards[0]
    raw = _alldiff_raw(inc, K, logsumexp)  # sum semiring for the ledger
    return _indicator_energy(inc, raw, cards)


# --- exactly_k / at_most_k (binary edges) -----------------------------------


def _count_raw(inc: jnp.ndarray, k: int, op, at_most: bool) -> jnp.ndarray:
    """Raw outgoing messages [n, 2] for a cardinality constraint on n binary
    edges: exactly_k enforces Σ x_j == k, at_most_k enforces Σ x_j <= k. Prefix-
    count DP: forward[i][c] = op over edges < i summing to c; backward[i][c] =
    op over edges > i summing to c; message to edge i at bit b combines the two
    halves subject to the total count constraint."""
    n = inc.shape[0]
    ncount = n + 1  # counts 0..n
    m0 = inc[:, 0]
    m1 = inc[:, 1]

    def roll_up(dp, mv0, mv1):  # add one edge: dp'[c] = op(dp[c]+m0, dp[c-1]+m1)
        stay = dp + mv0
        take = jnp.concatenate([jnp.full((1,), NEG), dp[:-1]]) + mv1
        return op(jnp.stack([stay, take]), axis=0)

    fwd = [jnp.full((ncount,), NEG).at[0].set(0.0)]  # fwd[i]: edges 0..i-1
    for i in range(n):
        fwd.append(roll_up(fwd[i], m0[i], m1[i]))
    bwd = [None] * (n + 1)
    bwd[n] = jnp.full((ncount,), NEG).at[0].set(0.0)  # bwd[i]: edges i..n-1
    for i in range(n - 1, -1, -1):
        bwd[i] = roll_up(bwd[i + 1], m0[i], m1[i])

    counts = jnp.arange(ncount)
    outs = []
    for i in range(n):
        left = fwd[i]  # over edges < i, count c_l
        right = bwd[i + 1]  # over edges > i, count c_r
        # combined[c] = op over c_l + c_r == c of left[c_l] + right[c_r]
        comb = left[:, None] + right[None, :]  # [ncount, ncount]
        tot = counts[:, None] + counts[None, :]  # c_l + c_r
        msg_b = []
        for b in range(2):
            if at_most:
                keep = tot <= (k - b)
            else:
                keep = tot == (k - b)
            msg_b.append(op(jnp.where(keep, comb, NEG).reshape(-1), axis=0))
        outs.append(jnp.stack(msg_b))  # [2]
    return jnp.stack(outs)  # [n, 2]


def exactly_k_messages(inc, cards, k_max, op, *, k):
    raw = _count_raw(inc, k, op, at_most=False)
    return jnp.stack([_norm_pad(raw[i], 2, k_max) for i in range(raw.shape[0])])


def at_most_k_messages(inc, cards, k_max, op, *, k):
    raw = _count_raw(inc, k, op, at_most=True)
    return jnp.stack([_norm_pad(raw[i], 2, k_max) for i in range(raw.shape[0])])


def exactly_k_energy(inc, cards, *, k):
    raw = _count_raw(inc, k, logsumexp, at_most=False)
    return _indicator_energy(inc, raw, cards)


def at_most_k_energy(inc, cards, *, k):
    raw = _count_raw(inc, k, logsumexp, at_most=True)
    return _indicator_energy(inc, raw, cards)


# --- table (explicit support enumeration) -----------------------------------


def _table_weights(inc: jnp.ndarray, table: jnp.ndarray) -> jnp.ndarray:
    """Per-tuple log-weight w_t = Σ_j M[j][table[t, j]] over the allowed tuples
    (table [T, n] of ints)."""
    n = table.shape[1]
    cols = [inc[j][table[:, j]] for j in range(n)]  # each [T]
    return jnp.stack(cols).sum(axis=0)  # [T]


def table_messages(inc, cards, k_max, op, *, table):
    n = table.shape[1]
    w = _table_weights(inc, table)  # [T]
    outs = []
    for j in range(n):
        Kj = cards[j]
        vals = table[:, j]  # [T]
        # msg_j(v) = op over tuples with table[:,j]==v of (w_t - M[j][v])
        contrib = w - inc[j][vals]
        msg = jnp.stack(
            [op(jnp.where(vals == v, contrib, NEG), axis=0) for v in range(Kj)]
        )
        outs.append(_norm_pad(msg, Kj, k_max))
    return jnp.stack(outs)


def table_energy(inc, cards, *, table):
    w = _table_weights(inc, table)  # [T]
    logZ = logsumexp(w)
    q = jnp.exp(w - logZ)
    # F_a = Σ_t q_t w_t - log Z_a  ( = Σ q_a log q_a on the support, log f = 0 )
    return (q * w).sum() - logZ


# --- shared indicator node energy -------------------------------------------


def _indicator_energy(inc: jnp.ndarray, raw: jnp.ndarray, cards) -> jnp.ndarray:
    """Bethe node term for an indicator factor from its exact sum-semiring
    messages `raw` [n, K]: F_a = E_q[weight] - log Z_a, with log f = 0 on the
    support. q_j(v) = softmax_v(M[j][v] + raw_j(v)) is the node-belief marginal
    on edge j; Z_a = Σ_v exp(M[0][v] + raw_0(v)) (consistent across edges)."""
    n = inc.shape[0]
    K0 = cards[0]
    belief0 = inc[0, :K0] + raw[0, :K0]
    logZ = logsumexp(belief0)
    e = jnp.asarray(0.0)
    for j in range(n):
        Kj = cards[j]
        b = inc[j, :Kj] + raw[j, :Kj]
        qj = jnp.exp(b - logsumexp(b))
        e = e + (qj * inc[j, :Kj]).sum()
    return e - logZ


# Dispatch tables (mirroring rules.BP_UPDATES / rules.NODE_ENERGIES). The k /
# table scalars are static compile-time detail, so they are bound per-factor by
# the engine rather than passed through here.
CONSTRAINT_MESSAGES = {
    "alldifferent": alldifferent_messages,
    "exactly_k": exactly_k_messages,
    "at_most_k": at_most_k_messages,
    "table": table_messages,
}
CONSTRAINT_ENERGIES = {
    "alldifferent": alldifferent_energy,
    "exactly_k": exactly_k_energy,
    "at_most_k": at_most_k_energy,
    "table": table_energy,
}


class DecimationStatus(str, Enum):
    SATISFIED = "satisfied"
    INFEASIBLE_PROVEN = "infeasible_proven"
    SEARCH_FAILED = "search_failed"


@dataclass(frozen=True)
class DecimationResult:
    status: DecimationStatus
    state: State
    assignment: dict[str, int] | None
    nodes: int
    reason: str

    def __iter__(self):
        """Keep successful (state, assignment) unpacking without hiding failures."""
        if self.status is not DecimationStatus.SATISFIED:
            raise RuntimeError(f"decimation {self.status.value}: {self.reason}")
        yield self.state
        yield self.assignment


def clamp_edge(engine, state: State, var: str, value: int) -> State:
    """Commit a categorical label on both directions without changing DATA or parameters."""
    edge = engine.arena.edges[var]
    if edge.dim or edge.ef or edge.param_shape:
        raise ValueError(f"{var!r} is not an ordinary categorical edge")
    if engine.arena.gfe_groups or engine.arena.gfe_tm_groups or engine.arena.hybrid_gfe_groups:
        raise ValueError("CSP evidence requires a discrete graph without P-substitution")
    value = index(value)
    if not 0 <= value < edge.card:
        raise ValueError(f"label {value} outside {var!r} cardinality {edge.card}")
    indices = engine.arena.message_indices([edge.slot0, edge.slot1], edge.card)
    chosen = jnp.arange(edge.card) == value
    if np.asarray(state.clamp_mask)[indices[0, 0]]:
        if not np.asarray(state.clamp_evidence)[indices[0, value]]:
            raise ValueError(f"conflicting clamp for {var!r}")
        return state
    # External evidence remains visible to assignment validation even when
    # a contradictory choice empties the other side of the edge.
    row = jnp.where(chosen, 0., NEG).astype(state.messages.dtype)
    data = edge.slot1 in engine.arena.data_slots.values()
    external = state.messages[indices[1]]
    bound = data and np.any(np.asarray(external) == np.asarray(NEG, external.dtype))
    other = external if bound else row
    mask = state.clamp_mask.at[indices[0]].set(True).at[indices[1]].set(not bound)
    return _replace(
        state,
        clamp_mask=mask,
        clamp_evidence=state.clamp_evidence.at[indices].set(chosen),
        messages=state.messages.at[indices[0]].set(row).at[indices[1]].set(other),
    )


def _entropy(probability):
    positive = probability[probability > 0]
    return -float(positive @ np.log(positive))


def decimate(engine, state, *, max_rounds=None, max_nodes=None, backtrack=False,
             n_sweeps=20, damp=0.0, tol=1e-9):
    """Search using low-entropy branches. Only exact support or exhaustion proves failure.

    The default follows the most probable choice. With backtracking, even
    labels whose probabilities underflow remain eligible. Limits count newly
    committed edges along a path and visited nodes including the root.
    Mean-field updates may order the search. Only the original DATA and
    commitments can establish local contradictions on a mean-field graph.
    """
    from cffg.iteration_tolerance import validate_damping
    from cffg.runtime_checks import state_is_finite

    validate_damping(damp)
    arena = engine.arena
    edges = arena.edges
    if (arena.n_gslots or arena.n_efslots or arena.dirichlet_groups
            or arena.gfe_groups or arena.gfe_tm_groups):
        raise ValueError("decimation requires an ordinary discrete model")
    mean_field = any(group.mode == "vmp" for group in arena.groups)
    mask = np.asarray(state.clamp_mask)
    initial = {
        name: int(np.argmax(np.asarray(state.clamp_evidence)[engine.arena.message_indices(e.slot0, e.card)]))
        for name, e in edges.items() if not e.dim and not e.ef and not e.param_shape
        and mask[engine.arena.message_starts[e.slot0]]
    }
    depth = len(edges) if max_rounds is None else index(max_rounds)
    budget = np.inf if max_nodes is None else index(max_nodes)
    if depth < 0 or budget < 0 or n_sweeps < 0:
        raise ValueError("decimation limits must be nonnegative")
    if not state_is_finite(state):
        return DecimationResult(DecimationStatus.SEARCH_FAILED, state, None, 0, "nonfinite state")

    # Never use zero support left by a previous run as original evidence.
    # Start propagation from vacuous messages plus only DATA and commitments.
    messages = np.asarray(engine._uniform_messages()).astype(state.messages.dtype)
    source = np.asarray(state.messages)
    for port, slot in arena.data_slots.items():
        indices = arena.message_indices(slot, edges[arena.ports[port].variable].card)
        messages[indices] = source[indices]
    messages[mask] = np.where(np.asarray(state.clamp_evidence)[mask], 0., NEG)
    root = _replace(state, messages=jnp.asarray(messages))
    visited = 0
    incomplete = None
    pending = [(root, initial)]
    while pending:
        if visited >= budget:
            incomplete = "node limit"
            break
        current, choices = pending.pop()
        visited += 1
        if len(choices) == len(edges):
            energy = engine.score_assignment(state, choices).energy
            if isfinite(energy):
                return DecimationResult(DecimationStatus.SATISFIED, current, choices, visited,
                                        "verified assignment")
            if np.isnan(energy):
                incomplete = "invalid assignment energy"
            continue
        # VMP averages log zeros with fractional beliefs. Its inferred zeros
        # cannot exclude tuples, even on a different edge after propagation.
        if mean_field and engine._has_zero_support(current):
            continue
        outcome = engine.run(current, n_sweeps, tol=tol, damp=damp, harden_last=0)
        if not mean_field and outcome.status is RunStatus.INFEASIBLE:
            continue
        if (outcome.status is RunStatus.DIVERGED
                and (arena.semiring != "max" or not state_is_finite(outcome.state))):
            incomplete = "inference diverged"
            continue
        if len(choices) - len(initial) >= depth:
            incomplete = "depth limit"
            continue
        collapsed = outcome.status in (RunStatus.INFEASIBLE, RunStatus.VARIATIONAL_FAILURE)
        ranked = current if collapsed else outcome.state
        marginals = engine.marginals(ranked)
        free = [name for name in edges if name not in choices]
        name = min(free, key=lambda k: _entropy(marginals[k]))
        order = np.argsort(-marginals[name], kind="stable")
        if not backtrack and len(order) > 1:
            order = order[:1]
            incomplete = "greedy branch failed"
        for label in reversed(order):
            branch = clamp_edge(engine, current if mean_field else outcome.state, name, int(label))
            pending.append((branch, {**choices, name: int(label)}))

    if incomplete:
        return DecimationResult(DecimationStatus.SEARCH_FAILED, state, None, visited, incomplete)
    return DecimationResult(DecimationStatus.INFEASIBLE_PROVEN, state, None, visited,
                            "empty support" if visited == 1 else "all branches excluded")
