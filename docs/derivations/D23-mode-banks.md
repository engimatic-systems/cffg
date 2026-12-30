[← Back to Derivations Index](README.md)

# D23 — Reducing Gaussian histories within a mode

| Field | Summary |
|---|---|
| Status | Public mathematical reference, outside the wheel. No runtime adoption decision. |
| Question | Can two paths that end in the same discrete state imply different actions after a late reading? |
| Source | [D12](D12-hybrid-separators.md#4-reflected-mixture-temporal-counterexample) and Noumenal `5c381da361343f6af9ee353d9716f6d1aaa23c27` |
| Code | [JAX prototype](../../tests/oracles/history_reduction.py), [input adapter](../../tests/history_cases.py), [independent reference](../../tests/history_reference.py) |
| Replay | [Inputs](../../tests/fixtures/history-v1-inputs.json), [expected values and tolerances](../../tests/fixtures/history-v1-expected.json), [SHA-256 manifest](../../tests/fixtures/history-v1.sha256), [costs](../../notes/benchmarks/history-reduction.md) |

## 1. What survives a merge

The label $s$ is a physical mode. Several histories may share it.
[D12](D12-hybrid-separators.md) exhibits reflected mixtures with identical
separator moments and opposite learning biases. Here we can enumerate the
exact filtering distribution before asking what a limited memory loses.

Write $P(s,x)=\sum_i w_i [s=s_i]\mathcal N(x;m_i,V_i)$, with $\sum_i w_i=1$.
For $s_i=s_j$, put $w=w_i+w_j$, $a=w_i/w$, $b=w_j/w$. A replacement that
preserves the mode mass and its first two raw moments must have

$$
m=a m_i+b m_j,\qquad V=a V_i+b V_j+ab(m_i-m_j)(m_i-m_j)^\top .
$$

The last term preserves the separation of the two means, including its
off-diagonal entries. The slot that receives these moments has no unique
ancestral path.

### A local forward bound

Keep a latent label for the original component. In the reduced law preserve
the distribution of the label and give labels $i,j$ the replacement Gaussian
$G$. Leave the other conditionals alone. Forgetting the label contracts KL
by the log-sum inequality. For the two affected labels,

$$
2D(G_k\Vert G)=\log|V|-\log|V_k|-d+
\operatorname{tr}\left(V^{-1}[V_k+(m_k-m)(m_k-m)^\top]\right).
$$

The weighted trace sums to $wd$ by moment matching. Consequently

$$
0\le D(P\Vert P')\le\sum_{k\in\{i,j\}}w_k D(G_k\Vert G)
=\tfrac12(w\log|V|-w_i\log|V_i|-w_j\log|V_j|)=B_{ij}.
$$

This is the [Runnalls criterion](https://www.cs.kent.ac.uk/pubs/2007/2797/).
Within one reduction, matching raw moments is associative in exact arithmetic.
Keep all original leaf labels and apply the same proof to the final clusters.
Intermediate log determinants cancel, so the sum of local costs bounds the
forward KL for that compression. Conditioning changes the weights.
There is no such sum bound across observations, no reverse KL claim and
no graph free-energy term for the reduction.

## 2. Motion and capacity

The prototype first reduces the prior and takes a direct reading. For each
later transition use the applied input's affine map for the **source** $s$,

$$
m^- = F_s m + b_s,\qquad V^- = F_s V F_s^\top + Q_s .
$$

For $y=Hx+\epsilon$, $\epsilon\sim\mathcal N(0,R)$, write $S=HV^-H^\top+R$,
$e=y-Hm^-$, $G=V^-H^\top S^{-1}$. Score $\ell_i=\log\mathcal N(e;0,S)$
including all constants. The conditional moments are $m^-+Ge$ and
$(I-GH)V^-(I-GH)^\top+GRG^\top$. A missing observation uses $\ell_i=0$
and leaves the prediction alone. Finally branch to destination $t$ with

$$
\log w_{it}=\log w_i+\ell_i-\log Z+\log T_{t,s_i},
\qquad \log Z=\operatorname{logsumexp}_i(\log w_i+\ell_i).
$$

The destination predicts the **next** motion. This order differs from
destination-selected dynamics in the rolling IMM. Full path storage is
exact here only if every path fit throughout the prefix. Keeping more
slots later cannot separate already merged ancestors.

| Choice | Semantics |
|---|---|
| `capacity=None` | One Gaussian for each live mode at every reduction, including disappearance and return |
| Integer $K$ | Total slots across modes, odd values allowed. Repeatedly minimize $B_{ij}$ over same-mode pairs until at most $K$ remain. Too few slots for live modes fails. |
| Trace | Candidates use parent-major, destination-minor order. Lexicographically first minimum wins. Pair $(i,j)$ replaces $i$ and frees $j$ before stable compaction. Unused records are $(-1,-1)$. |
| Independent members | `vmap` runs separate tapes with separate normalizers. `Colony` reproduces independent one-Gaussian solves. No caller combines members into a posterior. |

## 3. A future observation can favor either density

Merge equal unit-variance Gaussians at $-3,3$ into $\mathcal N(0,10)$.
With reading noise variance $0.1$,

$$
\Delta(y)=\log\frac{\mathcal N(y;-3,1.1)+\mathcal N(y;3,1.1)}
                         {2\mathcal N(y;0,10.1)}.
$$

$\Delta(0)<0<\Delta(3)$. This is merged minus full negative log evidence.
For any $K=2,\ldots,16$, start with $K+1$ equally weighted components.
Put that pair in one mode and the remaining means $8,16,\ldots,8(K-1)$
in another. At separation $d$ the cost is $\log(1+d^2/4)/(K+1)$.
The separation-six pair is uniquely cheapest. The unchanged terms cancel
in the **density difference**, preserving the two signs.

### A rare loss can dominate a decision

Use $.9999\mathcal N(0,1)+.0001\mathcal N(10,1)$ and $Y|X\sim\mathcal N(X,1)$.
The matched mean is $.001$ and variance $1.009999$, giving a local upper
bound $\tfrac12\log(1.009999)=.00497467038$ nats. At $y=10$, the exact
rare-path probability is $1/(1+9999e^{-25})$. Its conditional mean is 10,
the other mean is 5 and both variances are $1/2$.

Declare losses for columns $X\le8$ and $X>8$ as $(1,1)$ for paying and
$(0,1000)$ for taking the risk. The preference is proportional to $\exp(-L)$
with one normalizer across the joint table. Thus expected negative log
preference differs from expected loss by the same constant for both actions.

| Representation | $P(X>8\mid y=10)$ | Expected risk loss | Choice |
|---|---:|---:|---|
| Two histories | .997660994 | 997.660994 | Pay 1 |
| Matched | .00001356336 | .01356336 | Risk |

Merged minus full log evidence is $+.0310852$ at $y=5$ and $-15.662813$
at $y=10$. A small integrated bound cannot certify a pointwise posterior
tail or a decision.

## 4. The late fix

Each of two equiprobable modes starts with locations $-3,3$ of mass
$.92,.08$ and standard deviation $.35$. Observe with standard deviation
$2.1$ **before** the last drift of $-.5$ or $.5$ according to mode.
Choose a target and a trim $u\in[-.9,.9]$. For the preference centered at
$g+u$ with width $.45$, minimize

$$
-\log\sum_i w_i\mathcal N(g+u;m_i,V_i+.45^2).
$$

Both targets get the same seven-point grid and two refinements.
An alternative preference maximizes interval mass within $.45$ of the aim.
Both give the same target choices below. The trim search certifies only
the evaluated mesh.

| Budget | Fix | Posterior mean after drift | Target |
|---|---:|---:|---:|
| 2 | −3 | −2.70527 | −3 |
| 2 | +3 | −.38943 | −3 |
| 4 | −3 | −2.99045 | −3 |
| 4 | +3 | 1.96002 | +3 |

## 5. Numerical boundary

Check `trace.reductions.status` before reading each member. `EMPTY` marks
absent global support or an empty transition column. `INVALID` covers
malformed probabilities, nonfinite active data and improper covariance.
`CAPACITY` preserves the distinction between support and storage failure.
`NUMERIC` reports a failed computation, including lost finite log mass.
A failed suffix has no live weights and its log evidence is NaN.

Exact log zeros stay absent. Center surprise before adding prior odds and
compute pair proportions relative to the pair maximum. Otherwise equal,
extreme surprise can turn 80/20 odds into 50/50. Finite log weights remain
distinct from absence even if linear probabilities underflow. Rounded
costs may tie or reach zero. Check symmetry before averaging with the
transpose and admit only proper blocks, without a ridge. Accept a negative
log-determinant gap only within the cancellation scale
$32d\epsilon(1+|\log|V_i||+|\log|V_j||)$.

[Reduction checks](../../tests/test_history_reduction.py) include 100-dimensional
merges, 1,200 missing fixes and failures inside a batch.
[Replay checks](../../tests/test_history_replay.py) compare each prefix of a
correlated vector model with direct conditioning of the entire block Gaussian
for each path, including a forbidden transition and a missing observation.
