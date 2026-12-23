[← Back to Derivations Index](README.md)

# D23 — Remembering several locations under the same current

| Field | Summary |
|---|---|
| Status | Standalone downstream JAX prototype cn-p78z |
| Scope | Mode-conditional Gaussian histories after an exact branch update |
| Objective | Forward KL bound on one compression. No general evidence direction. |
| Code | `experiments/noumenal/bank.py`, `experiments/noumenal/reversal.py`, `tests/test_noumenal_bank.py` |

## Why several Gaussians per mode?

[D12](D12-hybrid-separators.md) keeps position conditional on a discrete
state. Two routes can end in the same eastbound current. Their average
may place the boat on dry land. Give each live mode at least one slot and
let histories compete for the remaining slots under a *total* budget $K$.
An odd $K$ is valid. Slots are allocated by merge cost across eligible
pairs, without a permanent equal split.

## Derivation

Represent the joint as $\sum_i w_i [s=s_i] N(x;m_i,V_i)$. In a pair
with equal mode let $w=w_i+w_j$, $a=w_i/w$, $b=w_j/w$. Matching the
first two raw moments uniquely gives

$$m=a m_i+b m_j,\quad V=aV_i+bV_j+ab(m_i-m_j)(m_i-m_j)^T.$$

For either parent $k$, its forward KL to the replacement is half of

$$\log |V|-\log |V_k|-d+
\mathrm{tr}\{V^{-1}[V_k+(m_k-m)(m_k-m)^T]\}.$$

Weighting and summing the last trace yields $wd$, canceling the dimension
term. Preserve a latent label identifying which original component generated
a sample. In the reduced joint, keep that label's probability but give
both labels the matched Gaussian. Marginalizing the label cannot increase
KL by the log-sum inequality. Thus for this merge

$$0\le D(P\Vert P')\le B_{ij}=
\tfrac12(w\log|V|-w_i\log|V_i|-w_j\log|V_j|).$$

This is the criterion of [Runnalls (2007)](https://www.cs.kent.ac.uk/pubs/2007/2797/).
Choose the minimum eligible cost with deterministic index tie-breaking.
Within one reduction with no intervening inference, the weighted
log-determinants telescope over each merge tree. Moment matching is
associative in real arithmetic, so labeling all original leaves gives
the sum bound for that reduction. Across measurements, normalization
changes weights. Summing costs across ticks has no such proof.

## A later measurement can reverse the sign

Take equal masses at means $-3,+3$ with variance 1 and one shared mode.
Their replacement has mean 0 and variance 10. After adding variance 0.1
for a position fix, compare

$$\Delta(y)=\log \frac{[N(y;-3,1.1)+N(y;3,1.1)]/2}{N(y;0,10.1)}.$$

At 0 the merged model gives the higher density. At 3 it gives the lower
density. $\Delta=F_{\rm merged}-F_{\rm full}$ has both signs. The tests
also integrate the actual forward KL and compare to the local bound.
No global BFE bound, backward rule, or learning gradient follows.

## Transition, support and cost

For each fix after the first, apply $m'=F_u m+d_s(u)$ and
$v'=F_u^2v+Q_u$. Score the observation with variance $v'+R$.
Condition using scalar Gaussian multiplication, then branch to destination
mode $t$ with mass proportional to $w_i N(y;m',v'+R)T_{t,s_i}$.
This order uses the current that produced the movement. The reported
mode predicts the *next* movement. The first fix conditions the initial
position directly.

Work stays in log weights until local proportions and cost. Negative
infinity is exact absence. A missing reading should bypass conditioning.
An absent mixture, improper component, capacity below live mode count,
or nonfinite local cost fails validation. Finite precision may tie
tiny costs. The tolerance on negative log-determinant gaps measures
roundoff in that subtraction. There is no added covariance ridge.

The prototype recomputes all pairs after every merge. For $2K$ candidates
and dimension $d$, this costs $O(K^3 d^3)$ time and $O(K^2d^2)$ scratch
per update. The retained state occupies $O(Kd^2)$. Use
`uv run --frozen python -m experiments.noumenal.reversal /tmp/harbor`.
Time seven synchronized batches of 16 full tapes after compilation and
warmup. Compare with independent exhaustive NumPy enumeration through
12 readings. The forced tide sequence deliberately violates the model's
usual persistence. Agreement with the reference and distance from the
physical boat are different outcomes.
