[← Back to Derivations Index](README.md)

# D19. Conditional categorical factors with several parents

### Ordinal causes

Let $Y=\max(L,Z_1,\ldots,Z_m)$. The leak $L$ and all causes are
conditionally independent given the parent states. The leak has a fixed
ordinal distribution, and each column of $T_j(k,x_j)$ gives the mass of
$Z_j=k$ at one parent state. Binary levels give Noisy-OR. Each parent gets
its own graph edge and its own block of columns.

Two independent ordinal masses $p,g$ combine as
$(p*g)_k=p_k G_k+g_k P_{k-1}$, where capital letters denote cumulative
distributions and $P_{-1}=0$. The first event assigns ties to $p$.
Contract each $T_j$ with its incoming parent message, then accumulate these
maxima, starting with the leak. The resulting distribution is the outgoing
child message. To send a likelihood $h$ backward through a maximum,
integrating the other argument with mass $p$, use
$H_k=h_k P_k+\sum_{i>k}h_i p_i$. A single reverse traversal uses the
stored prefix distributions and this identity to compute every parent
message through $T_j^T$. The implementation performs additions of masses
in log space and treats impossible events as exact zeros. It never divides
by a cumulative probability.

In plain English, keep the distribution of the largest effect seen so far.
In reverse, a candidate cause can either determine the maximum or be
overtaken by a larger effect. No combination of parent states needs its own
row. The work for child cardinality $C$ and parent cardinalities $K_j$ is
$O(C\sum_j K_j)$.

### Additive categorical logits

Write the physical conditional as a softmax over $y$ with logits
$b(y)+\sum_j W_j(y,x_j)$. Set $a_j=1/m$ and define
$h_j(y,x_j)=a_j\log\operatorname{softmax}_y(b + W_j/a_j)$.
Hölder's inequality applied to the normalizer gives
$\sum_y\prod_j u_j(y)^{a_j}\leq\prod_j(\sum_y u_j(y))^{a_j}$, with
$u_j=\exp(b+W_j/a_j)$. Consequently the potential
$\tilde f(y,x)=\exp(\sum_j h_j(y,x_j))$ is pointwise no greater than
the physical conditional. It can be subnormalized. Renormalizing it per
parent tuple would invalidate the evidence bound.

Each parent sends a sum over its own states into each child label. Adding
these log messages gives the outgoing child log likelihood. For the message
to one parent, combine the other parents' summaries and the child's cavity,
then sum over the child. Prefix and suffix sums make this linear in the
total number of table entries. In plain English, this calculation reserves
a share of the softmax normalizer for every parent. The approximation is
exact when the normalized component columns agree. Differing columns can
produce appreciable errors in both the evidence and the marginals.

### Node energy and scope

For either executable potential $f$, the local belief satisfies
$q_a=f\prod_i d_i/Z_a$ for incoming messages $d_i$. Hence its Bethe node
term is $F_a=\sum_i E_{q_i}\log d_i-\log Z_a$. The node uses the
marginals from the forward and reverse contractions and the shared ledger
retains the usual edge-entropy corrections. On a tree, Noisy-MAX recovers
$-\log Z$ exactly. With the additive potential, multiplying the pointwise
bounds and summing all assignments gives $\tilde Z\le Z$ and hence
$-\log\tilde Z\ge -\log Z$. A loopy Bethe stationary point has no
corresponding global inequality. Independent enumeration on trees and
two children sharing parents is in `tests/test_multiparent_discrete.py`.
