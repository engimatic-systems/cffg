[← Back to Derivations Index](README.md)

# D20. Affine Gaussian conditionals with separate parent edges

### Eliminating each incoming cavity

Write the model as $H x=b+e$, with $H=[I,-A_1,\ldots,-A_m]$ and
$e\sim N(0,R)$. The incoming information message on role $i$ has precision
$L_i$ and natural vector $a_i$. To send to role $i$, sum the contributions
of all *other* roles in the output space. With proper incoming messages
these are $h_j=H_j L_j^{-1}a_j$ and $C_j=H_j L_j^{-1}H_j^T$. Let
$d_i=b-\sum_{j\ne i}h_j$ and $S_i=R+\sum_{j\ne i}C_j$. Integration
gives the outgoing precision $H_i^T S_i^{-1} H_i$ and natural vector
$H_i^T S_i^{-1}d_i$. An observed child contributes its value and zero
covariance. A missing child contributes no likelihood to any parent. The
child's cavity prediction still uses every parent. Exclusive prefix and
suffix sums avoid subtracting a strong recipient from its own aggregate.

A vacuous Gaussian remains flat along its unobserved directions. Diagonalize
each incoming precision in scale-balanced coordinates. Its positive axes
still give $h_j,C_j$. Stack the images of the remaining null axes into
$B$, normalizing their columns and retaining their scales in the determinant.
With $S=LL^T$, whiten by $L^{-1}$. Define $P$ as the orthogonal projector
onto the range of $L^{-1}B$. The residual precision becomes
$W=L^{-T}(I-P)L^{-1}$. An incoming flat axis with a linear natural
parameter $g$ requires a common tilt $t$ satisfying $B^Tt=g$. Incompatible
tilts have no finite convolution. Completing the noise square gives the
outgoing residual natural vector $W(d_i+S_i t)-t$. Pull it back with
$H_i^T$. When a parent has no information, only directions its transform
can move freely lose precision. For instance a flat parent controlling the
first sensor coordinate leaves an independent second coordinate informative.

### Node energy

For the ledger, include all roles in $h,S,B,W,t$ and set
$v=W(b-\sum h_j+St)-t$. Let $p$ be the dimension of the child and $N$ the
number of integrated continuous coordinates, omitting a clamped child.
Write $J$ for the joint precision of the tilted local belief. Differentiating
the Gaussian normalizer in $b$ gives the innovation mean $-Rv$ and
covariance $R-RWR$. Combining $-H(q)$ with the expected negative log
conditional therefore gives

$$
F_a=\tfrac12[(p-N)(1+\log 2\pi)+\log|R|+\log|J|
             -\operatorname{tr}(RW)+v^T Rv].
$$

The determinant lemma eliminates the proper incoming axes, and a Schur
complement eliminates the free ones. In their eigen-coordinates
$|R|\,|J|$ equals the product of the positive incoming eigenvalues times
$|S|\,|B^T S^{-1} B|$, with the squared coordinate-change determinant
restored when returning to the physical units. For proper inputs the
last determinant is one. On a singular face its factors are the nonzero
eigenvalues of $L^{-1}BB^T L^{-T}$. If their number is smaller than the
number of free incoming coordinates, the combined belief is improper and
the node energy is infinite. Numerically, QR compresses the null-direction
equations and their tilts together as each parent enters the sum. An SVD of
the whitened design determines rank using a dtype-relative tolerance on
singular values before they are squared. This preserves resolvable,
nearly parallel directions in float32. A roundoff bound on each
matrix-vector product identifies null axes annihilated by their transform.
All solves and compressed designs use output-size matrices.
For $m$ equal-width, $d$-dimensional parents, the local computation uses
$O(m d^3)$ arithmetic and $O(m d^2)$ storage. The standard edge entropy
corrections give $-\log Z$ on linear Gaussian trees.

### Independent selector effects

A factored hybrid declares a private Gaussian effect $u_j$ for each selector
$s_j$, with $p(u_j\mid s_j=k)=N(m_{jk},V_{jk})$. The child conditional is
$N(y;b+\sum_i A_i x_i+\sum_j D_j u_j,R)$. The shared continuous transforms
are fixed. Applying D3 locally to each effect uses the incoming selector
weights $w_{jk}$ to send the Gaussian with moments

$$
\bar m_j=\sum_k w_{jk}m_{jk},\qquad
\bar V_j=\sum_k w_{jk}[V_{jk}+(m_{jk}-\bar m_j)(m_{jk}-\bar m_j)^T].
$$

After this projection the affine update above supplies all forward and
backward continuous messages, including a cavity likelihood $l_j(u)$ for
each effect. The outgoing selector message at label $k$ is
$\int N(u;m_{jk},V_{jk})\,l_j(u)\,du$. It uses D3's Gaussian evidence and
keeps every exact-zero incoming selector weight excluded from its belief.
For a proper Gaussian cavity with moments $(a,C)$ the score is proportional
to $N(a;m_{jk},C+V_{jk})$. D3 also handles neutral cavities.

The energy of the represented source factor is the central affine node
term plus one D3 mixture node term and the internal Gaussian edge entropy
for each effect. In each mixture node the tilted selector responsibilities
are proportional to $w_{jk}$ times the outgoing selector score. The local
energy is $\sum_k q_k[\log q_k+
\mathrm{KL}(q(u\mid k)\Vert N(m_{jk},V_{jk}))]$. Original graph edges
keep the usual entropy corrections. In plain English, each selector can shift
and broaden the child distribution. Conditioning one selector integrates
the other effects through their Gaussian summaries. The messages and ledger
implement that specified projection. Exact enumeration of the physical
mixture can give a different energy and different marginals. At fixed $d$,
the component work and stored component parameters grow as $\sum_j K_j$.
The respective matrix costs are $O(d^3)$ and $O(d^2)$ per component.

The executable authorities in `tests/test_multiparent_gaussian.py` cover a
two-layer block posterior, rotated message algebra through a free direction,
an improper unanchored cycle, exact selector zeros, the projected and physical
mixture scores, 16 vector parents and 16 selectors. The rank regressions cover
nearly parallel free directions in float32 and a transform that annihilates
a null axis in float64.
