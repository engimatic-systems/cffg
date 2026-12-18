# D15a — Gaussian interval sites and moment-constrained energy

A future limit changes today's command when the two are correlated. A scalar
interval node can communicate that change by passing two numbers to the Gaussian
graph. The node itself keeps the whole distribution restricted to its interval.
A Gaussian with the same moments would assign probability to forbidden commands.

This is a mathematical contract and independent host reference. [D15](D15-bounded-actuator-planning.md)
integrates a closed box under a frozen Gaussian. Here the surrounding factors
can exchange information with the interval again after every update.

## The factor determines the units of the score

| Factor on $u$ | Potential $\phi$ | Normalization and interpretation |
|---|---|---|
| Feasibility | $\mathbf 1_{[l,h]}(u)$ | Dimensionless restriction. Its evidence is the surviving prior mass. |
| Range observation | $p(y=i\mid u)=\mathbf 1_{B_i}(u)$ for a partition | Normalized over the bin label, with disjoint endpoint conventions. A missing label sums over all bins and contributes one. A noisy sensor has its own conditional before this edge. |
| Box preference | $\mathbf 1_{[l,h]}(u)/(h-l)$ | Normalized density for finite $l<h$. Adds $\log(h-l)$ to the energy relative to feasibility. Keep this constant when comparing policies. |
| Weighted bins | $\sum_j w_j\mathbf 1_{B_j}(u)$ | For a preference require $\sum_j w_j |B_j|=1$ on disjoint bins. A likelihood requires normalization over possible readings at each $u$. Arbitrary nonnegative weights define an unnormalized potential. |

Replacing an indicator by a normalized box changes the evidence even if its
posterior is unchanged. A box preference here contributes an ordinary factor.
Interior P-substitution would require the corresponding GFE derivation.

## Remove the old site and integrate the restricted belief

Let $u=a^\top x$ select a coordinate of a vector, and write its site as
$t(u)=\exp(\eta u-\tau u^2/2)$. A multiplicative constant is arbitrary.
Remove the old site from the Gaussian belief in canonical form. For current
marginal $\mathcal N(m_q,v_q)$ the cavity $c=\mathcal N(m,v)$ has

$$
v^{-1}=v_q^{-1}-\tau,\qquad m/v=m_q/v_q-\eta.
$$

Equivalently remove $(a\eta,aa^\top\tau)$ before marginalizing. Use the
incoming cavity directly where available to avoid subtracting nearly equal
quantities. For $\sigma=\sqrt v$, $\alpha=(l-m)/\sigma$, $\beta=(h-m)/\sigma$,
standard normal density $f$ and CDF $\Phi$, define

$$
P=\Phi(\beta)-\Phi(\alpha),\quad
d=\frac{f(\alpha)-f(\beta)}P,\quad
r=\frac{\alpha f(\alpha)-\beta f(\beta)}P.
$$

The boundary terms at infinite endpoints vanish. Integrating $-f'(z)=zf(z)$
once and then against $z$ gives $E[z]=d$ and $E[z^2]=1+r$. For constant height
$w>0$ inside the interval, $Z=\int c\phi=wP$. The tilt $b=c\phi/Z$ has

$$
\hat m=m+\sigma d,\qquad
\hat v=v(1+r-d^2),\qquad
H(b)=\log(\sigma\sqrt{2\pi}P)+(1+r)/2 .
$$

The entropy follows by averaging $-\log c+\log P$ inside the box. The
minimum of $\mathrm{KL}(b\Vert q)$ over Gaussians matches both moments.
Dividing this projection by the cavity gives the **replacement** site

$$
\tau' =1/\hat v-1/v,\qquad \eta'=\hat m/\hat v-m/v .
$$

For a vector cavity with mean $\mu$ and covariance $S$, set $m=a^\top\mu$,
$v=a^\top S a$ and $K=Sa/v$. The conditional $p(x\mid u)$ stays fixed.
Total expectation and covariance therefore give

$$
\hat\mu=\mu+K(\hat m-m),\qquad
\hat S=S+KK^\top(\hat v-v).
$$

For two standard normals with correlation $-0.8$, a restriction of the second
to $[0,1]$ gives $\hat m_2=0.45986223$, $\hat m_1=-0.36788978$ and
$\hat S_{12}=-0.8\hat v_2$. A mean readout on the first edge must change.

For disjoint bins mix the component moments with probabilities $w_j P_j/Z$,
including between-bin variance. The entropy is the component average plus the
discrete mixing entropy. Symmetric unit-normal tails $|u|>1$ give variance
$1+f(1)/(1-\Phi(1))>1$, hence a negative precision site. Such rules require
signed-site storage, cavity and joint propriety checks, and a decision rule
for disconnected support. Their mean may itself be forbidden.

## Count the site and separator once

Let $g$ denote the unnormalized Gaussian part, $p_G=g/Z_G$, and
$q\propto g\prod_i t_i$. For a Gaussian tree, replacing each scalar separator
entropy with the corresponding factor entropy under moment consistency yields

$$
F=-\log Z_G+\mathrm{KL}(q\Vert p_G)
  +\sum_i\{H(q_i)-H(b_i)-E_{b_i}\log\phi_i\}.
$$

Here $q_i$ is the marginal on $u_i$. The vector conditional entropy cancels
because both beliefs use the same conditional. Variation subject to matching
$E[u]$ and $E[u^2]$ introduces linear and quadratic multipliers. Varying
the Gaussian region gives the site product above, and varying each local
belief gives $b_i\propto\phi_i q_i/t_i$. This yields the cavity update.

To evaluate on an existing graph, let $\widetilde Z_i=\int c_i t_i$.
At a fixed point the Gaussian cavity's log density is quadratic, so its
expectations under $b_i$ and $q_i$ agree. The brace equals
$\log(\widetilde Z_i/Z_i)-E_{q_i}\log t_i$. Combining the site terms gives

$$
F=-\log\int g\prod_i t_i+\sum_i\log(\widetilde Z_i/Z_i).
$$

Rescaling a site cancels between the two terms. One site gives exactly
$-\log Z_G-\log Z_1$. Adding another D15 box correction would charge the same
mass twice. For loopy graphs keep the node-local Bethe ledger and edge
overcounting corrections, replacing each Gaussian site node by its tilt term.
The Gaussian partition identity above assumes an exact Gaussian region.
Moment matching promises neither an evidence bound nor exact joint correlations.

## Decisions, convergence and failures

Read the first bounded coordinate's tilted mean under squared error loss
only after certification. For one convex interval it is feasible. Verify
support again on the applied command. Independent marginal samples do not
represent a joint policy.

| Condition | Required handling |
|---|---|
| Proper cavity, unrestricted support or missing observation | Neutral site, unchanged moments, zero evidence cost for unit height. Remove any stale observation site. |
| Reversed endpoints, NaN or invalid weight | Reject invalid input before mutation. A normalized zero-width box is undefined. |
| Exact zero mass | A singleton under a nonsingular Gaussian or disjoint hard bounds on the same coordinate prove infeasibility. Intersect known restrictions before projection. An underflowed CDF difference proves nothing. |
| Vacuous or improper cavity | A flat message and finite box give a uniform local shape with variance $(h-l)^2/12$, but no normalized cavity evidence. Allow transient startup, then report unresolved propriety if propagation cannot supply a proper cavity. Reject indefinite cavities. |
| Narrow interval or remote tail | Difference log CDFs on the nearer tail using reflected survival probabilities and log-difference arithmetic. Integrate in centered, scaled coordinates when variance cancellation dominates. Require positive resolved variance and finite log mass. Report loss of resolution if endpoints collapse in the requested dtype. |
| Signed or singular site | Check proper combined beliefs and required cavities. A rank-one site on a vector is normally singular. Reject nonfinite proposals, never repair a collapsed tilt by a fixed ridge. |
| Iteration | Recompute the undamped proposal on the returned state. Check exact support, moment matching, finite energy change and residual together. Report exhaustion separately from numerical divergence. |
| Adaptive neighbors | Refresh the [D13](D13-adaptive-nonlinear-gaussian.md) charts and recheck the same root. Report frozen-chart stationarity. A derivative through relinearization requires further terms. |

For the reference use the maximum componentwise $|T(s)-s|/(1+|s|)$ on site
coordinates, and $|\Delta F|/(1+|F|)$. Damping with retained fraction $d$
scales a step by $1-d$. In the D15 example the initial site residual exceeds
one while the step with the nearest representable double below one is below
$10^{-6}$. Backtrack or damp updates to maintain propriety, while always
testing the original equation.

## Independent executable checks

Run `uv run pytest tests/test_gaussian_interval_derivation.py`. The host
reference uses double-precision quadrature, with Gaussian solves and stored
sites in each tested dtype. It checks both forms of the ledger. The two-command
reference integrates the full box. A stationary unit Gaussian AR(1) chain
with $\rho=-0.5$ and twelve $[0,1]$ boxes uses forward and backward integration.
Propagating a centered coordinate insertion gives each cross-moment.
Orders 64 and 128 must agree to $256\epsilon_{64}$.

| Check | Predeclared budget on these well-scaled fixtures |
|---|---|
| Root and energy change | $64\epsilon$ relative to one plus magnitude, about $7.6\cdot10^{-6}$ in float32 and $1.4\cdot10^{-14}$ in float64. This allows rounding over the short dense solves. |
| Moment and ledger identities | $256\epsilon$ for composed solves, cancellation and quadrature. Check positive variance independently. |
| Mean and covariance | Absolute error below 1% of the box half-width or product of half-widths, retaining a dimensionless decision scale even at zero mean. |
| Pearson correlation | Absolute error below 0.01, independent of the size of the covariance entries. |
| Evidence | Below 0.01 nat per site, about 1% in geometric mean evidence ratio. |

| Float64 case | First mean by integration | First mean by EP | Max mean error | Max covariance error | Max Pearson error | Absolute cost error in nats |
|---|---:|---:|---:|---:|---:|---:|
| D15 | −0.31785829 | −0.31796144 | 0.000161 | 0.001094 | 0.007629 | 0.000353 |
| Twelve steps | 0.42698938 | 0.42698691 | 0.00000380 | 0.0000151 | 0.000207 | 0.0000353 |

A small residual certifies the projected equations even when the exact
correlation differs. The host stress case repeats three intervals 100 times,
including 40-standard-deviation tails and adjacent representable endpoints.
The native tests exercise 15, 50 and 500 scalar sites with per-member failure
masks. The scalar update work is linear in site count for a fixed vector size.

### Coupled execution

For a centered 15-coordinate Gaussian with unit variance and pairwise
correlation 0.6, the first bound is $[-1.5,1.5]$ and the others are $[-1,0.5]$.
Conditioning on the common Gaussian component gives an independent integral
over one standard normal. The feasible mode is zero.

| Quantity | Latent-component integral | EP root | Absolute error |
|---|---:|---:|---:|
| First decision mean | −0.1967491060 | −0.1967518405 | 0.0000027345 |
| Negative log mass (nats) | 5.1624353968 | 5.1624455570 | 0.0000101602 |

The executable comparison in `tests/test_coupled_intervals.py` requires agreement
with the EP reference within $10^{-8}$ in both orderings. The separate integral
comparison allows $2\times10^{-5}$. The connected 15-step and 50-step cases
also compare the ordinary node and separator ledger to a dense EP solve.
