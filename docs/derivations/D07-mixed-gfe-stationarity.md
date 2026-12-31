[← Back to Derivations Index](README.md)

# D07 — Mixed-GFE Outer Stationarity and Trust-Region Globalization

| Field | Summary |
| :--- | :--- |
| **Target Factor / Solver** | Global outer solver (`src/cffg/vm/outer.py`, `OuterTrustRegionStrategy`) for coupled graphs combining P-substituted GFE composites, discrete/Gaussian/EF belief propagation, and VMP parameter edges. |
| **Approximation / Exactness** | Exact first-order KKT equivalence ($R(y) = 0 \iff \nabla_b \mathcal{L} = 0,\; h(b) = 0$ on fixed support stratum $\Omega_S$) via gauge-reduced minimal coordinates and implicit local stationarity derivatives. |
| **Bound Direction** | Numerical step-acceptance merit $\phi(y) = \frac{1}{2}\|D^{-1}R(y)\|_2^2 \ge 0$ vanishes solely at stationary roots of the unchanged scientific ledger (`ledger.make_belief_energy`); stationary non-roots ($\nabla \phi = 0$ with $R \ne 0$) report `budget_exhausted` (`stationary_nonroot`), never `converged`. |
| **Code & Test Anchors** | `src/cffg/vm/outer.py`, `tests/test_outer_gfe_formalism.py`, `tests/test_outer_failures.py`, `test_packed_outer_residual_is_gauge_invariant_at_checked_fixed_points`, `test_two_composite_chain_matches_constrained_objective`, `test_one_update_corridor_is_globalized_without_changing_the_equations`, `test_inner_solution_uses_implicit_stationarity_derivative`, `test_matrix_free_trust_kernel_has_single_and_vmap_parity` |

## Plain-English Intuition

Inside a single P-substituted composite ([D01](D01-dynamics-curiosity.md), [D05](D05-hybrid-gfe-epistemics.md)), a local Newton solve finds the belief satisfying that factor's stationarity equation for fixed incoming messages. A full planning graph couples multiple GFE composites, cyclic BP factors, and VMP parameter edges across shared variables—and repeating damped Picard sweeps has no convergence guarantee on coupled graphs (for example, eight observation-GFE composites coupled through a learned corridor transition enter a persistent limit cycle under Picard iteration after a single Dirichlet count increment).

Two globalization strategies exist in variational inference literature:
- **Why Route A (CCCP double-loop majorization) fails on general GFE:** Convergent Bethe/Kikuchi double loops upper-bound concave interior-edge entropies $+H(b_e)$ by affine cross-entropies so each inner problem becomes convex. In the full LAIF objective, however, varying both state/parameter beliefs and facing/goal beliefs inside P-substituted factors introduces bilinear and multiaffine couplings ($r^\top C \tau$) whose node-local Hessian remains indefinite even after every edge entropy is bounded.
- **How Route B (gauge-reduced trust-region residual solve) succeeds without changing the objective:** Strip additive categorical message scales and structural zeros onto a dimensionless fixed-support chart $y \in \mathcal{Y}_S$, express one complete *undamped* mixed sweep $T$ as a nonlinear residual $R(y) = C(T(C^{-1}(y))) - y$, and minimize $\phi(y) = \frac{1}{2}\|D^{-1}R(y)\|_2^2$ via matrix-free Gauss–Newton / Steihaug-CG trust-region steps using implicit JVP/VJP differentiation through each composite's local stationarity linear system. By Theorem 1, $R(y) = 0$ is algebraically identical to first-order KKT stationarity of the unchanged free-energy ledger; $\phi(y)$ is strictly step-acceptance machinery and never enters free energies or policy scores.

## Formal Derivation & Update Rules

### D07.1 Constrained Objective, Gauge-Reduced Chart, and Outer Residual

**Constrained Ledger and KKT Lagrangian.** Let $\mathcal{V}$ index all node-local beliefs and $\mathcal{E}$ all interior edge beliefs in the unchanged ledger (`ledger.make_belief_energy`):

$$F(b) = \sum_{a \in \mathcal{V}} F_a(b_a) + \sum_{e \in \mathcal{E}} H_e(b_e)$$

Removing structural zeros and forbidden hard-factor states from the domain while writing remaining simplex inequalities as $b_i \ge 0$, let $h(b) = 0$ collect an independent basis of normalization, node-to-edge marginal/moment consistency, P-substitution, mean-field, parameter-tying, conditioned-data, and exact BP-island boundary constraints:

$$\mathcal{L}(b, \lambda, \nu) = F(b) + \lambda^\top h(b) - \nu^\top b, \qquad h(b) = 0,\quad b \ge 0,\quad \nu \ge 0,\quad \nu_i b_i = 0$$

**Fixed-Support Dimensionless Chart $\mathcal{Y}_S$.** Fix a support stratum $\Omega_S$ on which allowed categorical beliefs are strictly positive, normalizers and entropies are finite, and aggregate continuous beliefs are proper:
1. *Categorical log-messages $m$* on support $S_m$ with deterministic reference $r_m \in S_m$ pack dimensionless log-ratios (unsupported entries are omitted, never floored):
   $$c_m(m) = \big(m_i - m_{r_m}\big)_{i \in S_m \setminus \{r_m\}}, \qquad c_m(m + \kappa\mathbf{1}) = c_m(m)$$
2. *Gaussian and minimal EF messages* pack information vectors plus independent symmetric precision entries (whitened by the proper initial edge belief; only aggregate edge precisions—not individual cavities—must be $\succ 0$) and interior minimal EF natural coordinates (scaled by the Fisher metric at a fixed proper reference belief). Dynamic parameter, shared-goal ([D06c](D06c-learned-goal-mu1.md)), and fixed-particle $\mu_3$ ([D06b](D06b-functional-mu3.md)) coordinates enter $y$; immutable model blobs do not.

Let $C$ pack these reduced coordinates and $C^{-1}$ unpack canonical gauge representatives.

**Undamped Outer Map $T$ and Residual $R(y)$.** For fixed parameters, particle draws, support $\Omega_S$, and hard-constraint phase, one evaluation of $T$ performs (with **zero damping**): (1) local P-substituted stationarity solves, (2) remaining iterative factor/parameter updates, (3) exact two-pass sweeps on acyclic BP forests (eliminated from $y$ when conditionally unique) and one colored sweep on cyclic BP islands (retained in $y$), and (4) canonical gauge projection:

$$R(y) := C\!\Big(T\big(C^{-1}(y)\big)\Big) - y$$

### D07.2 Zero-Set Equivalence (Theorem 1)

**Assumptions:**
1. *Fixed relative interior:* $\Omega_S$ is locally constant, supported categorical beliefs are strictly positive, no positive prediction faces an exact-zero likelihood/goal, and normalizers are finite.
2. *Proper $C^2$ continuous families:* Aggregate Gaussian precisions are $\succ 0$ and aggregate minimal EF parameters lie in $\mathrm{int}\,\mathrm{dom}(A)$ with $C^2$ log-partitions.
3. *Constraint regularity:* $h(b) = 0$ satisfies LICQ modulo normalization and multiplier gauges, and $(F, h)$ are $C^2$ on $\mathcal{Y}_S$.
4. *Complete local block equations:* Each local update in $T$ is bi-directionally equivalent to block KKT stationarity with a unique smooth branch—for fixed-channel Part II and [D01](D01-dynamics-curiosity.md) discrete composites, guaranteed by the strictly positive simplex-tangent Hessian $\mathrm{diag}(1/q) + P^\top \mathrm{diag}(1/(Pq)) P$.
5. *Faithful scheduling:* $T$ updates every non-eliminated block and reconstructs eliminated acyclic BP forests by exact two-pass propagation.
6. *Determinism and converged inner status:* Particles, data, and hard constraints are fixed, and every inner local solver reports `converged`.

**Theorem 1 (Fixed Point $\iff$ First-Order KKT Stationarity on $\Omega_S$).** *Under Assumptions 1–6, $R(y) = 0$ if and only if the beliefs reconstructed from $C^{-1}(y)$ and their cavity-message multipliers satisfy $\nabla_b \mathcal{L} = 0$ and $h(b) = 0$ relative to $\Omega_S$.*

*Proof.* Because $C$ is a bijection on message gauge classes, $R(y) = 0$ iff $T(m)$ equals $m$ up to additive categorical constants. By Assumption 5, every non-eliminated block is a fixed point of its local rule and every forest edge holds its exact conditional BP solution. By Assumption 4, these fixed-point equations are equivalent in both directions to $\nabla_b \mathcal{L} = 0$ and marginal/moment consistency $h(b) = 0$, with cavity messages acting as the independent Lagrange multipliers. Conversely, KKT stationarity implies every local relation, and conditional branch uniqueness returns the identical gauge class under $T$, giving $R(y) = 0$. $\square$

*(Boundary & second-order notes:* When an optimizer-selected inequality $b_i = 0$ activates, full KKT additionally checks dual complementarity $\nu_i \ge 0$ and restarts on the new exact support chart without probability floors. Theorem 1 is first-order: with constraint-Jacobian nullspace basis $Z$, $Z^\top \nabla^2_{bb}\mathcal{L}\, Z \succ 0$ certifies a strict local minimum, while any negative eigenvalue rules one out.)

### D07.3 Why Route A (CCCP Double-Loop Majorization) Does Not Close

In an ordinary Kikuchi objective $F_K = \sum_a (E_a(b_a) - H(b_a)) - \sum_e c_e H(b_e)$ with linear energies $E_a$, concave $+|c_e|H(b_e)$ terms admit the tight affine cross-entropy bound $H(b) \le -\sum_i b_i \log b_i^{\mathrm{old}}$, and fixed-channel/fixed-goal discrete GFE ($-H(\pi) - H(P\pi)$) is convex. However, when both state/parameter beliefs $\pi(a) = q(z)q(\theta)$ and facing/goal beliefs $\tau(b) = q(w)q(\phi)$ vary simultaneously with $r = P\pi$ and $C(x, b) = -\log\tilde{p}(x \mid b)$, the local GFE block contains:

$$G(\pi, \tau) = -H(\pi) - H(\tau) - I_\pi(a; x) + r^\top C \tau$$

The coupling $r^\top C \tau$ is bilinear in $(r, \tau)$ and multiaffine in mean-field factors. Even for a binary deterministic sensor ($x = a$) facing a symmetric channel matching $x = b$ with probability $1 - \epsilon$ at $\pi = \tau = (\frac{1}{2}, \frac{1}{2})$, the scalar simplex Hessian is

$$\nabla^2 G = \begin{pmatrix} 8 & \Delta_C \\ \Delta_C & 4 \end{pmatrix}, \qquad \Delta_C = 2\log\frac{\epsilon}{1 - \epsilon}$$

which is indefinite whenever $\Delta_C^2 > 32$ (e.g., $\epsilon = 0.01$). Furthermore, freezing $r_{\mathrm{old}}$ in $-H(r)$ goes in the wrong bound direction because $\sum r\log r - \sum r\log r_{\mathrm{old}} = \mathrm{KL}(r \parallel r_{\mathrm{old}}) \ge 0$ is a *lower* bound on $-H(r)$, not an upper majorizer.

### D07.4 Route B: Matrix-Free Trust-Region Solve and Implicit Derivatives

**Frozen Block Scaling and Merit.** At the initial point $y_0$, freeze a positive diagonal block scale $D = \mathrm{diag}(d_j)$ across natural coordinate blocks $j$ (with unit $u_j$ in the dimensionless chart):

$$d_j = \max\!\Big(\mathrm{rms}\big(R_j(y_0)\big),\; \sqrt{\epsilon_{\mathrm{dtype}}}\, u_j\Big), \qquad f(y) = D^{-1} R(y), \qquad \phi(y) = \frac{1}{2}\|f(y)\|_2^2$$

For adaptive Gaussian charts, use $D=I$ after whitening throughout discovery,
trust steps and certification. To see why the residual magnitude matters,
let a narrow site require a displacement $M$ and induce another residual
with slope $a$. Weighting the first equation by $1/M$ makes the linearized
merit $\tfrac12[(1-s/M)^2+a^2s^2]$. Its largest decrease along $s$ is
$1/[2(1+a^2 M^2)]$, below the relative prediction floor when
$1+a^2 M^2>1/\epsilon$. Unit weights preserve the relative decrease
$1/(1+a^2)$ in the same model. Neither choice alters the root equations.

Freezing $D$ keeps $\phi(y)$ invariant across steps. At iteration $k$, solve the matrix-free Gauss–Newton trust-region subproblem via truncated Steihaug CG (requiring only JVP $J_k v$ and VJP $J_k^\top v$, never dense global Jacobians, and guaranteeing uniform Cauchy decrease):

$$\min_s \frac{1}{2}\|f_k + J_k s\|_2^2 \quad \text{subject to} \quad \|S_k s\|_2 \le \Delta_k \qquad \Big(\text{normal form: } (J_k^\top J_k + \lambda S_k^\top S_k)s = -J_k^\top f_k\Big)$$

**Gradient stopping under reservation.** If $n$ is the number of active coordinates,
the numerical stationarity test uses $\epsilon_{\mathrm{dtype}}\max(1,n)\max(1,\|f_k\|_2)$
as its gradient floor. Appending zero coordinates to $f_k$ and zero directions to
the step leaves the active objective and gradient unchanged. The compiled phase
hands off at this same floor. The host separately certifies the undamped root.

**Anderson rank under reservation.** For $h$ occupied history points,
the least-squares matrix $M=D^{-1}\Delta R$ has $n$ active chart rows
and $h-1$ difference columns. Both controllers retain singular directions
with $\sigma_i>\epsilon_{\mathrm{dtype}}\max(n,h-1)\sigma_1$.
Appending zero rows or unused columns preserves the nonzero singular values.
It cannot justify raising the cutoff. The host solves on the active prefix.
The compiled solver keeps fixed storage and counts dimensions per member.
A trust trial still needs the same radius, predicted decrease and actual
reduction checks. A shadow point can exit directly only with the full
independent root certificate.

The [binary regression](../../tests/test_mixed_controller.py) reaches this
boundary with ordinary message updates. For a symmetric sensor of accuracy
$3/4$ with uniform preferences, write the input log odds as $x$ and the
predicted log odds as $H(x)$. By symmetry the backward log odds are
$-H(x)/2$, giving $H(x)=\operatorname{logit}(1/4+\sigma(x-H(x)/2)/2)$
with logistic function $\sigma$. Choose $x\approx4.73798403$ such that
$4H(x/2)=3H(x)$. Starting from input $4x$ and prediction
$6H(x)-2H(2x)-H(4x)$, two half steps yield input $x$ and prediction
$3H(x)/2$. The next three shadow points have input coordinates $x,x/2,0$
and the same prediction residual $-H(x)/2$. Thus their two residual
differences coincide. Perturbing the initial prediction by $-68\epsilon$
and preserving the backward ratio places the second singular value between
the live threshold and the one obtained by counting 256 storage slots.
To prepare these messages, the test first runs an identity channel.
With incoming log odds $d$ and target log odds $c$, its prediction and
backward message are $(d+c)/2$ and $(c-d)/2$, respectively.

**Implicit Local Differentiation and Oscillation Bound.** Inner Corollary 1 / [D01](D01-dynamics-curiosity.md) Newton loops (`rules._gfe_solve_result`) are never differentiated by unrolling iterations: iterations stop before attaching a custom implicit JVP solve on the gauge-reduced local stationarity system (transposed by JAX for VJP, with supported incoming logits normalized prior to workspace guards so gauge shifts cannot perturb derivatives). For a strictly positive column-stochastic sensor $A$ ($z = \mathrm{softmax}$, $q = A z$), differentiating the logit stationarity system gives $I + M$ modulo constants with $M_{ij} = \sum_o A_{oi} A_{oj} z_j / q_o$. Since each row of $M$ sums to $1$ and dominates $\beta z^\top$ where $\beta = \min_o \min_i A_{oi}/\max_i A_{oi} > 0$, $M$ contracts oscillation by $(1 - \beta)$, bounding $\|(I + M)^{-1}\|$ on centered $k$-state coordinates by $k/\beta$ (while normalized sum-product rows contribute at most $2$ in $\ell_\infty$ per input role).

**Theorem 2 (Globalization and Termination Contract).** *On a compact sublevel set inside $\mathcal{Y}_S$ where $J_f$ is bounded and Lipschitz and subproblem steps achieve Cauchy decrease, trust-region iteration drives $\|\nabla \phi(y_k)\|_2 \to 0$ (achieving fast local Gauss–Newton convergence near full-rank roots $R = 0$).*

Because $\nabla \phi = J_f^\top f = 0$ admits non-roots $f \in \ker(J_f^\top) \setminus \{0\}$, termination enforces strict status separation:
- **`converged`:** Componentwise dtype-scaled $R(y) \approx 0$, finite $\phi$ and $\|\nabla \phi\|_2$, all inner local statuses `converged`, support/propriety intact, and finite stationary `ledger.make_belief_energy`.
- **`budget_exhausted`:** Non-zero stationary merit (`stationary_nonroot`), trust-radius collapse to the dtype floor, or Krylov/step budget exhaustion.
- **`diverged` / `infeasible`:** Any non-finite residual, derivative (`nonfinite_evaluation`), belief, or FE term reports `diverged`; empty structural support reports `infeasible`. Relative rank cutoffs scale as $\epsilon_{\mathrm{dtype}} \max(m, n)\,\|J\|$ with zero literal ridges.

## Scope & Executable Anchors

Before freezing a chart, a structural support change spends a categorical
restart. On a stable face a Gaussian edge can still have an improper
reference while forward information travels from a distant prior. Discovery
allows a separate propagation per directed Gaussian slot, including the
forest reconstructed for each map. This suffices for a simple path and
bounds work on loops. It never certifies a root. These calls count in
`outer_map_evaluations`, outside the fixed-chart trust iterations. Exhaustion
without a finite ledger reports divergence. Adaptive sites keep their
separate, budgeted startup.

- **Runtime Execution Details (`src/cffg/vm/outer.py`):** `Engine.run` selects `OuterTrustRegionStrategy` automatically on GFE graphs (rejecting `damp != 0` unless `outer_solver="picard"` is requested explicitly). Non-$\mu_3$ plans may run up to $128$ half-damped Picard warm-start steps (at most half the caller's budget), accepting a candidate *only* if it passes the full undamped residual, derivative-finiteness, and ledger certificate. Fixed-particle $\mu_3$ moments alternate as exact outer blocks between trust solves; multiple hard-$\delta$ constraints freeze sequentially; safeguarded Anderson/Picard shadow candidates enter solely under Cauchy/actual-reduction checks; and compiled Steihaug/JVP/VJP kernels batch cleanly under `vmap` keyed by `(support, dtype, chart_metric, phase)`.
- **Executable Tests (`tests/test_outer_gfe_formalism.py`, `tests/test_outer_failures.py`):**
  - `test_packed_outer_residual_is_gauge_invariant_at_checked_fixed_points` verifies gauge invariance and $R = 0$ at analytical T-maze and [D01](D01-dynamics-curiosity.md) roots.
  - `test_two_composite_chain_matches_constrained_objective` checks Theorem 1 KKT parity and projected-Hessian classification against direct constrained optimization.
  - `test_one_update_corridor_is_globalized_without_changing_the_equations` certifies trust-region convergence on the 8-step corridor where Picard cycles.
  - `test_inner_solution_uses_implicit_stationarity_derivative` and `test_matrix_free_trust_kernel_has_single_and_vmap_parity` verify implicit JVP/VJP accuracy, sparse-prior derivative certificates, undefined-derivative rejection in `float32`/`float64`, and single/`vmap` parity.
- **References:** LAIF Part II (§4.4–4.5, App. B); Heskes & Zoeter (2003); Yedidia, Freeman & Weiss (2005); Heskes, Albers & Kappen (2012); Moré (1977); Steihaug (1983); Conn, Gould & Toint (*Trust Region Methods*).
