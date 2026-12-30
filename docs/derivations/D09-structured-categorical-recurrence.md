[← Back to Derivations Index](README.md)

# D09 — Structured Categorical Chain Smoothing for Recurrent Transitions

| Field | Summary |
| :--- | :--- |
| **Target Factor / Solver** | Time-local hybrid sum-product `recurrence_link` factors (`src/cffg/kernels/recurrence.py`, `src/cffg/models/rslds.py`) maintaining structured joint regime-path beliefs $q_Z(z_{0:N})$. |
| **Approximation / Exactness** | Exact forward-backward categorical chain smoothing and exact consecutive-regime pair marginals $\rho_t(i, j) = q_Z(z_t = i, z_{t+1} = j)$ for the Jaakkola–Jordan bounded transition potentials $\ell_t(i, j)$ on acyclic recurrence chains (exact HMM smoothing when drives $x_t$ are fixed). |
| **Bound Direction** | **Conservative upper bound** on the exact-transition structured variational free energy ($F_Z^{\mathrm{JJ}}[q_Z] \ge F_Z^{\mathrm{exact}}[q_Z]$ and $\min_{q_Z} F_Z^{\mathrm{JJ}} = -\log Z_{\mathrm{JJ}} \ge \min_{q_Z} F_Z^{\mathrm{exact}}$ at held $q_G$). |
| **Code & Test Anchors** | `src/cffg/kernels/recurrence.py`, `src/cffg/models/rslds.py`, `tests/test_structured_recurrence.py`, `tests/test_structured_recurrence_rule.py`, `tests/test_structured_recurrence_learning.py`, `tests/test_structured_recurrence_engine.py` |

## Plain-English Intuition

Mean-field recurrence VMP ([D08](D08-polya-gamma-recurrence.md)) factorizes consecutive discrete regimes into independent singletons $q(z_t)q(z_{t+1})$. While inexpensive, that independence discards temporal transition correlations—causing consecutive-state responsibilities to diverge materially from true HMM chain smoothing and degrading rSLDS transition learning.

Retaining one structured variational distribution $q_Z(z_{0:N})$ over the entire discrete regime trajectory repairs this completely without introducing a monolithic chain super-factor:
1. For held Gaussian drive moments $(m_t, S_t)$, each `recurrence_link` factor forms its $K \times K$ Jaakkola–Jordan bounded log-transition table $\ell_t(i, j)$ ([D08](D08-polya-gamma-recurrence.md)), exchanges ordinary log-space sum-product messages along the categorical edges, and stores its own joint pair belief $\rho_t(i, j)$.
2. On any acyclic categorical recurrence chain, those factor-local pair beliefs automatically equal the globally consistent pair marginals of $q_Z(z_{0:N})$, and drive both the continuous Gaussian feedback message $(\eta_{xt}, \Lambda_{xt})$ and between-trial PG weight updates directly—with zero singleton-product $\gamma_t \otimes \gamma_{t+1}$ fallbacks.
3. By the junction-tree entropy identity, pair regions carry counting number $+1$ and shared interior singleton separators carry counting number $-1$, which CFFG's standard node-plus-interior-edge Bethe ledger realizes automatically.

## Formal Derivation & Update Rules

### D09.1 Structured Variational Family and Bounded Pair Potential

For categorical regime path $z_{0:N}$ where transition $t \in \{0, \dots, N-1\}$ connects $z_t = i$ to $z_{t+1} = j$ under Gaussian drive $x_t$ with marginal moments $q_G(x_t) \sim (m_t, S_t)$ and installed point parameters $\hat{\theta}_{il} = [R_{il}; r_{il}]$, impose the structured variational family:

$$q(z_{0:N}, X, \omega, \theta) = q_Z(z_{0:N})\, q_G(X)\,\prod_{t,i,l} q(\omega_{til})\,\prod_{i,l}\delta(\theta_{il} - \hat{\theta}_{il})$$

With $\mu_{til} = R_{il}^\top m_t + r_{il}$, $c_{til}^2 = \mu_{til}^2 + R_{il}^\top S_t R_{il}$, $\bar{\omega}_{til} = \frac{\tanh(c_{til}/2)}{2 c_{til}}$ ($\frac{1}{4}$ at $0$), and JJ stick scores $s_{til}^\pm = \pm\frac{1}{2}\mu_{til} - \log(2\cosh(c_{til}/2))$ from [D08](D08-polya-gamma-recurrence.md) (or binary-tree gate sums over $P(j)$), the bounded log-pair potential satisfies:

$$\ell_t(i, j) = \sum_{l=0}^{K-2} \Big[b_{jl} s_{til}^- + a_{jl}\big(s_{til}^+ - s_{til}^-\big)\Big] \le \mathbb{E}_{q_G}\big[\log p(z_{t+1} = j \mid z_t = i, x_t)\big]$$

Collecting unary log-potentials and emission evidence on $z_t$ into $u_t(i)$, write $\gamma_t(i) = q_Z(z_t = i)$ and $\rho_t(i, j) = q_Z(z_t = i, z_{t+1} = j)$. Pointwise lower-boundedness of $\ell_t$ implies a conservative upper bound on the categorical variational objective at held $q_G$:

$$F_Z^{\mathrm{JJ}}[q_Z] = -H[q_Z] - \sum_{t=0}^{N-1}\sum_{i,j} \rho_t(i, j)\,\ell_t(i, j) - \sum_{t=0}^N \sum_i \gamma_t(i)\,u_t(i) \ge F_Z^{\mathrm{exact}}[q_Z], \qquad \min_{q_Z} F_Z^{\mathrm{JJ}} \ge \min_{q_Z} F_Z^{\mathrm{exact}}$$

### D09.2 Forward-Backward Recursions and Time-Local Factor Rules

Stationarity of $F_Z^{\mathrm{JJ}}[q_Z]$ over the path simplex yields $q_Z^*(z_{0:N}) = \exp\!\big(\sum_{t=0}^N u_t(z_t) + \sum_{t=0}^{N-1}\ell_t(z_t, z_{t+1}) - \log Z_{\mathrm{JJ}}\big)$, whose singletons and pairs are given by log-space forward-backward messages (up to additive gauge):

$$a_0(i) = u_0(i), \qquad a_{t+1}(j) = u_{t+1}(j) + \mathrm{logsumexp}_i\big[a_t(i) + \ell_t(i, j)\big]$$

$$b_N(j) = 0, \qquad b_t(i) = \mathrm{logsumexp}_j\big[\ell_t(i, j) + u_{t+1}(j) + b_{t+1}(j)\big]$$

$$\gamma_t(i) \propto \exp\big(a_t(i) + b_t(i)\big), \qquad \rho_t(i, j) \propto \exp\big(a_t(i) + \ell_t(i, j) + u_{t+1}(j) + b_{t+1}(j)\big)$$

satisfying exact marginal consistency $\sum_j \rho_t(i, j) = \gamma_t(i)$ and $\sum_i \rho_t(i, j) = \gamma_{t+1}(j)$.

**Equivalence with Time-Local `recurrence_link` Rules.** Given incoming categorical cavity log-messages $\lambda_L(i)$ on `in` and $\lambda_R(j)$ on `out`, each `recurrence_link` factor sends hybrid sum-product categorical messages and owns its local pair belief:

$$\log m_{\to\mathrm{out}}(j) = \mathrm{logsumexp}_i\big[\lambda_L(i) + \ell_t(i, j)\big], \qquad \log m_{\to\mathrm{in}}(i) = \mathrm{logsumexp}_j\big[\ell_t(i, j) + \lambda_R(j)\big]$$

$$\rho_t(i, j) = \frac{\exp\big(\lambda_L(i) + \ell_t(i, j) + \lambda_R(j)\big)}{\sum_{i',j'}\exp\big(\lambda_L(i') + \ell_t(i', j') + \lambda_R(j')\big)}$$

- On an **acyclic** categorical recurrence component (certified at compile time), the fixed point of these local rules coincides identically with $(a_t, b_t)$ and global pair marginals $\rho_t$ (allowing optional scheduler fusion into one $O(T K^2)$ forward-backward sweep without altering factor ownership). On cyclic categorical graphs, the same rules define standard Bethe pseudomarginals.
- When drives are fixed/observed ($S_t = 0 \implies c_{til} = |\mu_{til}|$), $\ell_t(i, j) = \log p(j \mid i, x_t)$ is tight and these equations reduce to exact HMM chain smoothing.

### D09.3 Pair-Driven Gaussian Messages and Coefficient Learning

Both continuous feedback messages and between-trial PG weight statistics read the joint pair $\rho_t(i, j)$ exclusively—never a reconstructed product $\gamma_t(i)\gamma_{t+1}(j)$:

$$E_{til} = \sum_{j \ge l} \rho_t(i, j), \qquad K_{til} = \rho_t(i, l) - \frac{1}{2}E_{til}$$

$$\Lambda_{xt} = \sum_{i=0}^{K-1}\sum_{l=0}^{K-2} E_{til}\bar{\omega}_{til}\, R_{il} R_{il}^\top, \qquad \eta_{xt} = \sum_{i=0}^{K-1}\sum_{l=0}^{K-2}\big(K_{til} - E_{til}\bar{\omega}_{til} r_{il}\big) R_{il}$$

$$\Delta\eta_{til} = K_{til} h_t, \qquad \Delta\Lambda_{til} = E_{til}\bar{\omega}_{til} M_t \qquad \Big(h_t = \mathbb{E}_{q_G}\big[[x_t; 1]\big],\; M_t = \mathbb{E}_{q_G}\big[[x_t; 1][x_t; 1]^\top\big]\Big)$$

Exact-zero pair mass produces exact zero exposure $E_{til} = 0$ and zero natural increments; zero total exposure across a trial leaves that stick's Gaussian prior coordinate untouched.

### D09.4 Junction-Tree Counting Numbers and the CFFG Bethe Ledger

For any globally consistent positive-support chain marginals $\{\rho_t, \gamma_t\}$, the junction-tree entropy identity assigns counting number $+1$ to each of the $N$ pair regions and $-1$ to each of the $N - 1$ shared interior singleton separators:

$$H[q_Z] = \sum_{t=0}^{N-1} H[\rho_t] - \sum_{t=1}^{N-1} H[\gamma_t]$$

In free-energy signs, the recurrence contribution to $F_Z^{\mathrm{JJ}}$ is therefore:

$$F_{\mathrm{rec}}^{\mathrm{JJ}} = \sum_{t=0}^{N-1}\!\left\{-H[\rho_t] - \sum_{i,j} \rho_t(i, j)\,\ell_t(i, j)\right\} + \sum_{t=1}^{N-1} H[\gamma_t]$$

This matches CFFG's standard node-plus-edge Bethe ledger with **zero special-case chain regions**:
- Each `recurrence_link` node contributes $-H[\rho_t] - H[q_t(x)] - \sum_{i,j} \rho_t(i, j)\ell_t(i, j)$.
- Each shared interior categorical edge (and equality-branch tree) contributes $+H[\gamma_t]$, while the Gaussian drive edge contributes $+H[q_t(x)]$.
- At stationarity on an acyclic chain, $F_Z^{\mathrm{JJ}}[q_Z^*] = -\log Z_{\mathrm{JJ}}$ (recovering [D08](D08-polya-gamma-recurrence.md) iff $\rho_t = \gamma_t \otimes \gamma_{t+1}$, away from which singleton products corrupt both mutual-information entropy and expected transition energy).

## Scope & Executable Anchors

- **Ownership & GFE Boundary (`src/cffg/kernels/recurrence.py`, `src/cffg/models/rslds.py`):** Time-local hybrid sum-product `recurrence_link` factors own pair potentials, messages, $\rho_t$ beliefs, learning readouts, and node energies (eliminating any need for a duplicate monolithic chain super-region, while rejecting pre-D09 singleton-fallback checkpoints). Recurrence factors contribute ordinary bounded BFE terms and coexist with GFE composites elsewhere in a mixed graph, whereas attaching P-substitution directly to a `recurrence_link` factor or role is rejected at compile time.
- **Executable Tests:**
  - `tests/test_structured_recurrence.py` (independent NumPy dynamic-programming authority for $K \in \{2, 3\}$, marginal consistency, junction-tree pair/separator entropy identity, JJ bound separation, exact log-zero masking, `float32`, and $O(T K^2)$ scaling at $K = 8, T = 100$).
  - `tests/test_structured_recurrence_rule.py` (`test_fixed_drive_rules_match_exact_chain_oracle`, `test_pair_node_and_separator_energy_equal_negative_log_normalizer`, `test_pair_masses_and_gaussian_message_use_joint_responsibility`, plus hostile-input and JAX transform checks).
  - `tests/test_structured_recurrence_learning.py` (pair readout, Gaussian drive feedback, and pooled PG weight statistics against the consecutive-state authority).
  - `tests/test_structured_recurrence_engine.py` (compiled flooding and mixed schedules, compiler acyclicity classification, fixed-drive $-\log Z$ parity, loopy Bethe boundary, and $O(T K^2)$ batch memory).
