[← Back to Derivations Index](README.md)

# D24 — A route and a real-valued command

| Field | Summary |
|---|---|
| Status | Downstream research cn-8msd |
| Scope | Finite routes with bounded continuous commands and Gaussian terminal observations |
| Code | `experiments/noumenal/search.py` and `tests/test_noumenal_search.py` |
| Objective | Exact conditional Gaussian tree BFE, explicit outer composition, finite search budget |

## One reusable conditional score

For a fixed route $r$ and disturbance label $j$, propagate
$x_{t+1}=F x_t + b_t(r,u,j)+\epsilon_t$ to a scalar observation
$y=H x_T+c_j+\nu$. With independent Gaussian noise, the predicted
variance $S=H P_T H^T+R$ obeys $P_{t+1}=FP_tF^T+Q$.
The deterministic signal shifts the mean and leaves covariance unchanged.
Subtract the predicted mean from the target, obtaining residual $e$.

On a centered LGSSM Template bind only the last observation. The earlier
missing observations integrate to one. Run a Colony for four predictions.
Require convergence. Sum signed owner totals in each engine
`fe_breakdown`, including edge entropies. The Gaussian integral gives

$$F(e)=-\log p(e)=A+Be^2,\quad
A=\log(2\pi S)/2,\quad B=1/(2S).$$

Use the actual ledger values at $0,\pm\sqrt S$ to recover both coefficients.
Check $2.75\sqrt S$ independently and verify all values against the
integral. This makes the search cheap. The Colony evaluates four members
per conditional curve, not every point of the mesh. Where only a scalar
variance is needed, two independent half-variance terms realize the desired
normal. Their individual ledger entries do not identify physical sensors.
A standardized residual also needs the density correction $\log\sqrt S$.
Rebuild the curve after covariance changes. This shortcut does not apply
to arbitrary nonlinear command-dependent covariance.

## Combining branches

| Decision | Score | Meaning |
|---|---|---|
| Unknown world $j$ | $-\log\sum_j w_j \exp(-F_j)$ | Marginal evidence for a common observation |
| Gaussian goal under predicted $X$ | $A+B((\mathbb E X-g)^2+\mathrm{Var}(X))$ | Expected target surprise |
| Robot command posterior | Integrate $\exp(-F)$ against the effort density and both bounded intervals | Normalize to obtain command moments. Keep the integral for evidence. |
| Bounded command choice | Minimize the declared score over proposals | A decision under a finite compute budget |

For every enumerated route, use seven nodes per control axis including
the endpoints. Center a new grid about that route's incumbent with
half-width equal to the previous spacing. Repeat twice and compare
all route incumbents. Count clipped duplicates in the budget. This gives
21 proposals per scalar route or 147 per two-command route. The coarse
control has three levels per axis once. No optimizer convergence or
continuous global optimality is claimed. Infeasible bounds and nonfinite
scores fail. Future observation branches and online learning are outside
this open-loop search. Replanning can occur after executing the first action.

## Direct benchmarks and mission changes

**Boat.** Use the original transition and sensor, expanding every history
through three steps. Compare the 27 score midpoints with the reference
at capacities 8 and 16, with and without information gain. Subtract
mixture entropy bounds from Gaussian cross entropy. Clamp the lower KL
endpoint to zero before taking the midpoint. Sensor information is the
mixture observation entropy midpoint minus noise entropy. These are the
reference's decision terms, separate from the CFFG ledger.

In the diversion, move the goal from 0 to +3 and add a common thrust
$u\in[-0.8,0.8]$ to each forecast step. Charge $0.25u^2$ per tick.
Execute only the first command. Filter to one Gaussian per current after
every fix. The eight-step world forces an unannounced flip halfway.
Pair process and sensor noise over seeds 200–231. Compare disabled,
three-level and refined thrust. Report terminal distance and squared thrust.

**Rover.** Independently propagate the scheduler's visit and battery
marginals. For cell probabilities $v$, field probabilities $p$ and
Dirichlet concentrations $\alpha$, the expected learning term per
reading is $(pv)^T (Dv)$, where
$D_{ij}=\psi(\alpha_{ij}+1)-\psi(\sum_k\alpha_{kj}+1)-\log p_{ij}$.
Accumulate 11 or 6 readings before travel at each step. Compare terminal
band KL minus learning over every plan on the 12 frozen cases.
This is a factorized approximation.

For an added straight approach, align heading to the first sector center
or charger and start at rest. The speed update is half the previous speed
plus $0.15u$ times traction (1 or 0.75 with probabilities 0.7 and 0.3).
Over 24 ticks the expected displacement conditional on traction is
$0.3(23+2^{-24})u$ times traction. Per-tick displacement noise SD is
0.02. Add marginal arrival evidence at goal SD 0.25 and $0.5u^2$ to the
scheduler score. The separate controller assumes full traction and
sets the drive to cover the nominal distance, clipped to [0,1].
Pair 64 draws per case, seeds 300–311. Score arrival within one cell side.
This extension leaves the scheduler's battery laws fixed and omits
turning, obstacles and feedback during travel.

**Adaptive Robot.** Follow the example's three overrides and checkpoint.
For each current pair of conditional starts and terminal calibrations,
build four two-step curves from the current motor. Sum out the labels
and integrate the bounded commands with 24-point Gauss–Legendre per
axis. Compare with 64-point direct propagation and the shipped projected
rolling proposal. Update the model only with the actual applied command
and observation. A missing measurement does not train the motor.

At each of the three belief snapshots, draw 16 fresh targets uniformly in
$[-2.4,2.4]$ and 96 common predictive worlds (seeds 400–402). A gear can
scale each motor input by 1 or 1.7. Score marginal calibrated target
evidence plus squared commands, 0.18 per boosted step and 0.12 per gear
change. Preserve both electrical command bounds. Compare with fixed unit
gear and coarse control. Measure actual position error before readout
noise. These are paired predictive trials, not independent physical robots.

## Limits

The examples assume independent conditional noise and explicit finite
routes. Search costs grow exponentially with route length or command
dimension. Only the conditional tree scores are native BFE. Novelty,
entropy intervals, motor charges and proposal refinements belong to the
application. No new engine GFE or mixed-policy solver is implied.
