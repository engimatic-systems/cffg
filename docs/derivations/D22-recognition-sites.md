[← Back to Derivations Index](README.md)

# D22 — Recognizing a familiar beacon under a new prior

| Field | Summary |
|---|---|
| Status | Downstream experiment cn-1qob |
| Scope | Terminating categorical and Gaussian DATA ports |
| Code | `experiments/noumenal/recognition.py` and `tests/test_noumenal_recognition.py` |
| Claim | Exact posterior conversion for a calibrated posterior under prior shift. No general absolute image evidence. |

## What the camera contributes

A pilot sees a flash near a harbor entrance. Nine of ten training images
came from the east light. Tonight only one in ten does. When the flash
contains no information, the posterior should remain one in ten.

Let $\pi$ be the training prior, $p$ the live prior and $q(z|y)$ the frozen
network output. Assume calibration conditional on the features in use,
unchanged $p(y|z)$, and training support over the deployed states. The
image must be fresh conditional on $z$ and the live context. Bayes gives

$$r(z)=q(z|y)/\pi(z)=p(y|z)/p_{\rm train}(y),\qquad
p(z|y)=p(z)r(z)/\mathbb E_p[r].$$

A second independent factor for the same frame or live history inside the
network would invalidate this argument. Calibration on average cannot
prove the hypothesis on each frame. A change of lighting conditional on
identity can violate it.

## Discrete port

Set $a=\max_{p(z)>0}\log r(z)$ and bind event 1 on the binary output of a
column-stochastic matrix whose second row is $r(z)e^{-a}$ on live support
and zero elsewhere. The first row is its complement. The prior and matrix
are graph parameters. Binding the binary event alone cannot change the
likelihood. This two-factor tree gives $F=a-\log\mathbb E_p[r]$.
Compute a new matrix for every changed observation or support. Reject
impossible events. A missing frame corresponds to $r=1$.

## Gaussian port

For posterior and training Gaussian moments subtract canonical parameters.
With $J=V^{-1}$, $h=Jm$ and $c=-m^TJm/2-\log|V|/2$, write differences
as $\Lambda,\eta,d$ respectively. Then

$$\log r(z)=d+\eta^Tz-z^T\Lambda z/2
=a+\log N(y_*;z,R),\quad R=\Lambda^{-1},\quad y_*=R\eta,$$
$$a=d+\tfrac12 y_*^T\Lambda y_* + \tfrac12\log|2\pi R|.$$

A one-slice identity emission with DATA $y_*$ yields the same $a-F$
identity. A constant site is vacuous. This realization rejects singular
nonconstant sites and negative directions even if a product with a strong
prior would be proper. Adding a ridge would change the evidence.

## Measurement limits

In both cases $a-F$ is a log evidence ratio. Absolute log evidence needs
the training observation density. Different cameras, preprocessing or
candidate-dependent frames can have different constants. A ratio alone
does not authorize ranking them.

Run `uv run --frozen python -m experiments.noumenal.sensors /tmp/harbor`.
Both 32-unit networks have fixed random hidden features. Fit readouts on
12,000 samples and a logistic recalibration or residual variance on 4,000
separate samples. Evaluate 4,000 new samples per head. The second camera
encodes a scalar noisy fix as two nonlinear channels. Its training state is
standard normal and its deployed mean is 1.25 at unit variance.
The experiment uses vectorized Bayes updates for the full set and runs 16
individual CFFG graphs per head as an audit. The reported classification
calibration error averages absolute gaps in ten fixed probability bins.
The reference implementation for comparison is Noumenal's
[frozen analytic recognition](https://github.com/noumenal-labs/hybrid-aif/blob/1ec05fb890b0b1f2cba1d930908d88d4cc9e22e7/docs/capabilities.md#L220).
This is an adapter equivalence result. It provides no training gradient
through the CFFG solver and no general neural factor family.
