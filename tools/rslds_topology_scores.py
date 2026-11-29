"""NumPy/SciPy point-model prediction and training-only calibration for the rSLDS study."""

import math

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp


def _array(value, name, shape):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    return value


def _probabilities(value, name, shape):
    value = _array(value, name, shape)
    totals = value.sum(axis=-1, keepdims=True)
    if (value < 0).any() or (totals <= 0).any() or not np.isfinite(totals).all():
        raise ValueError(f"{name} must have nonnegative mass on nonempty support")
    return value / totals


class _GateLaw:
    """Coefficient banks use canonical preorder. The branches carry the leaf labels."""

    def __init__(self, weights, offsets, tree, owners, dimension):
        self.gates = tree.gates
        self.k = tree.cardinality
        self.d = dimension
        if owners is None or owners.is_source_specific():
            shape = (self.k, self.k - 1)
            indices = np.arange(math.prod(shape)).reshape(shape)
        else:
            shape = (owners.count,)
            indices = np.asarray(owners.indices)
        if indices.shape != (self.k, self.k - 1) or (owners is not None and len(owners.indices) != self.k):
            raise ValueError("recurrence owners and tree cardinalities differ")
        slopes = _array(weights, "recurrence_weights", (*shape, dimension)).reshape(-1, dimension)
        intercepts = _array(offsets, "recurrence_offsets", shape).reshape(-1)
        self.slopes = slopes[indices]
        self.intercepts = intercepts[indices]
        self.source_tied = np.all(indices == indices[0])

    def log_probabilities(self, states, sources):
        if self.source_tied:
            logits = states @ self.slopes[0].T + self.intercepts[0]
        else:
            logits = np.einsum("ngd,nd->ng", self.slopes[sources], states) + self.intercepts[sources]
        if not np.isfinite(logits).all():
            raise ValueError("non-finite recurrence logit")
        accept = -np.logaddexp(0.0, -logits)
        reject = -np.logaddexp(0.0, logits)
        masses = {self.gates[0].name: 0.0}
        for i, gate in enumerate(self.gates):
            parent = masses.pop(gate.name)
            masses[gate.accept] = parent + accept[:, i]
            masses[gate.reject] = parent + reject[:, i]
        return np.column_stack([masses[leaf] for leaf in range(self.k)])


def transition_log_probabilities(states, sources, weights, offsets, tree, owners):
    """Return [particle, destination] log masses for each supplied state and source regime."""
    states = np.asarray(states, dtype=np.float64)
    sources = np.asarray(sources)
    if states.ndim != 2 or not np.isfinite(states).all():
        raise ValueError("states must be a finite [particle, drive] array")
    if (sources.shape != (len(states),) or sources.dtype.kind not in "iu"
            or (sources < 0).any() or (sources >= tree.cardinality).any()):
        raise ValueError("sources must have one valid regime index per particle")
    return _GateLaw(weights, offsets, tree, owners, states.shape[1]).log_probabilities(states, sources)


def _cholesky(covariance, name, shape):
    covariance = _array(covariance, name, shape)
    transpose = covariance.swapaxes(-1, -2)
    scale = np.max(np.abs(covariance), axis=(-1, -2), keepdims=True)
    # Roundoff may break symmetry by a few ulps of the covariance scale.
    if (np.abs(covariance - transpose) > 16 * np.finfo(float).eps * scale).any():
        raise ValueError(f"{name} must be symmetric")
    try:
        return np.linalg.cholesky(0.5 * covariance + 0.5 * transpose)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"{name} must be positive definite") from exc


def _cdf(probabilities):
    cdf = probabilities.cumsum(axis=-1)
    # The endpoint is exactly one; summation roundoff cannot define another category.
    cdf[..., -1] = 1.0
    return cdf


class _PointModel:
    def __init__(self, parameters, tree, owners, observations):
        self.k = tree.cardinality
        initial_mean = np.asarray(parameters["initial_state_mean"])
        if initial_mean.ndim != 1 or not initial_mean.size:
            raise ValueError("initial_state_mean must be a nonempty vector")
        d, p, k = len(initial_mean), observations.shape[1], self.k
        self.initial_mean = _array(initial_mean, "initial_state_mean", (d,))
        self.initial_chol = _cholesky(parameters["initial_state_covariance"], "initial_state_covariance", (d, d))
        self.initial_cdf = _cdf(_probabilities(parameters["initial_regime_probability"],
                                               "initial_regime_probability", (k,)))
        self.gates = _GateLaw(parameters["recurrence_weights"], parameters["recurrence_offsets"], tree, owners, d)
        self.dynamics = _array(parameters["dynamics_matrix"], "dynamics_matrix", (k, d, d))
        self.offset = _array(parameters["dynamics_offset"], "dynamics_offset", (k, d))
        self.noise = _cholesky(parameters["dynamics_covariance"], "dynamics_covariance", (k, d, d))
        self.emission = _array(parameters["emission_matrix"], "emission_matrix", (p, d))
        self.bias = _array(parameters["emission_offset"], "emission_offset", (p,))
        chol = _cholesky(parameters["emission_covariance"], "emission_covariance", (p, p))
        self.whitener = solve_triangular(chol, np.eye(p), lower=True)
        self.log_normalizer = -0.5 * p * np.log(2.0 * np.pi) - np.log(np.diag(chol)).sum()

    def initial(self, rng, particles):
        states = self.initial_mean + rng.standard_normal((particles, len(self.initial_mean))) @ self.initial_chol.T
        regimes = np.searchsorted(self.initial_cdf, rng.random(particles), side="right")
        return states, regimes

    def propagate(self, rng, states, regimes):
        # Draw by particle index even when the two arms select different regimes.
        log_prob = self.gates.log_probabilities(states, regimes)
        prob = np.exp(log_prob - logsumexp(log_prob, axis=1, keepdims=True))
        uniforms = rng.random(len(states))
        regimes = (uniforms[:, None] >= _cdf(prob)).sum(axis=1)
        innovation = rng.standard_normal(states.shape)
        states = (np.einsum("nij,nj->ni", self.dynamics[regimes], states) + self.offset[regimes]
                  + np.einsum("nij,nj->ni", self.noise[regimes], innovation))
        return states, regimes

    def log_emission(self, states, observation):
        error = observation - (states @ self.emission.T + self.bias)
        white = error @ self.whitener.T
        return self.log_normalizer - 0.5 * np.einsum("ni,ni->n", white, white)


def _replicate(model, observations, train_steps, particles, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    states, regimes = model.initial(rng, particles)
    increments, filtered_states, filtered_regimes = [], [], []
    grid = np.arange(particles)
    for t, observation in enumerate(observations):
        if t:
            states, regimes = model.propagate(rng, states, regimes)
        log_weights = model.log_emission(states, observation)
        normalizer = logsumexp(log_weights)
        if not np.isfinite(normalizer) or not np.isfinite(states).all():
            raise ValueError(f"non-finite particle prediction at t={t} for seed {seed}")
        weights = np.exp(log_weights - normalizer)
        weights /= weights.sum()
        if t >= train_steps:
            increments.append(float(normalizer - math.log(particles)))
            filtered_states.append(weights @ states)
            mass = np.bincount(regimes, weights=weights, minlength=model.k)
            filtered_regimes.append(mass / mass.sum())
        if t + 1 < len(observations):
            positions = (grid + rng.random()) / particles
            # Rounding can put the last systematic position at exactly one.
            ancestors = np.searchsorted(_cdf(weights), np.minimum(positions, np.nextafter(1.0, 0.0)), side="right")
            states, regimes = states[ancestors], regimes[ancestors]
    return increments, filtered_states, filtered_regimes


def score_suffix(parameters, tree, owners, observations, *, train_steps, particles, seeds):
    """Replay training then score each suffix observation before conditioning on it.

    The first observation weights the declared independent initial Gaussian and
    categorical marginals. Every following step selects the destination regime
    using the previous state, then propagates with that destination's dynamics.
    Replicates are independent PF runs of the same fixed point model. The reported
    mean and its MCSE describe replicate mean log scores per observation vector.
    Filtered marginals average normalized replicate estimates with equal weights.
    """
    observations = np.asarray(observations, dtype=np.float64)
    if observations.ndim != 2 or not observations.shape[1] or not np.isfinite(observations).all():
        raise ValueError("observations must be a finite [time, observation] array")
    if type(train_steps) is not int or not 0 < train_steps < len(observations):
        raise ValueError("training and held-out segments must both be nonempty")
    if type(particles) is not int or particles < 1:
        raise ValueError("particles must be a positive integer")
    seeds = list(seeds)
    if not seeds or any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("replicate seeds must be distinct nonnegative integers")
    model = _PointModel(parameters, tree, owners, observations)
    scores, states, regimes = zip(*[_replicate(model, observations, train_steps, particles, seed)
                                    for seed in seeds], strict=True)
    replicate_means = np.mean(scores, axis=1)
    return {
        "mean_log_likelihood": float(replicate_means.mean()),
        "mcse": float(replicate_means.std(ddof=1) / math.sqrt(len(seeds))) if len(seeds) > 1 else None,
        "replicate_mean_log_likelihood": replicate_means.tolist(),
        "replicate_step_log_likelihood": list(scores),
        "seeds": seeds, "particles": particles, "train_steps": train_steps,
        "test_steps": len(observations) - train_steps,
        "filtered_state_mean": np.mean(states, axis=0).tolist(),
        "filtered_regime_probability": np.mean(regimes, axis=0).tolist(),
    }


def _regime_labels(truth, length, k):
    labels = np.asarray(truth)
    if labels.shape != (length,) or labels.dtype.kind not in "iu" or (labels < 0).any() or (labels >= k).any():
        raise ValueError("true regimes must be one integer in [0,K) per state")
    return labels.astype(np.intp)


def calibration_metrics(train_state_mean, train_regime_probability, train_true_states, train_true_regimes,
                        test_state_mean, test_regime_probability, test_true_states, test_true_regimes):
    """Fit an affine map and maximize assigned soft training mass on MAP-occupied regimes.

    RMSE weights every suffix tick and state coordinate equally. Accuracy uses
    every suffix tick, counting an unmapped prediction as incorrect. Coverage
    gives the fraction of ticks whose predicted (or true) label has a match.
    """
    train = np.asarray(train_state_mean, dtype=np.float64)
    test = np.asarray(test_state_mean, dtype=np.float64)
    true_train = np.asarray(train_true_states, dtype=np.float64)
    if (train.ndim != 2 or test.ndim != 2 or true_train.ndim != 2
            or 0 in train.shape or 0 in test.shape or 0 in true_train.shape
            or train.shape[1] != test.shape[1] or len(train) != len(true_train)
            or not all(np.isfinite(a).all() for a in (train, test, true_train))):
        raise ValueError("training and test state coordinates must be finite, nonempty and compatible")
    true_test = _array(test_true_states, "test_true_states", (len(test), true_train.shape[1]))
    design = np.column_stack((train, np.ones(len(train))))
    affine, _, rank, _ = np.linalg.lstsq(design, true_train, rcond=None)
    aligned_states = test @ affine[:-1] + affine[-1]

    train_beliefs = np.asarray(train_regime_probability)
    if train_beliefs.ndim != 2 or not train_beliefs.shape[1]:
        raise ValueError("training regime probabilities must be a matrix with at least one regime")
    k = train_beliefs.shape[1]
    probabilities = _probabilities(train_beliefs, "train_regime_probability", (len(train), k))
    inferred = probabilities.argmax(axis=1)
    predicted = _probabilities(test_regime_probability, "test_regime_probability", (len(test), k)).argmax(axis=1)
    labels = _regime_labels(train_true_regimes, len(train), k)
    targets = _regime_labels(test_true_regimes, len(test), k)
    counts = np.zeros((k, k), dtype=int)
    np.add.at(counts, (inferred, labels), 1)
    seen_rows = np.flatnonzero(counts.sum(axis=1))
    seen_cols = np.flatnonzero(counts.sum(axis=0))
    soft_overlap = np.zeros((k, k))
    np.add.at(soft_overlap.T, labels, probabilities)
    rows, cols = linear_sum_assignment(soft_overlap[np.ix_(seen_rows, seen_cols)], maximize=True)
    rows, cols = seen_rows[rows], seen_cols[cols]
    overlap = soft_overlap[rows, cols] > 0
    mapping = np.full(k, -1, dtype=int)
    mapping[rows[overlap]] = cols[overlap]
    aligned_labels = mapping[predicted]
    return {
        "latent_rmse": float(np.sqrt(np.mean(np.square(aligned_states - true_test)))),
        "regime_accuracy": float(np.mean(aligned_labels == targets)),
        "test_label_coverage": float(np.mean(aligned_labels >= 0)),
        "test_true_label_coverage": float(np.isin(targets, mapping[mapping >= 0]).mean()),
        "train_inferred_counts": counts.sum(axis=1).tolist(),
        "train_true_counts": counts.sum(axis=0).tolist(),
        "train_label_overlap": counts.tolist(), "train_soft_overlap": soft_overlap.tolist(),
        "label_map": mapping.tolist(),
        "affine_matrix": affine[:-1].tolist(), "affine_offset": affine[-1].tolist(),
        "affine_design_rank": int(rank),
        "aligned_state_mean": aligned_states.tolist(), "aligned_regimes": aligned_labels.tolist(),
    }
