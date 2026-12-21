"""Offline scrambled-Sobol reference for frozen actuator boxes, including D15.2."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import log_ndtr, logsumexp, ndtri_exp
from scipy.stats import qmc


def _replicate(mean, covariance, box, order, seed, exponent):
    """Accumulate centered offsets and Mahalanobis energy under a single tilt."""
    chol = np.linalg.cholesky(covariance[np.ix_(order, order)])
    draws = qmc.Sobol(len(order), scramble=True, rng=np.random.default_rng(seed)).random_base2(exponent)
    z = np.zeros_like(draws)
    log_weight = np.zeros(len(draws))
    for j, index in enumerate(order):
        center = mean[index] + z[:, :j] @ chol[j, :j]
        lo = (box[index, 0] - center) / chol[j, j]
        hi = (box[index, 1] - center) / chol[j, j]
        reflect = lo > 0
        left = log_ndtr(np.where(reflect, -hi, lo))
        right = log_ndtr(np.where(reflect, -lo, hi))
        log_mass = right + np.log(-np.expm1(left - right))
        quantile = ndtri_exp(np.logaddexp(left, np.log(draws[:, j]) + log_mass))
        z[:, j] = np.where(reflect, -quantile, quantile)
        log_weight += log_mass
    total = logsumexp(log_weight)
    weights = np.exp(log_weight - total)
    offsets = (z @ chol.T)[:, np.argsort(order)]
    shift = weights @ offsets
    centered = offsets - shift
    cov = (centered.T * weights) @ centered
    radius = weights @ np.einsum("ij,ij->i", z, z)
    return total - np.log(len(z)), shift, cov, radius


def _combine(replicates, mean, cov, action, cost):
    log_mass, shifts, variances, radii = map(np.asarray, zip(*replicates))
    log_alpha = logsumexp(log_mass) - np.log(len(log_mass))
    weights = np.exp(log_mass - logsumexp(log_mass))
    shift = weights @ shifts
    between = shifts - shift
    variance = np.einsum("i,ijk->jk", weights, variances) + (between.T * weights) @ between
    block = cov[np.ix_(action, action)]
    gain = np.linalg.solve(block, cov[action]).T
    lifted = cov + gain @ (variance - block) @ gain.T
    entropy = .5 * (len(action) * np.log(2 * np.pi) + np.linalg.slogdet(block)[1]
                    + weights @ radii) + log_alpha
    return dict(log_mass=log_alpha, energy=cost - log_alpha, entropy=entropy,
                mean=mean + gain @ shift, covariance=lifted)


def reference(mean, cov, action, box, cost, *, seed, exponent=16, repeats=12):
    """Require ordering agreement, replicate precision and small ratio bias.

    Empirical diagnostics only. All calculations after input loading use float64.
    """
    mean, cov, box = (np.asarray(x, dtype=np.float64) for x in (mean, cov, box))
    if not all(np.all(np.isfinite(x)) for x in (mean, cov, box, cost)):
        return dict(status="diverged", command=None)
    if np.any(box[:, 0] >= box[:, 1]):
        return dict(status="infeasible", command=None)
    if repeats < 2:
        raise ValueError("replicate uncertainty needs at least two independent scrambles")
    block = cov[np.ix_(action, action)]
    order = np.argsort((box[:, 1] - box[:, 0]) / np.sqrt(np.diag(block)), kind="stable")
    budget = dict(log_mass=.003, energy=.003, entropy=.01, mean=.002, covariance=.002)
    diagnostics, estimates = {}, []
    streams = iter(np.random.SeedSequence(seed).spawn(2 * repeats))
    try:
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            for name, sequence in (("narrow", order), ("reverse", order[::-1])):
                rows = [_replicate(mean[action], block, box, sequence, next(streams), exponent)
                        for _ in range(repeats)]
                estimate = _combine(rows, mean, cov, action, cost)
                estimates.append(estimate)
                singles = [_combine([row], mean, cov, action, cost) for row in rows]
                se, bias = {}, {}
                for key in budget:
                    values = np.stack([item[key] for item in singles])
                    se[key] = float(np.max(values.std(axis=0, ddof=1)) / np.sqrt(repeats))
                    bias[key] = float(np.max(abs(values.mean(axis=0) - estimate[key])))
                diagnostics[name + "_SE"] = se
                diagnostics[name + "_ratio_shift"] = bias
    except (ArithmeticError, np.linalg.LinAlgError):
        return dict(status="diverged", command=None)
    primary, check = estimates
    diagnostics["drift"] = {key: float(np.max(abs(primary[key] - check[key]))) for key in budget}
    resolved = all(np.isfinite(value) and value <= budget[key]
                   for row in diagnostics.values() for key, value in row.items())
    info = dict(seed=seed, exponent=exponent, repeats=repeats, budget=budget, diagnostics=diagnostics)
    if not resolved:
        return dict(info, status="budget_exhausted", command=None)
    return dict(info, **primary, status="converged", command=float(primary["mean"][action[0]]))


def compare_frozen(candidate, covariance, action, run, oracle):
    """Reconstruct cross-time EP covariance using the graph's final scalar sites."""
    if run["status"] != "converged" or oracle["status"] != "converged" or run["mode"] != "frozen":
        raise ValueError("comparison needs converged frozen EP and QMC")
    initial = covariance[np.ix_(action, action)]
    precision = np.linalg.inv(covariance)
    precision[action, action] += np.asarray(run["sites"])
    projected = np.linalg.inv(precision)
    block = projected[np.ix_(action, action)]
    observed = np.asarray(run["cov"])[action // 4, 3, 3]
    np.testing.assert_allclose(block.diagonal(), observed, atol=run["tolerance"])
    target = np.asarray(oracle["covariance"])[np.ix_(action, action)]
    original = np.concatenate([m for m, _ in candidate["beliefs"]])
    shift = np.asarray(run["commands"]) - original[action]
    expected_square = np.trace(np.linalg.solve(initial, block + np.outer(shift, shift)))
    # The prior cross-entropy minus the EP change in energy retains the site entropies.
    entropy = .5 * (len(action) * np.log(2*np.pi) + np.linalg.slogdet(initial)[1] + expected_square)
    entropy -= run["energy"] - candidate["evidence_cost"]

    def correlation(matrix):
        return matrix / np.sqrt(np.outer(matrix.diagonal(), matrix.diagonal()))

    return dict(first_error=abs(run["command"] - oracle["command"]),
                energy_error=abs(run["energy"] - oracle["energy"]),
                entropy_ep=entropy, entropy_error=abs(entropy - oracle["entropy"]),
                mean_error=np.max(abs(np.ravel(run["mean"]) - oracle["mean"])),
                covariance_error=np.max(abs(projected - oracle["covariance"])),
                correlation_error=np.max(abs(correlation(block) - correlation(target))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--seed", type=int, default=189)
    parser.add_argument("--exponent", type=int, default=16)
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from cstr_box_oracle import chain, joint_covariance

    candidate = json.loads(args.archive.read_bytes())["candidate"]
    _, arrays = chain.model()
    cov, action = joint_covariance(arrays, candidate)
    mean = np.concatenate([m for m, _ in candidate["beliefs"]])
    result = reference(mean, cov, action, np.tile([-1., 1.], (len(action), 1)),
                       candidate["evidence_cost"], seed=args.seed, exponent=args.exponent)
    if args.frozen and result["status"] == "converged":
        result["comparison"] = compare_frozen(
            candidate, cov, action, json.loads(args.frozen.read_bytes()), result,
        )
    args.output.write_text(json.dumps(result, default=lambda a: a.tolist(), allow_nan=False))
    print({key: value for key, value in result.items() if key not in ("mean", "covariance")})


if __name__ == "__main__":
    main()
