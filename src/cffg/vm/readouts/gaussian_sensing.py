"""Conditional information on linear Gaussian trees by local square-root elimination.

Root the component at the query. Factor messages toward the root are rows
of whitened residuals. In the opposite direction a conditional gain and a
noise root suffice. Locations never enter this covariance calculation.
"""

from collections import defaultdict

import numpy as np

from cffg.core.metadata import BUILTIN_KERNELS
from cffg.core.numeric import resolved_cholesky
from cffg.kernels.runtime import parameters
from cffg.vm.readouts.views import SensingView
from cffg.vm.runtime_types import State


_LINEAR = {BUILTIN_KERNELS[k].impl_id for k in ("gaussian", "gaussian_linear", "gaussian_affine")}


def _fixed_edges(arena, state, parent):
    mask, readings = np.asarray(state.g_mask), np.asarray(state.g_obs)
    fixed = set()
    for port, (row, dim) in arena.gauss_data.items():
        edge = arena.ports[port].variable
        if (False, edge) not in parent:
            continue
        if mask[row] not in (0, 1):
            raise ValueError(f"invalid observation mask on {port!r}")
        if mask[row]:
            if not np.isfinite(readings[arena.g_obs_indices(row, dim)]).all():
                raise ValueError(f"nonfinite observation on {port!r}")
            fixed.add(edge)
    fixed.update(edge for edge, row in arena.gaussian_taps.items()
                 if (False, edge) in parent and mask[row])
    return fixed


def _solve(root, rhs, name):
    """Reject unresolved free directions, independent of variable units."""
    if root.shape[0] != root.shape[1] or not np.isfinite(root).all():
        raise ValueError(f"improper or singular Gaussian at {name!r}")
    scale = np.max(np.abs(root), axis=0)
    if (scale == 0).any() or np.linalg.matrix_rank(root / scale) != len(scale):
        raise ValueError(f"vacuous or singular Gaussian at {name!r}")
    return np.linalg.solve(root, rhs)


def _eliminate(name, parent, edges, child, roots, row):
    """Eliminate free children from one affine residual and their side evidence.

    Order columns [children, parent]. QR gives [T B; 0 R]. The remaining
    likelihood has precision R.T R. Conditional on the parent, the children
    have linear gain -T^-1 B and noise root T^-1, including sibling coupling.
    """
    if not all(np.isfinite(value).all() for value in row.values()):
        raise ValueError(f"nonfinite Gaussian parameter at {name!r}")
    white = resolved_cholesky(row["W"], f"precision at {name!r}").T
    design = np.eye(len(white))
    if "A" in row:
        design = np.column_stack((design, -row["A"].astype(np.float64)))
    cuts = np.cumsum(list(edges.values()))[:-1]
    blocks = dict(zip(edges, np.split(white @ design, cuts, axis=1), strict=True))
    cols = np.cumsum([0, *(edges[edge] for edge in child)])
    n = cols[-1]
    # A clamped child has no column. Its residual rows still convey evidence.
    system = [np.column_stack([blocks[edge] for edge in (*child, parent)])]
    for edge, i, j in zip(child, cols[:-1], cols[1:], strict=True):
        for side in roots[edge]:
            system.append(np.pad(side, ((0, 0), (i, n+edges[parent]-j))))
    r = np.linalg.qr(np.vstack(system), mode="r")
    if len(r) < n:
        raise ValueError(f"vacuous conditional at {name!r}")
    transfers = {}
    if n:
        rhs = np.column_stack((-r[:n, n:], np.eye(n)))
        conditional = _solve(r[:n, :n], rhs, name)
        for edge, i, j in zip(child, cols[:-1], cols[1:], strict=True):
            transfers[edge] = (conditional[i:j, :edges[parent]], conditional[i:j, edges[parent]:])
    return r[n:, n:], transfers


def _conditionals(arena, state, query, parent, fixed):
    """Collect local conditionals and a root of the query covariance."""
    members = {name: (group, i) for group in arena.gauss_groups
               for i, name in enumerate(group.members)}
    wiring = defaultdict(dict)
    factors = {}
    for (factor, name), previous in parent.items():
        if not factor:
            for owner, role in arena.endpoints[name]:
                wiring[owner][role] = name
            continue
        if name not in members:
            raise ValueError(f"factor {name!r} is outside the linear Gaussian family")
        group, _ = members[name]
        if group.type != "equality" and (group.kernel is None or group.kernel.impl_id not in _LINEAR):
            raise ValueError(f"factor {name!r} ({group.type}) is outside the linear Gaussian family")
        factors[name] = previous[0][1]

    roots = defaultdict(list)
    transfers, packed = {}, {}
    for name, left in reversed(factors.items()):
        group, index = members[name]
        edges = {wiring[name][role]: dim for role, dim in zip(group.roles, group.dims, strict=True)}
        child = [edge for edge in edges if edge != left and edge not in fixed]
        if group.kernel is None:
            # Equality copies the parent exactly and stacks child likelihoods.
            rows = [side for edge in child for side in roots[edge]]
            if rows:
                roots[left].append(np.linalg.qr(np.vstack(rows), mode="r"))
            continue
        if group.name not in packed:
            packed[group.name] = {k: np.asarray(v) for k, v in parameters(group, state.params).items()}
        row = {k: v[index] for k, v in packed[group.name].items()}
        likelihood, outgoing = _eliminate(name, left, edges, child, roots, row)
        if len(likelihood):
            roots[left].append(likelihood)
        transfers.update(outgoing)

    d = arena.edges[query].dim
    root = np.linalg.qr(np.vstack(roots[query] or [np.empty((0, d))]), mode="r")
    return _solve(root, np.eye(d), query), transfers, factors


def _information(signal, noise, edge):
    # If Y = S z + N e for independent standard normals, the log determinant
    # ratio is sum log(1 + sigma_i(N^-1 S)^2). Avoid subtracting close logs.
    whitened = _solve(noise, signal, edge)
    singular = np.linalg.svd(whitened, compute_uv=False)
    values = singular[singular > 0]
    score = .5 * np.logaddexp(0., 2*np.log(values)).sum()
    if not np.isfinite(singular).all() or not np.isfinite(score):
        raise ValueError(f"nonfinite information for {edge!r}")
    return float(score)


def gaussian_information(arena: SensingView, state: State, query, candidates, parent):
    """Predict with live parameters and bindings, even before a message sweep."""
    fixed = _fixed_edges(arena, state, parent)
    if query in fixed:
        raise ValueError(f"query {query!r} is observed and has singular covariance")
    for port, target in candidates.items():
        if target in fixed or port not in arena.gauss_data:
            raise ValueError(f"candidate {port!r} needs a missing Gaussian observation")
        if target in arena.gaussian_taps:
            raise ValueError(f"noiseless interior tap {port!r} is not a sensor candidate")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            root, transfers, factors = _conditionals(arena, state, query, parent, fixed)
            # S maps a standardized query draw to this variable, N maps
            # independent innovations. QR keeps the latter at local width.
            laws = {query: (root, np.empty((len(root), 0)))}
            for (is_factor, edge), previous in parent.items():
                if is_factor or previous is None:
                    continue
                left = factors[previous[0][1]]
                if edge in fixed:
                    d = arena.edges[edge].dim
                    laws[edge] = (np.zeros((d, len(root))), np.empty((d, 0)))
                elif edge in transfers:
                    gain, innovation = transfers[edge]
                    signal, noise = laws[left]
                    local = np.column_stack((gain @ noise, innovation))
                    laws[edge] = (gain @ signal, np.linalg.qr(local.T, mode="r").T)
                else:
                    laws[edge] = laws[left]
            return {port: _information(*laws[edge], edge) for port, edge in candidates.items()}
    except (np.linalg.LinAlgError, FloatingPointError) as error:
        raise ValueError(f"unresolved Gaussian component for {query!r}") from error
