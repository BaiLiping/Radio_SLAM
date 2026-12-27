"""Gated global nearest neighbour (GNN) data association for both GTSAM estimators."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from bayesian_filter.association import gaussian_logpdf
from bayesian_filter.distributions import Gaussian
from gtsam import DiscreteFactorGraph
from scipy.optimize import linear_sum_assignment

from ..shared.geometry import residual
from .gtsam_factors import radio_model
from .likelihoods import KINDS, birth_fits


@dataclass(frozen=True)
class Match:
    """One edge. Source zero is the station. Other keys belong to the estimator."""

    source: int
    row: int
    kind: str
    log_gain: float


def gated_matches(config, scan, noise, unused, source, kind, ue, point, joint, weight=1.0):
    """Compare a repeat against a miss and an unmatched path in the observed channels."""
    pd = config.los_probability if kind == "BS" else config.detection_probability
    if not pd or not weight:
        return
    if kind == "SP" and config.scatterer_range is not None:
        if np.linalg.norm(point - ue[: len(point)]) > config.scatterer_range:
            return
    model = radio_model(kind, point, ue, np.asarray(config.base_station))
    if model is None:
        return
    expected, receiver, landmark = model
    jac = receiver if kind == "BS" else np.hstack((receiver, landmark))
    innovation = noise + jac @ joint @ jac.T
    delta = residual(scan.measurements, expected)
    log_pdf = gaussian_logpdf(delta, innovation, gate=config.gate)
    gain = log_pdf + np.log(pd) + np.log(weight) - np.log1p(-pd) - np.log(unused)
    # A nonpositive gain cannot improve a matching. Missing is always allowed.
    for j in np.flatnonzero(gain > 0):
        yield Match(source, int(j), kind, float(gain[j]))


def associate(edges, *, dense=False):
    """Choose one match per source and per observed path, allowing both to be absent.

    The two physical models of a candidate use the same source key. At a given
    source and row only the better model can win the discrete MAP assignment.
    """
    best = {}
    for edge in edges:
        pair = edge.source, edge.row
        if pair not in best or edge.log_gain > best[pair].log_gain:
            best[pair] = edge
    if not best:
        return {}
    if dense:
        # Without elevation many more assignments pass the gate. Solve the
        # same MAP objective in polynomial time, with a zero-gain miss per row.
        sources = list(dict.fromkeys(i for i, _ in best))
        rows = list(dict.fromkeys(j for _, j in best))
        gains = np.zeros((len(rows), len(sources) + len(rows)))
        columns = {i: c for c, i in enumerate(sources)}
        indices = {j: r for r, j in enumerate(rows)}
        for (i, j), edge in best.items():
            gains[indices[j], columns[i]] = edge.log_gain
        rr, cc = linear_sum_assignment(gains, maximize=True)
        return {
            rows[r]: best[sources[c], rows[r]]
            for r, c in zip(rr, cc, strict=True)
            if gains[r, c] > 0
        }
    # Use the smaller side as variables, e.g. one variable when many paths
    # compete for just the station. State zero always means unmatched.
    by_source = len({i for i, _ in best}) <= len({j for _, j in best})
    options = {}
    for (i, j), match in best.items():
        key, other = (i, j) if by_source else (j, i)
        options.setdefault(key, {})[other] = match

    # Likelihood-based GNN selects one MAP assignment per scan. After Mahalanobis
    # gating, maximize the sum of log gains subject to one-to-one matching.
    # Both graph solvers hold matches fixed during continuous optimization.
    graph = DiscreteFactorGraph()
    domains = []
    # Apply one common exponent so products of many small weights remain
    # representable. It leaves the maximizing assignment unchanged.
    spread = sum(max(m.log_gain for m in choices.values()) for choices in options.values())
    scale = max(1.0, spread / 600)
    for k, choices in enumerate(options.values()):
        gains = np.array([0.0, *(m.log_gain for m in choices.values())])
        domain = (k, len(gains))
        graph.add(domain, np.exp((gains - gains.max()) / scale))
        domains.append((domain, choices))
    for (a, left), (b, right) in combinations(domains, 2):
        if left.keys().isdisjoint(right):
            continue
        compatible = [float(i is None or i != j) for i in (None, *left) for j in (None, *right)]
        graph.add([a, b], compatible)

    result = graph.optimize()
    selected = {}
    for (k, _), choices in domains:
        if result[k]:
            chosen = list(choices.values())[result[k] - 1]
            selected[chosen.row] = chosen
    return selected


@dataclass(frozen=True)
class Candidate:
    """One feasible interpretation of a first return, conditional on its receiver."""

    kind: str
    weight: float
    point: np.ndarray
    covariance: np.ndarray
    derivative: np.ndarray  # sensitivity to the first receiver pose


def landmark_priors(config):
    station = np.asarray(config.base_station)
    return {
        kind: Gaussian(station, np.eye(config.dimensions) * std**2)
        for kind, std in zip(KINDS, config.prior_std, strict=True)
    }


def births(config, priors, index, scan, noise, mean):
    """Unassigned-row weights and provisional VA/SP fits for both estimators."""
    masses = config.initial_mass if index == 1 else config.birth_mass
    weighted = {
        kind: (priors[kind], np.array([mass]))
        for kind, mass in zip(KINDS, masses, strict=True)
        if mass > 0
    }
    clutter, fits = birth_fits(config, weighted, mean[None], scan, noise)
    unused = clutter[0].copy()
    for intensity, _, _ in fits.values():
        unused += intensity[0]
    return unused, fits


def hypotheses(config, mean, unused, fits, noise, j):
    """Conditional first-hit fits with sensitivity to receiver uncertainty."""
    candidates = []
    for kind, (intensity, points, covariances) in fits.items():
        weight = intensity[0, j] / unused[j]
        if weight <= config.existence_threshold:
            continue
        point, cov = points[0, j], covariances[0, j]
        _, receiver, landmark = radio_model(kind, point, mean, np.asarray(config.base_station))
        derivative = -cov @ landmark.T @ np.linalg.solve(noise[j], receiver)
        candidates.append(Candidate(kind, weight, point, cov, derivative))
    return tuple(candidates)
