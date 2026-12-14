"""BP-EKF and BP-PF landmark likelihoods and conditional posterior moments."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from rfs_filters.util.gaussian import Gaussian

from ..shared.geometry import linearize, residual
from ..shared.likelihoods import gaussian_hits
from ..shared.particles import systematic


@dataclass
class _Evidence:
    """Conditional miss and hit factors for a single physical interpretation."""

    miss: np.ndarray  # receiver particles
    hit: np.ndarray  # receiver particles by observations, in clutter units
    condition: Callable[[np.ndarray], tuple[float, Gaussian, np.ndarray | None]]


def moments(prob, means, covariances=None):
    """Match both the spread of component means and their internal uncertainty."""
    mean = prob @ means
    delta = means - mean
    cov = (delta.T * prob) @ delta
    if covariances is not None:
        cov += np.einsum("i,ijk->jk", prob, covariances)
    return Gaussian(mean, (cov + cov.T) / 2)


def gaussian_evidence(config, mode, poses, prior, scan, noise, clutter):
    """Integrate a Gaussian landmark with a separate EKF projection per UE pose."""
    state = mode.state
    pd = config.los_probability if mode.kind == "BS" else config.detection_probability
    detect = np.full(len(poses), pd, dtype=float)
    if mode.kind == "SP" and config.scatterer_range is not None:
        detect[np.linalg.norm(state.mean - poses[:, :3], axis=1) > config.scatterer_range] = 0
    miss = 1 - detect
    hit = np.zeros_like(clutter)
    rows, cols, density, means, covs = gaussian_hits(
        mode.kind,
        np.broadcast_to(state.mean, (len(poses), 3)),
        np.broadcast_to(state.covariance, (len(poses), 3, 3)),
        poses,
        scan,
        config.base_station,
        noise,
        config.gate,
    )
    hit[rows, cols] = detect[rows] * density / clutter[rows, cols]

    def condition(message):
        masses = prior[rows] * hit[rows, cols] * message[cols]
        missed = prior @ miss
        if not masses.any():
            return missed, state, None
        weights = np.r_[missed, masses]
        total = weights.sum()
        posterior = moments(
            weights / total,
            np.vstack((state.mean, means)),
            np.concatenate((state.covariance[None], covs)),
        )
        return total, posterior, None

    return _Evidence(miss, hit, condition)


def _resample_cloud(points, weights, state, rng):
    """Smooth a resampled static cloud, preserving its mean and covariance in expectation."""
    indices = systematic(weights, rng)
    # Shrink before adding a Gaussian kernel so repeated resampling does not
    # artificially inflate the landmark covariance. Eigenvalues can be zero.
    bandwidth = (4 / (5 * len(points))) ** (1 / 7)
    values, vectors = np.linalg.eigh(state.covariance)
    root = vectors * np.sqrt(np.maximum(values, 0.0))
    shrunk = (points[indices] - state.mean) * np.sqrt(1 - bandwidth**2)
    return state.mean + shrunk + bandwidth * (rng.normal(size=points.shape) @ root.T)


def particle_evidence(config, mode, points, poses, prior, scan, noise, clutter, rng):
    """Integrate all UE/landmark pairs in blocks without matching particle indices.

    Accumulate both directions of the message. Each receiver sample integrates
    over the landmark cloud. Each landmark sample integrates over the predicted
    receiver weights, including any proposal correction.
    """
    kind = mode.kind
    n = len(points)
    miss = np.empty(len(poses))
    hit = np.zeros_like(clutter)
    anchor_miss = np.zeros(n)
    anchor_hit = np.zeros((n, len(scan.measurements)))
    precision = np.linalg.inv(noise)
    normalizer = 5 * np.log(2 * np.pi) + np.linalg.slogdet(noise)[1]
    # The marginal range gate is necessary for the full Mahalanobis gate,
    # including when the measurement covariance has off-diagonal entries.
    limit = np.sqrt(config.gate * noise[..., 0, 0])
    block = max(1, 131072 // (n * max(1, len(scan.measurements))))
    for start in range(0, len(poses), block):
        part = slice(start, start + block)
        ue = poses[part, None]
        pd = np.full((len(ue), n), config.detection_probability, dtype=float)
        if kind == "SP" and config.scatterer_range is not None:
            pd[np.linalg.norm(points - ue[..., :3], axis=-1) > config.scatterer_range] = 0
        miss[part] = 1 - pd.mean(axis=1)
        anchor_miss += prior[part] @ (1 - pd)
        if not len(scan.measurements) or not pd.any():
            continue
        predicted, _, valid = linearize(
            kind, points, ue, config.base_station, derivatives=False
        )
        along = scan.measurements[:, 0] - predicted[..., 0, None]
        row, sample, col = np.nonzero(((pd > 0) & valid)[..., None] & (np.abs(along) <= limit))
        if not len(row):
            continue
        delta = residual(scan.measurements[col], predicted[row, sample])
        inv = precision[col] if noise.ndim == 3 else precision
        scale = normalizer[col] if noise.ndim == 3 else normalizer
        distance = np.einsum("...i,...ij,...j->...", delta, inv, delta)
        density = np.where(distance <= config.gate, np.exp(-0.5 * (distance + scale)), 0.0)
        factors = pd[row, sample] * density / clutter[start + row, col]
        np.add.at(hit, (start + row, col), factors / n)
        np.add.at(anchor_hit, (sample, col), prior[start + row] * factors)

    def condition(message):
        weights = anchor_miss + anchor_hit @ message
        evidence = weights.mean()
        # A constant likelihood leaves the cloud and its reported moments
        # unchanged. Allow for roundoff in the sum over UE particles so
        # path reordering cannot spuriously consume a resampling draw.
        if np.ptp(weights) <= len(prior) * np.finfo(float).eps * evidence:
            return evidence, mode.state, points
        weights /= weights.sum()
        state = moments(weights, points)
        return evidence, state, _resample_cloud(points, weights, state, rng)

    return _Evidence(miss, hit, condition)
