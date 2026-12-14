"""Receiver proposals for BP and PMBM SLAM and systematic particle resampling."""

from collections import defaultdict

import numpy as np
from rfs_filters.util.gaussian import linearized_update
from scipy.special import softmax

from .geometry import linearize, residual, wrap


def systematic(weights, rng, count=None):
    """Pick ancestor indices in the untouched posterior population."""
    cdf = np.cumsum(weights)
    cdf[-1] = 1.0
    count = len(weights) if count is None else count
    positions = (rng.random() + np.arange(count)) / count
    return np.searchsorted(cdf, positions, side="right")


def pose_moments(poses, weights):
    """Posterior mean and full covariance with circular yaw residuals."""
    mean = weights @ poses
    yaw = poses[:, 3]
    mean[3] = np.arctan2(weights @ np.sin(yaw), weights @ np.cos(yaw))
    delta = poses - mean
    delta[:, 3] = wrap(delta[:, 3])
    return mean, delta.T @ (weights[:, None] * delta)


def initial_selection(guide, rng, count):
    """Mix the first-scan guide with the prior to retain support for missed paths."""
    q = 0.9 * guide / guide.sum() + 0.1 / len(guide)
    indices = systematic(q, rng, count)
    return indices, -np.log(len(guide) * q[indices])


def guided_proposal(poses, scan, config, noise, rng, initial, tracks_by_pose=None):
    """Select an importance-corrected subset of predictive samples.

    Every path can be direct or clutter. Mix the guide with the uniform
    prior to retain support when the direct path is missing or ambiguous.
    The full map likelihood still scores every selected candidate.
    """
    expected, _, valid = linearize("BS", None, poses, config.base_station)
    delta = residual(scan.measurements, expected[:, None])
    distance = np.einsum("...i,...ij,...j->...", delta, np.linalg.inv(noise), delta)
    normalizer = 5 * np.log(2 * np.pi) + np.linalg.slogdet(noise)[1]
    direct = np.where(
        valid[:, None] & (distance <= config.gate), np.exp(-0.5 * (normalizer + distance)), 0.0
    )
    pd = config.los_probability
    guide = (1 - pd) + pd * direct.sum(axis=1) / config.clutter_density
    if initial:
        indices, correction = initial_selection(guide, rng, config.particles)
        return poses[indices], correction

    # Pick one process draw per ancestor to preserve its prior weight and map.
    guide = guide.reshape(config.particles, -1)
    count = guide.shape[1]
    log_guide = np.log(guide) + map_guide(config, poses, tracks_by_pose, scan, noise)
    q = 0.9 * softmax(log_guide, axis=1) + 0.1 / count
    u = rng.random((config.particles, 1))
    column = (np.cumsum(q[:, :-1], axis=1) < u).sum(axis=1)
    rows = np.arange(config.particles)
    return poses[rows * count + column], -np.log(count * q[rows, column])


def map_guide(config, poses, tracks_by_pose, scan, noise):
    """Approximate scan probabilities for proposal selection only.

    Use the most likely history, existence decision and mark per track. Keep
    the landmark covariance linearization fixed at the predicted position
    within a group of process draws. The full association is performed
    by the selected backend after the importance-corrected selection.
    """
    groups = defaultdict(list)
    for i, tracks in enumerate(tracks_by_pose):
        for track in tracks:
            if track.label is not None and track.existence > 0.5:
                groups[track.best.kind].append((i, track))
    poses = poses.reshape(len(tracks_by_pose), -1, 5)
    guide = np.zeros(poses.shape[:2])
    for kind, group in groups.items():
        rows = [i for i, _ in group]
        xyz = np.stack([t.best.state.mean for _, t in group])
        cov = np.stack([t.best.state.covariance for _, t in group])
        rates = np.array([t.existence * t.best.probability for _, t in group])[:, None]
        rates *= config.survival_probability * config.detection_probability
        pose = poses[rows]
        values, h, valid = linearize(kind, xyz[:, None, :], pose, config.base_station)
        if kind == "SP" and config.scatterer_range is not None:
            valid &= (
                np.linalg.norm(xyz[:, None, :] - pose[:, :, :3], axis=-1)
                <= config.scatterer_range
            )
        delta = residual(scan.measurements, values[:, :, None])
        density, _, _ = linearized_update(
            cov[:, None, None], h.mean(axis=1)[:, None, None], noise, delta, config.gate
        )
        odds = density.sum(axis=-1) / config.clutter_density
        log_mass = np.log(1 - rates + rates * odds)
        np.add.at(guide, rows, np.where(valid, log_mass, 0.0))
    return guide
