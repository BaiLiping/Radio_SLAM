"""One shared radio map and one BP_Filters association graph per scan.

The pose and each landmark have separate beliefs, as in Leitinger et al.
A measurement-to-track message excludes that track's own contribution.
It can therefore multiply the likelihood at each possible receiver pose
without counting the evidence used to form the association graph twice.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from bp_filters import BPParameters, make_filter
from rfs_filters.util.gaussian import Gaussian

from .association import station
from .geometry import linearize, residual
from .model import Config, Landmark, Mode, Scan
from .particles import systematic
from .radio import KINDS, _hits, birth_fits, scatterer_visibility


@dataclass
class _Evidence:
    """Conditional miss and hit factors for a single physical interpretation."""

    miss: np.ndarray  # receiver particles
    hit: np.ndarray  # receiver particles by observations, in clutter units
    condition: Callable[[np.ndarray], tuple[float, Gaussian, np.ndarray | None]]


def _moments(prob, means, covariances=None):
    """Match both the spread of component means and their internal uncertainty."""
    mean = prob @ means
    delta = means - mean
    cov = (delta.T * prob) @ delta
    if covariances is not None:
        cov += np.einsum("i,ijk->jk", prob, covariances)
    return Gaussian(mean, (cov + cov.T) / 2)


def _gaussian_evidence(config, mode, poses, prior, scan, noise, clutter):
    """Integrate a Gaussian landmark with a separate EKF projection per UE pose."""
    state = mode.state
    pd = config.los_probability if mode.kind == "BS" else config.detection_probability
    detect = np.full(len(poses), pd, dtype=float)
    if mode.kind == "SP" and config.scatterer_range is not None:
        detect[np.linalg.norm(state.mean - poses[:, :3], axis=1) > config.scatterer_range] = 0
    miss = 1 - detect
    hit = np.zeros_like(clutter)
    rows, cols, density, means, covs = _hits(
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
        posterior = _moments(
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


def _particle_evidence(config, mode, points, poses, prior, scan, noise, clutter, rng):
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
        state = _moments(weights, points)
        return evidence, state, _resample_cloud(points, weights, state, rng)

    return _Evidence(miss, hit, condition)


def _mark_mixture(parts):
    """Normalize mark masses conditional on the landmark being present."""
    total = sum(mass for _, mass, _ in parts)
    return total, tuple(
        Mode(kind, float(mass / total), state) for kind, mass, state in parts if mass > 0
    )


class BPMap:
    """Marginal BP-SLAM with independent 3D map beliefs and one UE cloud."""

    def __init__(self, config: Config, seed):
        self.config = config
        params = BPParameters(
            existence_threshold=config.existence_threshold,
            extraction_threshold=config.extraction_threshold,
            max_iterations=config.bp_max_iterations,
            tolerance=config.bp_tolerance,
        )
        self.particle_map = config.filter_name == "bp-pf"
        options = {}
        if self.particle_map:
            # A separate random stream keeps the UE draws independent of map sampling.
            options = dict(
                num_particles=config.bp_landmark_particles,
                seed=np.random.SeedSequence(seed).spawn(1)[0],
            )
        self.engine = make_filter(config.filter_name, params=params, **options)
        self.tracks = (station(config.base_station),)
        self.clouds = {}
        self.unseen = np.zeros(len(KINDS))
        self.spatial = tuple(
            Gaussian(np.asarray(config.base_station), np.eye(3) * s**2)
            for s in config.prior_std
        )

    def _births(self, poses, prior, scan, noise, initial):
        """Integrate first-detection odds over the *predicted* UE belief."""
        c = self.config
        masses = (
            np.array(c.initial_mass)
            if initial
            else self.unseen * c.survival_probability + c.birth_mass
        )
        priors = {
            kind: (state, np.full(len(poses), mass))
            for kind, state, mass in zip(KINDS, self.spatial, masses, strict=True)
            if mass > 0
        }
        clutter, fits = birth_fits(c, priors, poses, scan, noise)
        odds = np.zeros(len(scan.measurements))
        for intensity, _, _ in fits.values():
            odds += prior @ (intensity / clutter)
        visible = np.array([1.0, prior @ scatterer_visibility(c, poses)])
        unseen = masses * (1 - c.detection_probability * visible)
        return clutter, fits, odds, unseen

    def _new_track(self, label, existence, prior, clutter, fits, clouds):
        j = label[1]
        parts = []
        for kind, (intensity, means, covs) in fits.items():
            weights = prior * (intensity[:, j] / clutter[:, j])
            mass = weights.sum()
            if not mass:
                continue
            weights /= mass
            state = _moments(weights, means[:, j], covs[:, j])
            if self.particle_map:
                engine = self.engine
                idx = systematic(weights, engine.rng, engine.num_particles)
                chol = np.linalg.cholesky(covs[idx, j])
                offset = chol @ engine.rng.normal(size=(len(idx), 3, 1))
                clouds[label, kind] = means[idx, j] + offset[..., 0]
            parts.append((kind, mass, state))
        _, modes = _mark_mixture(parts)
        return Landmark(label, float(existence), modes)

    def update(self, poses, prior, scan: Scan, noise, initial, dt):
        """Form one graph, then evaluate its incoming messages at each UE sample."""
        c = self.config
        clutter, fits, odds, unseen = self._births(poses, prior, scan, noise, initial)
        miss = np.empty((len(self.tracks), len(poses)))
        hit = np.zeros((*miss.shape, len(scan.measurements)))
        updates = []
        for i, track in enumerate(self.tracks):
            r = 1.0 if track.label is None else c.survival_probability * track.existence
            miss[i] = 1 - r
            local = []
            for mode in track.modes:
                if self.particle_map and track.label is not None:
                    points = self.clouds[track.label, mode.kind]
                    evidence = _particle_evidence(
                        c,
                        mode,
                        points,
                        poses,
                        prior,
                        scan,
                        noise,
                        clutter,
                        self.engine.rng,
                    )
                else:
                    evidence = _gaussian_evidence(c, mode, poses, prior, scan, noise, clutter)
                miss[i] += r * mode.probability * evidence.miss
                hit[i] += r * mode.probability * evidence.hit
                local.append(evidence.condition)
            updates.append((track, r, local))

        # Both published point trackers expose the same dimension-free graph
        # operation. All geometry is already represented by these three factors.
        result = self.engine.associate(
            miss @ prior, np.einsum("inm,n->im", hit, prior), odds, scan, dt
        )
        messages = result.to_track
        factors = miss + np.einsum("inm,im->in", hit, messages)
        scores = np.log(factors).sum(axis=0)

        tracks = [self.tracks[0]]
        clouds = {}
        for i, (track, r, local) in enumerate(updates):
            if track.label is None or not r:
                continue
            parts = []
            samples = {}
            for mode, condition in zip(track.modes, local, strict=True):
                mass, state, points = condition(messages[i])
                mass *= mode.probability
                parts.append((mode.kind, mass, state))
                if points is not None and mass > 0:
                    samples[track.label, mode.kind] = points
            alive, modes = _mark_mixture(parts)
            existence = r * alive / (1 - r + r * alive)
            if existence > c.existence_threshold:
                tracks.append(Landmark(track.label, float(existence), modes))
                clouds.update(samples)
        # New landmarks enter the map now. They can send evidence back to
        # the UE on later scans, never from their own initializing observation.
        # Assign map RNG draws in physical path order. Keep the original
        # input index as the public birth label and association column.
        newborn = np.flatnonzero(result.birth > c.existence_threshold)

        def path_key(j):
            return tuple(scan.measurements[j]) + (
                tuple(noise[j].flat) if noise.ndim == 3 else ()
            )

        for j in sorted(newborn, key=path_key):
            label = (scan.frame_id, int(j))
            tracks.append(self._new_track(label, result.birth[j], prior, clutter, fits, clouds))

        labels = tuple(t.label for t in self.tracks)
        self.tracks = tuple(tracks)
        self.clouds = clouds
        self.unseen = unseen
        self.engine.association = result
        self.engine.converged, self.engine.iterations = result.converged, result.iterations
        return scores, labels, result
