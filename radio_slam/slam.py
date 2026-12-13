"""Online SLAM from unlabelled radio scans, controls and a receiver prior."""

import numpy as np
from scipy.special import logsumexp, softmax

from .association import backend, extract, initial_map, pmb_update, pmbm_update
from .bp import BPMap
from .geometry import linearize, move, residual, wrap
from .model import BP_FILTERS, Config, Estimate, Scan, available_filters
from .particles import systematic
from .radio import alternatives, first_detections, map_guide, poisson_step, spatial_models


def pose_moments(poses, weights):
    """Posterior mean and full covariance with circular yaw residuals."""
    mean = weights @ poses
    yaw = poses[:, 3]
    mean[3] = np.arctan2(weights @ np.sin(yaw), weights @ np.cos(yaw))
    delta = poses - mean
    delta[:, 3] = wrap(delta[:, 3])
    return mean, delta.T @ (weights[:, None] * delta)


def _initial_selection(guide, rng, count):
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
        indices, correction = _initial_selection(guide, rng, config.particles)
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


class RadioSLAM:
    """Estimate UE position, yaw, clock bias and a static 3D landmark map.

    The initial prior has its own timestamp. A scan there is an update only.
    All later motion is integrated using elapsed seconds, never frame counts.
    """

    def __init__(self, config: Config, *, seed: int | None = None):
        self.config = config
        self.time_s = config.initial_time
        self.frame_id = None
        self.noise = np.diag(np.square(config.measurement_std))
        self.smoother = None
        if config.filter_name == "isam2":
            # Load GTSAM only for iSAM2 so particle methods can run without it.
            if "isam2" not in available_filters():
                raise ValueError(
                    'iSAM2 requires GTSAM 4.3. Install it with pip install -e ".[isam2]" '
                    "on a supported platform or select a particle method with --filter."
                )
            from .isam2 import ISAM2SLAM

            self.smoother = ISAM2SLAM(config)
            self.engine = self.smoother.engine
            self.particles = self.bp_map = None
            self.maps = self.poisson = ()
            return
        self.rng = np.random.default_rng(seed)
        self.particles = self.rng.normal(
            config.initial_mean, config.initial_std, (config.particles, 5)
        )
        self.particles[:, 3] = wrap(self.particles[:, 3])
        self.log_weights = np.full(config.particles, -np.log(config.particles))
        self.bp_map = BPMap(config, seed) if config.filter_name in BP_FILTERS else None
        if self.bp_map is not None:
            self.engine = self.bp_map.engine
            self.maps = ()
            self.poisson = ()
        else:
            self.models = spatial_models(config)
            self.engine = backend(config, self.models["VA"])
            self.maps = tuple(initial_map(config.base_station) for _ in range(config.particles))
            self.poisson = tuple({} for _ in self.maps)

    @property
    def weights(self):
        return None if self.smoother is not None else np.exp(self.log_weights)

    @property
    def proposal_tracks(self):
        """One set of guiding tracks per ancestor, shared by all ancestors for BP."""
        if self.bp_map is not None:
            return (self.bp_map.tracks,) * self.config.particles
        return tuple(history[0].tracks for history in self.maps)

    def _rfs_update(self, poses, scan, noise, initial):
        config = self.config
        poisson, missed, detected_mass = poisson_step(
            config, self.models, self.poisson, initial, poses, self.engine.params
        )
        new_weights, newborn = first_detections(config, poisson, poses, scan, noise)
        unique = [dict.fromkeys(t for h in parents for t in h.tracks) for parents in self.maps]
        choices = alternatives(config, poses, unique, scan, noise)
        # The clutter Poisson exponential is common to all poses. The
        # detected Poisson mass can depend on each particle's field of view.
        posterior = []
        scores = np.empty(len(poses))
        converged = True
        for i, parents in enumerate(self.maps):
            if config.filter_name == "pmb":
                hypotheses, score = pmb_update(
                    self.engine,
                    parents[0],
                    choices[i],
                    new_weights[i],
                    newborn[i],
                    config.existence_threshold,
                )
                converged &= self.engine.converged
            else:
                hypotheses, score = pmbm_update(
                    self.engine, parents, choices[i], new_weights[i], newborn[i]
                )
            posterior.append(hypotheses)
            scores[i] = score - detected_mass[i]
        return posterior, missed, scores, converged

    def step(self, scan: Scan) -> Estimate:
        """Assimilate one complete scan, including an explicit empty scan."""
        initial = self.frame_id is None
        if not initial and scan.frame_id <= self.frame_id:
            raise ValueError("Frame IDs must increase strictly")
        dt = scan.time_s - self.time_s
        if dt < 0 or (not initial and dt == 0):
            raise ValueError("Scan times must increase strictly from the prior time")
        noise = self.noise if scan.covariance is None else scan.covariance
        if self.smoother is not None:
            estimate = self.smoother.step(scan, dt, noise)
            self.frame_id, self.time_s = scan.frame_id, scan.time_s
            return estimate
        config = self.config
        poses = self.particles.copy()
        count = config.initial_candidates if initial else config.motion_candidates
        guided = (
            count > 1
            and (not initial or config.los_probability > 0)
            and len(scan.measurements) > 0
        )
        if guided and initial:
            n_extra = (config.initial_candidates - 1) * config.particles
            extra = self.rng.normal(config.initial_mean, config.initial_std, (n_extra, 5))
            poses = np.vstack((poses, extra))
            poses[:, 3] = wrap(poses[:, 3])
        if dt:
            poses = move(poses, dt, scan.speed, scan.turn_rate, scan.climb_rate)
            if guided and not initial:
                poses = np.repeat(poses, count, axis=0)
            poses += self.rng.normal(size=poses.shape) * config.process_std * np.sqrt(dt)
            poses[:, 3] = wrap(poses[:, 3])

        correction = np.zeros(config.particles)
        # BP can integrate the entire initial prior before selecting the UE
        # sample. This avoids initializing the map from a few low-weight
        # proposals when the direct path is highly informative.
        full_prior = self.bp_map is not None and guided and initial
        if guided and not full_prior:
            poses, correction = guided_proposal(
                poses, scan, config, noise, self.rng, initial, self.proposal_tracks
            )
        bp_labels, bp_association = (), None
        if self.bp_map is not None:
            prior = (
                np.full(len(poses), 1 / len(poses))
                if full_prior
                else softmax(self.log_weights + correction)
            )
            scores, bp_labels, bp_association = self.bp_map.update(
                poses, prior, scan, noise, initial, dt
            )
            if full_prior:
                indices, correction = _initial_selection(
                    np.exp(scores - scores.max()), self.rng, config.particles
                )
                poses, scores = poses[indices], scores[indices]
            converged = bp_association.converged
            counts = np.zeros(config.particles, dtype=int)
        else:
            posterior, missed, scores, converged = self._rfs_update(poses, scan, noise, initial)
            counts = np.array([len(m) for m in posterior])

        log_weights = self.log_weights + correction + scores
        normalizer = logsumexp(log_weights)
        if not np.isfinite(normalizer):
            raise FloatingPointError("Non-finite scan likelihood. Check noise and priors.")
        log_weights -= normalizer
        weights = np.exp(log_weights)
        mean, covariance = pose_moments(poses, weights)
        ess = float(1 / (weights @ weights))
        ancestors = None
        if ess < config.resample_ratio * len(weights):
            ancestors = systematic(weights, self.rng)
            self.particles = poses[ancestors]
            self.log_weights = np.full(len(poses), -np.log(len(poses)))
        else:
            self.particles = poses.copy()
            self.log_weights = log_weights

        if self.bp_map is not None:
            # A receiver resampling step never copies or selects BP map beliefs.
            landmarks = tuple(
                t
                for t in self.bp_map.tracks
                if t.label is not None and t.existence > config.extraction_threshold
            )
        else:
            landmarks = extract(posterior, weights, config.extraction_threshold)
            if ancestors is None:
                self.maps, self.poisson = tuple(posterior), missed
            else:
                # Duplicate offspring share immutable histories until the next scan.
                self.maps = tuple(posterior[i] for i in ancestors)
                self.poisson = tuple(missed[i] for i in ancestors)
        self.frame_id, self.time_s = scan.frame_id, scan.time_s
        return Estimate(
            scan.frame_id,
            scan.time_s,
            mean,
            covariance,
            landmarks,
            poses,
            weights,
            scores,
            correction,
            ess,
            ancestors,
            counts,
            converged,
            bp_labels,
            bp_association,
        )
