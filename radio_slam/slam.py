"""Rao-Blackwellized radio SLAM. No route, truth map or association input."""

import numpy as np
from scipy.special import logsumexp, softmax

from .association import backend, extract, initial_map, pmb_update, pmbm_update
from .geometry import linearize, move, residual, wrap
from .model import Config, Estimate, Scan
from .radio import alternatives, first_detections, map_guide, poisson_step, spatial_models


def pose_moments(poses, weights):
    """Posterior mean and full covariance with circular yaw residuals."""
    mean = weights @ poses
    yaw = poses[:, 3]
    mean[3] = np.arctan2(weights @ np.sin(yaw), weights @ np.cos(yaw))
    delta = poses - mean
    delta[:, 3] = wrap(delta[:, 3])
    return mean, delta.T @ (weights[:, None] * delta)


def systematic(weights, rng, count=None):
    """Pick ancestor indices in the untouched posterior population."""
    cdf = np.cumsum(weights)
    cdf[-1] = 1.0
    count = len(weights) if count is None else count
    positions = (rng.random() + np.arange(count)) / count
    return np.searchsorted(cdf, positions, side="right")


def guided_proposal(poses, scan, config, noise, rng, initial, parents=None):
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
        q = 0.9 * guide / guide.sum() + 0.1 / len(poses)
        indices = systematic(q, rng, config.particles)
        return poses[indices], -np.log(len(poses) * q[indices])

    # Pick one process draw per ancestor to preserve its conditional map.
    guide = guide.reshape(config.particles, -1)
    count = guide.shape[1]
    log_guide = np.log(guide) + map_guide(config, poses, parents, scan, noise)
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
        self.rng = np.random.default_rng(seed)
        self.time_s = config.initial_time
        self.frame_id = None
        self.particles = self.rng.normal(
            config.initial_mean, config.initial_std, (config.particles, 5)
        )
        self.particles[:, 3] = wrap(self.particles[:, 3])
        self.log_weights = np.full(config.particles, -np.log(config.particles))
        self.models = spatial_models(config)
        self.engine = backend(config, self.models["VA"])
        self.maps = tuple(initial_map(config.base_station) for _ in range(config.particles))
        self.poisson = tuple({} for _ in self.maps)
        self.noise = np.diag(np.square(config.measurement_std))

    @property
    def weights(self):
        return np.exp(self.log_weights)

    def step(self, scan: Scan) -> Estimate:
        """Assimilate one complete scan, including an explicit empty scan."""
        initial = self.frame_id is None
        if not initial and scan.frame_id <= self.frame_id:
            raise ValueError("Frame IDs must increase strictly")
        dt = scan.time_s - self.time_s
        if dt < 0 or (not initial and dt == 0):
            raise ValueError("Scan times must increase strictly from the prior time")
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

        noise = self.noise if scan.covariance is None else scan.covariance
        correction = np.zeros(config.particles)
        if guided:
            poses, correction = guided_proposal(
                poses, scan, config, noise, self.rng, initial, self.maps
            )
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

        log_weights = self.log_weights + correction + scores
        normalizer = logsumexp(log_weights)
        if not np.isfinite(normalizer):
            raise FloatingPointError("Non-finite scan likelihood. Check noise and priors.")
        log_weights -= normalizer
        weights = np.exp(log_weights)
        mean, covariance = pose_moments(poses, weights)
        landmarks = extract(posterior, weights, config.extraction_threshold)
        ess = float(1 / (weights @ weights))
        ancestors = None
        if ess < config.resample_ratio * len(weights):
            ancestors = systematic(weights, self.rng)
            self.particles = poses[ancestors]
            # Histories and local states are immutable. Duplicate offspring
            # share them until the next scan creates their own successors.
            self.maps = tuple(posterior[i] for i in ancestors)
            self.log_weights = np.full(len(poses), -np.log(len(poses)))
        else:
            self.particles = poses.copy()
            self.maps = tuple(posterior)
            self.log_weights = log_weights
        self.poisson = missed if ancestors is None else tuple(missed[i] for i in ancestors)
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
            np.array([len(m) for m in posterior]),
            converged,
        )
