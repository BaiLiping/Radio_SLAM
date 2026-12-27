"""Select a SLAM method and manage the receiver particles shared by BP and PMBM."""

import numpy as np
from scipy.special import logsumexp, softmax

from .model import BP_FILTERS, Config, Estimate, Scan, available_filters
from .shared.geometry import move, wrap
from .shared.particles import guided_proposal, initial_selection, pose_moments, systematic


class RadioSLAM:
    """Estimate UE position, yaw, clock bias and a static landmark map.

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
            config.initial_mean,
            config.initial_std,
            (config.particles, len(config.initial_mean)),
        )
        self.particles[:, -2] = wrap(self.particles[:, -2])
        self.log_weights = np.full(config.particles, -np.log(config.particles))
        self.bp_map = None
        if config.filter_name in BP_FILTERS:
            from .bp_slam import BPMap

            self.bp_map = BPMap(config, seed)
            self.engine = self.bp_map.engine
            self.maps = ()
            self.poisson = ()
        else:
            from .pmbm_slam import ConditionalMapFilter

            self.map_filter = ConditionalMapFilter(config)
            self.models = self.map_filter.models
            self.engine = self.map_filter.engine
            self.maps, self.poisson = self.map_filter.initial_maps()

    def bundle_adjust(self) -> list[Estimate]:
        """Refine the complete iSAM2 trajectory and map offline.

        Uses all observations accepted so far with the online associations
        held fixed. This leaves the incremental solver and its estimates intact.
        """
        if self.smoother is None:
            raise ValueError("Bundle adjustment requires the isam2 filter")
        return self.smoother.bundle_adjust()

    @property
    def weights(self):
        return None if self.smoother is not None else np.exp(self.log_weights)

    @property
    def proposal_tracks(self):
        """One set of guiding tracks per ancestor, shared by all ancestors for BP."""
        if self.bp_map is not None:
            return (self.bp_map.tracks,) * self.config.particles
        return tuple(history[0].tracks for history in self.maps)

    def step(self, scan: Scan) -> Estimate:
        """Assimilate one complete scan, including an explicit empty scan."""
        if scan.planar != self.config.planar:
            raise ValueError("Scan and measurement_std disagree on planar geometry")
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
            extra = self.rng.normal(
                config.initial_mean, config.initial_std, (n_extra, len(config.initial_mean))
            )
            poses = np.vstack((poses, extra))
            poses[:, -2] = wrap(poses[:, -2])
        if dt:
            poses = move(
                poses, dt, scan.speed, scan.turn_rate, scan.climb_rate, scan.lateral_speed
            )
            if guided and not initial:
                poses = np.repeat(poses, count, axis=0)
            poses += self.rng.normal(size=poses.shape) * config.process_std * np.sqrt(dt)
            poses[:, -2] = wrap(poses[:, -2])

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
                indices, correction = initial_selection(
                    np.exp(scores - scores.max()), self.rng, config.particles
                )
                poses, scores = poses[indices], scores[indices]
            converged = bp_association.converged
            counts = np.zeros(config.particles, dtype=int)
        else:
            posterior, missed, scores, converged = self.map_filter.update(
                self.maps, self.poisson, poses, scan, noise, initial
            )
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
            from .pmbm_slam.tracks import extract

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
