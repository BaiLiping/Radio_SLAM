"""One shared radio map and one BP_Filters association graph per scan.

The pose and each landmark have separate beliefs, as in Leitinger et al.
A measurement-to-track message excludes that track's own contribution.
It can therefore multiply the likelihood at each possible receiver pose
without counting the evidence used to form the association graph twice.
"""

import numpy as np
from bayesian_filter.distributions import Gaussian
from bp_filters import BPParameters, make_filter

from ..model import Config, Landmark, Mode, Scan
from ..shared.likelihoods import KINDS, birth_fits, scatterer_visibility, station
from ..shared.particles import systematic
from .evidence import gaussian_evidence, moments, particle_evidence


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
            state = moments(weights, means[:, j], covs[:, j])
            if self.particle_map:
                engine = self.engine
                idx = systematic(weights, engine.rng, engine.num_particles)
                dim = 2 if self.config.planar else 3
                chol = np.linalg.cholesky(covs[idx, j, :dim, :dim])
                offset = chol @ engine.rng.normal(size=(len(idx), dim, 1))
                cloud = means[idx, j].copy()
                cloud[:, :dim] += offset[..., 0]
                clouds[label, kind] = cloud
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
                    evidence = particle_evidence(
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
                    evidence = gaussian_evidence(c, mode, poses, prior, scan, noise, clutter)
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
