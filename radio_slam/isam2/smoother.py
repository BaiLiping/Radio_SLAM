"""Joint incremental receiver and landmark estimation with unknown path identities."""

from dataclasses import dataclass

import numpy as np
from bayesian_filter.distributions import Gaussian
from gtsam import ISAM2, ISAM2Params, NonlinearFactorGraph, PriorFactorVector, Values, symbol
from gtsam.noiseModel import Gaussian as GaussianNoise

from ..model import Config, Estimate, Landmark, Mode, PathMatch, Scan
from ..shared.geometry import wrap
from ..shared.likelihoods import KINDS, birth_fits
from .association import associate, gated_matches
from .bundle import Frame, optimize
from .factors import (
    Receiver,
    initial_receiver,
    predict,
    projected_covariance,
    radio_factor,
    radio_model,
)


@dataclass(frozen=True)
class Candidate:
    """One feasible interpretation of a first return, conditional on its receiver."""

    kind: str
    weight: float
    point: np.ndarray
    covariance: np.ndarray
    derivative: np.ndarray  # sensitivity to the first receiver pose


@dataclass(frozen=True)
class FirstHit:
    label: tuple[int, int]
    index: int
    pose: Receiver
    mean: np.ndarray
    observation: np.ndarray
    noise: np.ndarray
    candidates: tuple[Candidate, ...]


@dataclass
class Track:
    label: tuple[int, int]
    kind: str
    hits: int = 2


class ISAM2SLAM:
    """One continuous Bayes tree, one discrete assignment per nonempty scan."""

    def __init__(self, config: Config):
        if not hasattr(ISAM2, "jointMarginalCovariance"):
            raise ValueError('Install GTSAM 4.3 with pip install -e ".[isam2]"')
        params = ISAM2Params()
        if config.planar:
            # Dense indoor scans can match many nearly coincident returns.
            # QR avoids forming the less well-conditioned normal equations.
            params.setFactorization("QR")
        params.relinearizeSkip = 1
        params.setRelinearizeThreshold(0.01)
        self.engine = ISAM2(params)
        self.config = config
        self.station = np.asarray(config.base_station)
        self.dim = config.dimensions
        self.pose = initial_receiver(self.engine, config)
        self.priors = {
            kind: Gaussian(self.station, np.eye(self.dim) * std**2)
            for kind, std in zip(KINDS, config.prior_std, strict=True)
        }
        self.index = 0
        self.next_key = 0
        self.pending: dict[int, FirstHit] = {}
        self.tracks: dict[int, Track] = {}
        self.frames: list[Frame] = []
        self.bundle_stats = None

    def _births(self, scan, noise, mean):
        config = self.config
        masses = config.initial_mass if self.index == 1 else config.birth_mass
        priors = {
            kind: (self.priors[kind], np.array([mass]))
            for kind, mass in zip(KINDS, masses, strict=True)
            if mass > 0
        }
        clutter, fits = birth_fits(config, priors, mean[None], scan, noise)
        unused = clutter[0].copy()
        for intensity, _, _ in fits.values():
            unused += intensity[0]
        return unused, fits

    def _edges(self, scan, noise, mean, jac, unused):
        engine = self.engine
        size = len(mean)
        pose_cov = projected_covariance(engine, jac, pose_size=size)
        args = self.config, scan, noise, unused
        yield from gated_matches(*args, 0, "BS", mean, None, pose_cov)
        for key, track in self.tracks.items():
            joint = projected_covariance(engine, jac, {key: np.eye(self.dim)}, pose_size=size)
            point = engine.calculateEstimateVector(key)
            yield from gated_matches(*args, key, track.kind, mean, point, joint)
        for key, hit in self.pending.items():
            first, previous = hit.pose.evaluate(engine.calculateEstimateVector)
            delta = first - hit.mean
            delta[-2] = wrap(delta[-2])
            # The first and current receiver estimates are correlated. Project
            # their joint marginal through the local inverse observation fit.
            joint = projected_covariance(engine, jac, previous, pose_size=size)
            for mode in hit.candidates:
                d = mode.derivative
                point = mode.point + d @ delta
                cross = joint[:size, size:] @ d.T
                cov = mode.covariance + d @ joint[size:, size:] @ d.T
                pair = np.block([[pose_cov, cross], [cross.T, cov]])
                yield from gated_matches(*args, key, mode.kind, mean, point, pair, mode.weight)

    def _insert(self, scan, noise, matches, paths):
        graph, values = NonlinearFactorGraph(), Values()
        for j, edge in matches.items():
            kind, key = edge.kind, edge.source
            if key == 0:
                paths[j] = PathMatch("BS")
                if not self.pose.blocks:
                    continue  # The entire receiver pose was specified exactly.
            elif key in self.pending:
                first = self.pending.pop(key)
                mode = next(m for m in first.candidates if m.kind == kind)
                pose, _ = first.pose.evaluate(self.engine.calculateEstimateVector)
                delta = pose - first.mean
                delta[-2] = wrap(delta[-2])
                values.insert(key, mode.point + mode.derivative @ delta)
                prior = GaussianNoise.Covariance(self.priors[kind].covariance)
                graph.add(PriorFactorVector(key, self.station, prior))
                # The inverse fit only initializes the point. Insert each raw
                # observation once, including the saved first detection.
                graph.add(
                    radio_factor(
                        first.pose, kind, key, first.observation, first.noise, self.station
                    )
                )
                self.tracks[key] = Track(first.label, kind)
            else:
                self.tracks[key].hits += 1
            if key:
                track = self.tracks[key]
                paths[j] = PathMatch(kind, track.label, track.hits)
            graph.add(
                radio_factor(
                    self.pose, kind, key or None, scan.measurements[j], noise[j], self.station
                )
            )
        if graph.size():
            self.engine.update(graph, values)
            self.engine.update()  # relinearize after the measurement correction

    def _remember(self, scan, noise, mean, paths):
        # Only unmatched rows can start a track. A single return cannot localize
        # its own receiver, and both possible path types share one birth label.
        unused, fits = self._births(scan, noise, mean)
        for j, path in enumerate(paths):
            if path is not None:
                continue
            candidates = []
            for kind, (intensity, points, covariances) in fits.items():
                weight = intensity[0, j] / unused[j]
                if weight <= self.config.existence_threshold:
                    continue
                point = points[0, j]
                cov = covariances[0, j]
                _, receiver, landmark = radio_model(kind, point, mean, self.station)
                derivative = -cov @ landmark.T @ np.linalg.solve(noise[j], receiver)
                candidates.append(Candidate(kind, weight, point, cov, derivative))
            if not candidates:
                paths[j] = PathMatch("clutter")
                continue
            self.next_key += 1
            label = (scan.frame_id, j)
            self.pending[symbol("l", self.next_key)] = FirstHit(
                label,
                self.index,
                self.pose,
                mean,
                scan.measurements[j],
                noise[j],
                tuple(candidates),
            )
            paths[j] = PathMatch("new", label, 1)

    def bundle_adjust(self) -> list[Estimate]:
        """Solve the fixed-association nonlinear graph in a separate batch optimizer."""
        estimates, self.bundle_stats = optimize(self.engine, self.frames, self.tracks)
        return estimates

    def _landmarks(self, keys):
        for key in keys:
            track = self.tracks[key]
            point = self.engine.calculateEstimateVector(key)
            covariance = self.engine.marginalCovariance(key)
            state = Gaussian(point, (covariance + covariance.T) / 2)
            yield Landmark(track.label, 1.0, (Mode(track.kind, 1.0, state),))

    def step(self, scan: Scan, dt, noise):
        """Freeze each online estimate at the end of its scan, even on a later revisit."""
        self.index += 1
        if dt:
            controls = (dt, scan.speed, scan.turn_rate, scan.climb_rate, scan.lateral_speed)
            self.pose = predict(
                self.engine, self.pose, self.index, controls, self.config.process_std
            )
        paths = [None] * len(scan.measurements)
        noise = np.broadcast_to(noise, (len(paths), *noise.shape[-2:]))
        if paths:
            predicted, jac = self.pose.evaluate(self.engine.calculateEstimateVector)
            unused, _ = self._births(scan, noise, predicted)
            matches = associate(
                self._edges(scan, noise, predicted, jac, unused), dense=scan.planar
            )
            self._insert(scan, noise, matches, paths)
        self.pending = {
            key: hit for key, hit in self.pending.items() if self.index - hit.index < 3
        }
        mean, jac = self.pose.evaluate(self.engine.calculateEstimateVector)
        if None in paths:
            self._remember(scan, noise, mean, paths)
        keys = tuple(
            k for k, track in self.tracks.items() if track.hits >= self.config.isam2_min_hits
        )
        frame = Frame(scan.frame_id, scan.time_s, self.pose, keys, tuple(paths))
        self.frames.append(frame)
        self.bundle_stats = None
        return Estimate(
            scan.frame_id,
            scan.time_s,
            mean.copy(),
            projected_covariance(self.engine, jac, pose_size=len(mean)),
            tuple(self._landmarks(keys)),
            isam2_association=frame.matches,
        )
