"""Standalone GTSAM batch adjustment for unlabelled radio scans.

Only path selection and initialization are specific to the offline run.
GTSAM solves the motion and radio factors and computes posterior marginals.
"""

from dataclasses import dataclass

import numpy as np
from bayesian_filter.distributions import Gaussian
from bayesian_filter.filters import symmetric

from .model import Config, Estimate, Landmark, Mode, PathMatch
from .shared.geometry import residual, wrap
from .shared.likelihoods import KINDS


@dataclass(frozen=True)
class BundleStats:
    """Costs for the final joint solve, with associations held fixed."""

    initial_error: float
    final_error: float
    iterations: int
    converged: bool = True


@dataclass(frozen=True)
class _Track:
    kind: str
    rows: np.ndarray
    point: np.ndarray


@dataclass(frozen=True)
class _Mode:
    kind: str
    point: np.ndarray
    covariance: np.ndarray
    weight: float


@dataclass
class _Candidate:
    first: int
    rows: list[int]
    modes: list[_Mode]


class _Lap:
    def __init__(self, cfg, scans):
        self.cfg = cfg
        self.bs = np.array(cfg.base_station)
        self.dim = len(self.bs)
        self.scans = scans
        self.n = len(scans)
        times = np.array([s.time_s for s in scans])
        dt = np.diff(times, prepend=cfg.initial_time)
        if (
            dt[0] < 0
            or (dt[1:] <= 0).any()
            or any(b.frame_id <= a.frame_id for a, b in zip(scans, scans[1:], strict=False))
        ):
            raise ValueError("BA needs increasing scan times and frame IDs from the prior")
        if any(s.planar != cfg.planar for s in scans):
            raise ValueError("Scan and prior dimensions disagree")
        self.controls = [
            (d, s.speed, s.turn_rate, s.climb_rate, s.lateral_speed)
            for s, d in zip(scans, dt, strict=True)
        ]
        self.z = np.concatenate([s.measurements for s in scans])
        self.ids = np.repeat(np.arange(self.n), [len(s.measurements) for s in scans])
        default = np.diag(np.square(cfg.measurement_std))
        self.noise = np.concatenate(
            [
                np.broadcast_to(
                    default if s.covariance is None else s.covariance,
                    (len(s.measurements), *default.shape),
                )
                for s in scans
            ]
        )

    def associate(self):
        """One GNN assignment per scan, independent of any online SLAM output.

        The motion prediction and matched direct paths seed receiver positions.
        Local landmark Gaussians support association only. They are never used
        as extra priors in the GTSAM graph.
        """
        from bayesian_filter.filters import linearized_update

        from .shared import gnn
        from .shared.gtsam_factors import motion_model, radio_model

        cfg = self.cfg
        priors = gnn.landmark_priors(cfg)
        state = np.array(cfg.initial_mean)
        P = np.diag(np.square(cfg.initial_std))
        tracks = {}
        direct, guesses = [], []
        start = 0
        for index, (controls, scan) in enumerate(
            zip(self.controls, self.scans, strict=True), 1
        ):
            state, F = motion_model(state, controls)
            P = F @ P @ F.T + np.diag(controls[0] * np.square(cfg.process_std))
            stop = start + len(scan.measurements)
            noise = self.noise[start:stop]
            # Each mode of one provisional source shares its assignment key.
            # The batch initializer approximates pose and landmark errors as
            # independent. iSAM2 instead projects the current joint marginal.
            if len(noise):
                unused, fits = gnn.births(cfg, priors, index, scan, noise, state)
                args = cfg, scan, noise, unused
                edges = list(gnn.gated_matches(*args, 0, "BS", state, None, P))
                joint = np.zeros((len(state) + self.dim,) * 2)
                joint[: len(state), : len(state)] = P
                for key, track in tracks.items():
                    for mode in track.modes:
                        joint[-self.dim :, -self.dim :] = mode.covariance
                        edges.extend(
                            gnn.gated_matches(
                                *args, key, mode.kind, state, mode.point, joint, mode.weight
                            )
                        )
                matches = gnn.associate(edges, dense=scan.planar)
                for j, edge in matches.items():
                    if edge.source == 0:
                        direct.append(start + j)
                        z, h, _ = radio_model("BS", None, state, self.bs)
                        delta = residual(scan.measurements[j], z)
                        _, gain, P = linearized_update(P, h, noise[j], delta)
                        state += gain @ delta
                        state[-2] = wrap(state[-2])
                        # Refit provisional sources at the corrected receiver.
                        if len(matches) != len(noise):
                            unused, fits = gnn.births(cfg, priors, index, scan, noise, state)
                        break
                for j, edge in matches.items():
                    if edge.source == 0:
                        continue
                    track = tracks[edge.source]
                    mode = next(m for m in track.modes if m.kind == edge.kind)
                    track.rows.append(start + j)
                    model = radio_model(mode.kind, mode.point, state, self.bs)
                    point, cov = mode.point, mode.covariance
                    if model is not None:
                        z, h, g = model
                        delta = residual(scan.measurements[j], z)
                        _, gain, cov = linearized_update(cov, g, noise[j] + h @ P @ h.T, delta)
                        point = point + gain @ delta
                    track.modes = [_Mode(mode.kind, point, cov, 1.0)]
                for j in range(len(noise)):
                    if j in matches:
                        continue
                    modes = []
                    for m in gnn.hypotheses(cfg, state, unused, fits, noise, j):
                        cov = m.covariance + m.derivative @ P @ m.derivative.T
                        modes.append(_Mode(m.kind, m.point, cov, m.weight))
                    if modes:
                        tracks[start + j + 1] = _Candidate(index, [start + j], modes)
            # As for iSAM2, a second hit within the next three scans
            # confirms a type. A third hit is normally needed for reporting.
            tracks = {
                key: t for key, t in tracks.items() if len(t.rows) > 1 or index - t.first < 3
            }
            guesses.append(state.copy())
            start = stop
        confirmed = [
            _Track(t.modes[0].kind, np.array(t.rows), t.modes[0].point)
            for t in tracks.values()
            if len(t.rows) >= 2
        ]
        return direct, confirmed, guesses


class _BatchGraph:
    """One GTSAM graph per lap. The GNN pass supplies starting values."""

    def __init__(self, lap, direct, guesses):
        import gtsam

        from .shared.gtsam_factors import add_initial_prior, add_motion

        self.lap = lap
        self.graph = gtsam.NonlinearFactorGraph()
        self.values = gtsam.Values()
        self.constant = 0.0
        self.receivers = []
        self.keys = []
        pose = add_initial_prior(self.graph, self.values, lap.cfg)
        for i, controls in enumerate(lap.controls, start=1):
            if controls[0]:
                pose = add_motion(
                    self.graph,
                    self.values,
                    pose,
                    i,
                    controls,
                    lap.cfg.process_std,
                    self.values.atVector,
                )
            # Free components are initialized from the GNN pass. Fixed
            # components are still functions of their exact predecessors.
            key = gtsam.symbol("x", i)
            if self.values.exists(key):
                self.values.update(key, guesses[i - 1][np.asarray(lap.cfg.process_std) > 0])
            self.receivers.append(pose)
        for row in direct:
            self._observe("BS", None, row)

    def _observe(self, kind, key, row):
        from .shared.gtsam_factors import radio_factor

        lap = self.lap
        pose = self.receivers[lap.ids[row]]
        factor = radio_factor(
            pose, kind, key, lap.z[row], lap.noise[row], lap.bs, reject_invalid=True
        )
        if key is None and not pose.blocks:
            # At a surveyed, fully fixed first pose a direct path has no keys.
            # Its cost is constant. Keep it out of the marginal factorization.
            self.constant += factor.error(self.values)
        else:
            self.graph.add(factor)

    def add_landmarks(self, tracks):
        import gtsam

        station = self.lap.bs
        offsets = np.array(
            [
                pose.evaluate(self.values.atVector)[0][: self.lap.dim] - station
                for pose in self.receivers
            ]
        )
        for i, track in enumerate(tracks, 1):
            key = gtsam.symbol("l", i)
            self.keys.append(key)
            point = track.point
            if track.kind == "VA":
                # A later provisional update can move the wall past an earlier
                # receiver. Start with the wall just beyond all matched poses
                # along its normal. This changes neither assignments nor priors.
                normal = point - station
                distance = np.linalg.norm(normal)
                normal = normal / distance
                limit = 2 * np.max(offsets[self.lap.ids[track.rows]] @ normal)
                if distance <= limit:
                    point = station + (limit + 1e-5) * normal
            self.values.insert(key, point)
            sigma = self.lap.cfg.prior_std[KINDS.index(track.kind)]
            prior = gtsam.noiseModel.Isotropic.Sigma(self.lap.dim, sigma)
            self.graph.add(gtsam.PriorFactorVector(key, self.lap.bs, prior))
            for row in track.rows:
                self._observe(track.kind, key, row)

    def optimize(self):
        import gtsam

        if not self.values.size():
            self.marginals = None
            return BundleStats(self.constant, self.constant, 0)
        params = gtsam.LevenbergMarquardtParams.CeresDefaults()
        params.setRelativeErrorTol(1e-8)
        params.setAbsoluteErrorTol(1e-9)
        params.setMaxIterations(50)
        optimizer = gtsam.LevenbergMarquardtOptimizer(self.graph, self.values, params)
        initial = optimizer.error()
        self.values = optimizer.optimize()
        final = optimizer.error()
        self.marginals = gtsam.Marginals(self.graph, self.values)
        converged = (
            optimizer.iterations() < params.getMaxIterations()
            and optimizer.lambda_() < params.getlambdaUpperBound()
            and np.isfinite(final)
            and final <= initial + 1e-9
        )
        return BundleStats(
            initial + self.constant,
            final + self.constant,
            optimizer.iterations(),
            bool(converged),
        )

    def trajectory(self):
        from .shared.gtsam_factors import projected_covariance

        poses, covariances = [], []
        for receiver in self.receivers:
            state, jac = receiver.evaluate(self.values.atVector)
            poses.append(state)
            covariances.append(projected_covariance(self.marginals, jac, pose_size=len(state)))
        return np.stack(poses), np.stack(covariances)

    def landmark(self, index):
        key = self.keys[index]
        return Gaussian(
            self.values.atVector(key), symmetric(self.marginals.marginalCovariance(key))
        )


class BundleAdjustment:
    """Offline radio SLAM from a prior, controls and unlabelled observations only."""

    def __init__(self, config: Config, *, min_hits=3):
        if not isinstance(min_hits, int) or min_hits < 2:
            raise ValueError("min_hits must be an integer of at least two")
        try:
            import gtsam  # noqa: F401
        except ImportError as error:
            raise ImportError(
                'BA requires GTSAM 4.3. Install with pip install -e ".[isam2]"'
            ) from error
        self.config = config
        self.min_hits = min_hits
        self.stats = None

    def solve(self, scans) -> list[Estimate]:
        """Fit poses and landmarks together, returning one estimate per input frame."""
        scans = list(scans)
        if not scans:
            self.stats = BundleStats(0.0, 0.0, 0)
            return []
        lap = _Lap(self.config, scans)
        direct, tracks, guesses = lap.associate()
        batch = _BatchGraph(lap, direct, guesses)
        batch.add_landmarks(tracks)
        self.stats = batch.optimize()
        poses, pose_cov = batch.trajectory()
        associations = [PathMatch("clutter") for _ in lap.ids]
        for j in direct:
            associations[j] = PathMatch("BS")
        landmarks = []
        for i, t in enumerate(tracks):
            label = (
                scans[lap.ids[t.rows[0]]].frame_id,
                int(t.rows[0] - np.searchsorted(lap.ids, lap.ids[t.rows[0]])),
            )
            for count, row in enumerate(t.rows, 1):
                associations[row] = PathMatch(t.kind, label, count)
            if len(t.rows) < self.min_hits:
                continue
            g = batch.landmark(i)
            landmarks.append(
                (
                    lap.ids[t.rows[self.min_hits - 1]],
                    Landmark(label, 1.0, (Mode(t.kind, 1.0, g),)),
                )
            )
        estimates = []
        offset = 0
        for i, scan in enumerate(scans):
            stop = offset + len(scan.measurements)
            estimates.append(
                Estimate(
                    scan.frame_id,
                    scan.time_s,
                    poses[i],
                    symmetric(pose_cov[i]),
                    tuple(t for first, t in landmarks if first <= i),
                    converged=self.stats.converged,
                    bundle_association=tuple(associations[offset:stop]),
                )
            )
            offset = stop
        return estimates
