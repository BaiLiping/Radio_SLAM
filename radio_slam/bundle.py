"""Standalone offline radio bundle adjustment on unlabelled scan sequences.

The optimization variables are standardized prior and motion perturbations,
followed by static landmark coordinates relative to the station. This keeps
zero-noise motion and fixed coordinates exact, including at the first scan.
"""

from dataclasses import dataclass

import numpy as np
from bayesian_filter.association import gaussian_logpdf
from bayesian_filter.distributions import Gaussian
from bayesian_filter.filters import symmetric
from bayesian_filter.measurement import spherical
from scipy.linalg import cho_factor, cho_solve

from .model import Config, Estimate, Landmark, Mode, PathMatch
from .shared.geometry import inverse, linearize, move, residual, wrap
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


def _radio(kind, points, poses, station):
    """Radio prediction with Jacobians for both ends of each observation."""
    z, hl, valid = linearize(kind, points, poses, station)
    dim = len(station)
    ray = (station if kind == "BS" else points) - poses[:, :dim]
    _, dr, _ = spherical(ray)
    hs = np.zeros((len(z), z.shape[1], dim + 2))
    hs[:, 0, :dim] = -dr[:, 0]
    hs[:, 0, -1] = 1
    hs[:, dim:, :dim] = -dr[:, 1:]
    hs[:, dim, -2] = -1
    if kind == "BS":
        hs[:, 1:dim, :dim] = spherical(-ray)[1][:, 1:]
    elif kind == "VA":
        normal = points - station
        den = np.maximum(np.sum(normal**2, axis=1), 1e-16)
        mirror = np.eye(dim) - 2 * normal[:, :, None] * normal[:, None, :] / den[:, None, None]
        departure = -(mirror @ ray[..., None])[..., 0]
        hs[:, 1:dim, :dim] = spherical(departure)[1][:, 1:] @ mirror
    return z, hs, hl, valid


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
        # A local control displacement, rotated by each previous yaw below.
        self.moves = np.stack(
            [
                move(
                    np.zeros(self.dim + 2),
                    d,
                    s.speed,
                    s.turn_rate,
                    s.climb_rate,
                    s.lateral_speed,
                )
                for s, d in zip(scans, dt, strict=True)
            ]
        )
        self.std = np.vstack((cfg.initial_std, np.sqrt(dt[:, None]) * cfg.process_std))
        self.free = np.nonzero(self.std)
        self.width = len(self.free[0])
        self.base_jac = np.zeros((*self.std.shape, self.width))
        self.base_jac[(*self.free, np.arange(self.width))] = self.std[self.free]
        self.base_jac = self.base_jac.cumsum(axis=0)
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
        self.white = np.linalg.inv(np.linalg.cholesky(self.noise))

    def trajectory(self, x):
        """Integrate controls and return d pose / d standardized perturbation."""
        delta = np.zeros_like(self.std)
        delta[self.free] = self.std[self.free] * x[: self.width]
        delta[0] += self.cfg.initial_mean
        delta[1:, -2:] += self.moves[:, -2:]
        if self.dim == 3:
            delta[1:, 2] += self.moves[:, 2]
        yaw = delta[:, -2].cumsum()[:-1]
        a, b = self.moves[:, 0], self.moves[:, 1]
        dx = a * np.cos(yaw) - b * np.sin(yaw)
        dy = a * np.sin(yaw) + b * np.cos(yaw)
        delta[1:, 0] += dx
        delta[1:, 1] += dy
        states = delta.cumsum(axis=0)[1:]
        states[:, -2] = wrap(states[:, -2])
        jac = self.base_jac[1:].copy()
        yaw_jac = self.base_jac[:-1, -2]
        jac[:, 0] -= (dy[:, None] * yaw_jac).cumsum(axis=0)
        jac[:, 1] += (dx[:, None] * yaw_jac).cumsum(axis=0)
        return states, jac

    def direct(self):
        """Pick at most one direct path per scan using a motion-based Gaussian gate.

        The preliminary direct-only updates seed association. No initializer
        covariance or estimate becomes an extra factor in the batch objective.
        """
        state = np.array(self.cfg.initial_mean)
        P = np.diag(np.square(self.cfg.initial_std))
        direct = []
        start = 0
        pd = self.cfg.los_probability
        if not pd:
            return np.array([], int)
        for k, scan in enumerate(self.scans):
            a, b = self.moves[k, :2]
            c, s = np.cos(state[-2]), np.sin(state[-2])
            shift = self.moves[k].copy()
            shift[:2] = (a * c - b * s, a * s + b * c)
            state += shift
            state[-2] = wrap(state[-2])
            F = np.eye(len(state))
            F[:2, -2] = [-shift[1], shift[0]]
            P = F @ P @ F.T + np.diag(self.std[k + 1] ** 2)
            stop = start + len(scan.measurements)
            if stop > start:
                z, h, _, valid = _radio("BS", None, state[None], self.bs)
                if valid[0]:
                    innovation = residual(scan.measurements, z[0])
                    S = h[0] @ P @ h[0].T + self.noise[start:stop]
                    logp = gaussian_logpdf(innovation, S, gate=self.cfg.gate)
                    j = int(logp.argmax())
                    if logp[j] + np.log(pd / (1 - pd) / self.cfg.clutter_density) > 0:
                        direct.append(start + j)
                        gain = np.linalg.solve(S[j], h[0] @ P).T
                        state += gain @ innovation[j]
                        P = symmetric(P - gain @ S[j] @ gain.T)
            start = stop
        return np.array(direct, int)

    def discover(self, poses, pose_cov, direct, min_hits):
        """Find static VA/SP candidates supported by multiple distinct scans.

        Score all feasible inverse rays against the lap. Each seed competes
        across types for at most one unused path per frame. A selected group
        consumes its observations, preventing double use in the final solve.
        """
        if not self.cfg.detection_probability:
            return []
        unclaimed = np.ones(len(self.ids), bool)
        unclaimed[direct] = False
        rows = np.flatnonzero(unclaimed)
        ids = self.ids[rows]
        if len(np.unique(ids)) < min_hits:
            return []
        z = self.z[rows]
        states = poses[ids]
        _, starts = np.unique(ids, return_index=True)
        candidates = []
        scores = []
        for kind in KINDS:
            points, valid = inverse(kind, z, states, self.bs)
            _, H, _, physical = _radio(kind, points, states, self.bs)
            valid &= physical
            # A noisy inverse ray can land outside the visibility radius even
            # when a different, in-range seed predicts this observation well.
            seed_ok = valid.copy()
            if kind == "SP" and self.cfg.scatterer_range is not None:
                seed_ok &= (
                    np.linalg.norm(points - states[:, : self.dim], axis=1)
                    <= self.cfg.scatterer_range
                )
            seeds = points[seed_ok]
            if not len(seeds):
                continue
            S = self.noise[rows] + H @ pose_cov[ids] @ H.swapaxes(-1, -2)
            W = np.linalg.inv(np.linalg.cholesky(S))
            predicted, _, ok = linearize(
                kind, seeds[:, None], states, self.bs, derivatives=False
            )
            if kind == "SP" and self.cfg.scatterer_range is not None:
                ok &= (
                    np.linalg.norm(seeds[:, None] - states[:, : self.dim], axis=-1)
                    <= self.cfg.scatterer_range
                )
            diff = (W @ residual(z, predicted)[..., None])[..., 0]
            d2 = np.sum(diff * diff, axis=-1)
            scores.append(np.where(ok & valid[None], np.maximum(0, self.cfg.gate - d2), 0))
            candidates.extend((kind, p) for p in seeds)
        if not scores:
            return []
        gain = np.vstack(scores)
        tracks = []
        while True:
            by_frame = np.maximum.reduceat(gain, starts, axis=1)
            support = (by_frame > 0).sum(axis=1)
            total = np.where(support >= min_hits, by_frame.sum(axis=1), 0)
            i = int(total.argmax())
            if not total[i]:
                break
            kind, point = candidates[i]
            ends = np.r_[starts[1:], len(rows)]
            hits = np.array(
                [
                    lo + np.argmax(gain[i, lo:hi])
                    for lo, hi in zip(starts, ends, strict=True)
                    if gain[i, lo:hi].max() > 0
                ]
            )
            tracks.append(_Track(kind, rows[hits], point))
            gain[:, hits] = 0
            gain[i] = 0
        return tracks


class _Problem:
    """Whitened radio residuals with unit Gaussian priors in scaled coordinates."""

    def __init__(self, lap, direct, tracks):
        self.lap = lap
        self.scales = np.array([lap.cfg.prior_std[KINDS.index(t.kind)] for t in tracks])
        self.groups = []
        if len(direct):
            self.groups.append(("BS", direct, None))
        for kind in KINDS:
            pairs = [(row, i) for i, t in enumerate(tracks) if t.kind == kind for row in t.rows]
            if pairs:
                rows, indices = np.array(pairs).T
                self.groups.append((kind, rows, indices))

    def unpack(self, x):
        lap = self.lap
        poses, jac = lap.trajectory(x)
        points = lap.bs + x[lap.width :].reshape(-1, lap.dim) * self.scales[:, None]
        return poses, jac, points

    def linearize(self, x):
        lap = self.lap
        poses, jac, points = self.unpack(x)
        increments = [x]
        matrices = [np.eye(len(x))]
        for kind, rows, idx in self.groups:
            frames = lap.ids[rows]
            z, hs, hl, valid = _radio(
                kind, None if idx is None else points[idx], poses[frames], lap.bs
            )
            if not valid.all():
                return None
            W = lap.white[rows]
            err = (W @ residual(z, lap.z[rows])[..., None])[..., 0]
            J = np.zeros((*err.shape, len(x)))
            J[:, :, : lap.width] = (W @ hs) @ jac[frames]
            if idx is not None:
                cols = lap.width + idx[:, None] * lap.dim + np.arange(lap.dim)
                J[
                    np.arange(len(idx))[:, None, None],
                    np.arange(z.shape[1])[None, :, None],
                    cols[:, None, :],
                ] = (W @ hl) * self.scales[idx, None, None]
            increments.append(err.ravel())
            matrices.append(J.reshape(err.size, len(x)))
        return np.concatenate(increments), np.vstack(matrices)

    def solve(self, x):
        """Damped Gauss–Newton. Reject invalid steps without dropping factors."""
        terms = self.linearize(x)
        if terms is None:
            raise ValueError("Invalid initial radio geometry")
        r, J = terms
        cost = initial = float(r @ r / 2)
        if not len(x):
            return x, np.empty((0, 0)), BundleStats(initial, cost, 0)
        damping = 1e-4
        iterations = 0
        converged = False
        for _ in range(50):
            gradient = J.T @ r
            if np.linalg.norm(gradient, np.inf) < 1e-7:
                converged = True
                break
            normal = J.T @ J
            diag = np.diag(normal)
            for _ in range(15):
                step = cho_solve(cho_factor(normal + np.diag(damping * diag)), gradient)
                trial = self.linearize(x - step)
                if trial is not None and (new_cost := float(trial[0] @ trial[0] / 2)) <= cost:
                    break
                damping *= 10
            else:
                break
            x = x - step
            r, J = trial
            iterations += 1
            damping = max(1e-12, damping / 3)
            improvement = cost - new_cost
            cost = new_cost
            if improvement <= 1e-8 * max(1.0, cost):
                converged = True
                break
        cov = cho_solve(cho_factor(J.T @ J), np.eye(len(x)))
        return x, symmetric(cov), BundleStats(initial, cost, iterations, converged)


class BundleAdjustment:
    """Offline radio SLAM from a prior, controls and unlabelled observations only."""

    def __init__(self, config: Config, *, min_hits=3):
        if not isinstance(min_hits, int) or min_hits < 2:
            raise ValueError("min_hits must be an integer of at least two")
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
        direct = lap.direct()
        x = np.zeros(lap.width)
        if len(direct) and lap.width:
            x, cov, _ = _Problem(lap, direct, []).solve(x)
        else:
            cov = np.eye(lap.width)
        states, J = lap.trajectory(x)
        tracks = lap.discover(states, J @ cov @ J.swapaxes(-1, -2), direct, self.min_hits)
        problem = _Problem(lap, direct, tracks)
        init = np.concatenate(
            [
                x,
                *[
                    (t.point - lap.bs) / scale
                    for t, scale in zip(tracks, problem.scales, strict=True)
                ],
            ]
        )
        init, cov, self.stats = problem.solve(init)
        poses, J, points = problem.unpack(init)
        pose_cov = J @ cov[: lap.width, : lap.width] @ J.swapaxes(-1, -2)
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
            cols = slice(lap.width + i * lap.dim, lap.width + (i + 1) * lap.dim)
            g = Gaussian(points[i], cov[cols, cols] * problem.scales[i] ** 2)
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
