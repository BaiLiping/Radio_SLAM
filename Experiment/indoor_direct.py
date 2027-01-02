"""Direct-SLAM adaptation for one swept TX/RX pair on the Tampere 60 GHz survey.

Beam pairs have unknown relative RF phase. Marginalize an independent
complex gain for each beam pair using the rank-one Direct-SLAM likelihood.
Only complex PRS profiles and radio metadata enter the signal model.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.special import logsumexp, softmax

from radio_slam.shared.geometry import linearize, move, wrap
from radio_slam.shared.particles import pose_moments, systematic

WIDTHS = np.deg2rad([12.8, 8.6])  # RX, TX power-pattern FWHM
PILOT_TONES = 1584
BETA = 0.9
N_PARTICLES = 2048
N_VA = 512


def projections(iq, taps, distances):
    """Match the complex PRS pulses, including fractional delay and subcarrier phase."""
    m = np.arange(len(taps))
    offset = (distances - taps[0]) / (taps[1] - taps[0])
    delta = m[:, None] - offset
    # The occupied tones run from -792 through 791. Up to a common phase
    # the pulse is the finite Dirichlet kernel, centered on the proposed delay.
    phase = np.exp(1j * np.pi * (1 - 1 / PILOT_TONES) * m)
    pulses = phase[:, None] * np.sinc(delta) / np.sinc(delta / PILOT_TONES)
    pulses /= np.linalg.norm(pulses, axis=0)
    return iq @ pulses.conj().astype(iq.dtype)


@lru_cache(maxsize=1)
def _beam_plan(tx_values, rx_values):
    """Reuse the beam geometry and likelihood normalizer across positions."""
    tx, rx = np.asarray(tx_values), np.asarray(rx_values)
    # The RX sweep spans slightly more than 360 degrees. Accumulate all
    # physical beam pointings on one circular grid, including the overlap.
    step_size = np.array([2 * np.pi / len(rx), (tx[0] - tx[-1]) / (len(tx) - 1)])
    origin = np.array([rx[0], tx[0]])
    sigma = WIDTHS / np.sqrt(8 * np.log(2))
    kernels = []
    for angles, std, step in zip((rx, tx), sigma, step_size, strict=True):
        centers = angles[0] - step * np.arange(len(angles))
        gap = wrap(angles[None, :] - centers[:, None]) / std
        kernels.append(np.exp(-0.5 * gap**2))
    r, t = kernels
    nr, nt = len(rx), len(tx)
    # Sum the log determinant using log(1-g) = -sum(g**m/m).
    # Separability avoids constructing a beam-by-beam response matrix.
    cost = np.zeros((nr, nt))
    rp, tp = r.copy(), t.copy()
    for m in range(1, 81):
        cost -= (BETA**m / m) * np.outer(rp.sum(axis=1), tp.sum(axis=1))
        rp *= r
        tp *= t
    area = r.sum(axis=1) * t.sum(axis=1).max()
    return (
        origin,
        step_size,
        r.astype(np.float32),
        t.astype(np.float32),
        cost.astype(np.float32),
        area.astype(np.float32),
    )


class BeamLikelihood:
    """Continuous range and two bearing arguments for predicted geometry.

    For unit pulse a and gain variance v in noise units, UCSD's single-feature
    log likelihood ratio is beta |a^H y|^2 + log(1-beta), beta=v/(1+v).
    A separable angular kernel for beta lets all 31,752 beams contribute
    without a covariance matrix over the full sweep.
    """

    def __init__(self, iq, taps, tx, rx, tx_yaw):
        if (
            iq.shape != (252, 126, 64)
            or not np.iscomplexobj(iq)
            or not np.isfinite(iq).all()
            or tx.shape != (126,)
            or rx.shape != (252,)
            or taps.shape != (64,)
            or not all(np.isfinite(v).all() for v in (tx, rx, taps))
            or not np.all(np.diff(tx) < 0)
            or not np.all(np.diff(rx) < 0)
            or not np.allclose(np.diff(taps), taps[1] - taps[0])
            or taps[1] <= taps[0]
        ):
            raise ValueError("Invalid 60 GHz sweep or calibration axes")
        self.tx_yaw = tx_yaw
        self.delta = (taps[1] - taps[0]) / 4
        distances = np.arange(0.0, 32.0, self.delta)
        # Temper exceptionally strong beams and normalize each sweep to
        # limit sidelobe influence when the true beam codebook is unknown.
        energy = np.sum(abs(iq) ** 2, axis=-1)
        scale = np.sqrt(np.maximum(energy, 1.0) * np.maximum(energy.max(), 1.0)) / 48
        power = abs(projections(iq, taps, distances)) ** 2 / np.maximum(scale[:, :, None], 1.0)
        self.origin, self.step, r, t, cost, area = _beam_plan(tuple(tx), tuple(rx))
        nr, nt, nd = power.shape
        smooth = t @ power
        smooth = (r @ smooth.reshape(nr, -1)).reshape(nr, nt, nd)
        # One effective observation per beam footprint, tapering at TX edges.
        self.grid = (BETA * smooth + cost[:, :, None]) / area[:, None, None]

    def __call__(self, z):
        length, departure, arrival = np.moveaxis(z, -1, 0)
        rx = ((self.origin[0] - arrival) % (2 * np.pi)) / self.step[0]
        tx = (self.origin[1] - wrap(departure - self.tx_yaw)) / self.step[1]
        q = np.stack(np.broadcast_arrays(rx, tx, length / self.delta))
        valid = (
            (tx >= 0)
            & (tx <= self.grid.shape[1] - 1)
            & (length >= 0)
            & (length / self.delta < self.grid.shape[2] - 1)
        )
        value = map_coordinates(self.grid, q.reshape(3, -1), order=1, mode="grid-wrap").reshape(
            length.shape
        )
        return np.where(valid, value, -1.2)


def geometry(poses, bs, points=None):
    """Only forward ray predictions from receiver and virtual anchor hypotheses."""
    z, _, valid = linearize(
        "BS" if points is None else "VA", points, poses, bs, derivatives=False
    )
    return z, valid


def candidates(field, pose, bs, existing):
    """Search virtual-anchor coordinates directly, without estimating channel paths."""
    direct, _ = geometry(pose, bs)
    r = np.arange(direct[0] + 0.5, 31.0, field.delta)
    a = np.arange(-180, 180, 1.0) * np.pi / 180
    xy = pose[:2] + r[:, None, None] * np.column_stack((np.cos(a), np.sin(a)))
    z, valid = geometry(pose, bs, xy)
    score = np.where(valid, field(z), -np.inf)

    # Suppress duplicate hypotheses predicting the same received waveform.
    def suppress(v):
        nearby = (
            (abs(z[..., 0] - v[0]) < 1.6)
            & (abs(wrap(z[..., 1] - v[1])) < 2 * WIDTHS[1])
            & (abs(wrap(z[..., 2] - v[2])) < 2 * WIDTHS[0])
        )
        score[nearby] = -np.inf

    suppress(direct)
    for point in existing:
        suppress(geometry(pose, bs, point)[0])
    found = []
    while len(found) < 8 and score.size and score.max() > 5:
        idx = np.unravel_index(score.argmax(), score.shape)
        found.append((xy[idx], score[idx]))
        suppress(z[idx])
    return found


@dataclass
class Anchor:
    label: int
    mass: float
    cloud: np.ndarray

    @property
    def mean(self):
        return self.cloud.mean(axis=0)


def _distinct(tracks, pose, bs, resolution):
    """Keep one VA per spatial resolution cell or unresolved radio response."""
    kept = []
    observations = [geometry(pose, bs)[0]]
    for track in sorted(tracks, key=lambda a: (-a.mass, a.label)):
        z, _ = geometry(pose, bs, track.mean)
        diffs = np.abs(wrap(np.array(observations)[:, 1:] - z[1:]))
        same_beam = (diffs < WIDTHS[::-1]).all(axis=1)
        same_range = abs(np.array(observations)[:, 0] - z[0]) < resolution
        if np.any(same_range & same_beam):
            continue
        if any(np.linalg.norm(t.mean - track.mean) < resolution for t in kept):
            continue
        kept.append(track)
        observations.append(z)
    return sorted(kept, key=lambda a: a.label)


def _visible_ratio(log_ratio, visibility):
    """Integrate over a possible blockage independently of landmark survival."""
    return np.logaddexp(np.log1p(-visibility), np.log(visibility) + log_ratio)


def _reflection(field, poses, points, bs):
    z, ok = geometry(poses, bs, points)
    return _visible_ratio(np.where(ok, field(z), -np.inf), 0.65)


def _probabilities(ratios, existence):
    """UCSD's log-odds and conditional particle update, with PA in column zero."""
    import torch
    from dslam.messages import feature_posterior

    prior = torch.as_tensor(existence, dtype=torch.float64)
    score = torch.as_tensor(np.column_stack(ratios))
    weights = prior.expand_as(score) / len(score)
    post, conditional, _ = feature_posterior(score, weights, prior)
    return post.numpy(), conditional.numpy()


class IndoorDirectSLAM:
    """Sequential BP using independent receiver and static VA particle beliefs."""

    def __init__(self, station, initial_pose, *, seed=123, mapping=True):
        self.bs = np.asarray(station)
        self.rng = np.random.default_rng(seed)
        self.map_rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
        self.poses = np.tile(np.r_[initial_pose, 0.0], (N_PARTICLES, 1))
        self.vel = np.zeros((N_PARTICLES, 2))
        self.tracks = []
        self.label = 0
        self.mapping = mapping
        self.frame = 0

    def _predict(self, control):
        if not self.frame:
            return
        if control is not None:
            speed, lateral, turn = control
            self.poses = move(self.poses, 1.0, speed, turn, lateral_speed=lateral)
        else:
            # One unit per sweep. No directions or step lengths are read
            # from the trajectory in this branch.
            self.vel = 0.90 * self.vel + self.rng.normal(
                0, 0.40 if self.frame == 1 else 0.20, self.vel.shape
            )
            self.poses[:, :2] += self.vel
        self.poses[:, :3] += self.rng.normal(size=(N_PARTICLES, 3)) * [
            0.05,
            0.05,
            np.deg2rad(1),
        ]
        self.poses[:, 2] = wrap(self.poses[:, 2])

    def step(self, field, control=None):
        """Update from one sweep. Only past map beliefs may influence the pose."""
        self._predict(control)
        rng = self.map_rng
        poses = self.poses
        pa = field(geometry(poses, self.bs)[0])
        total = _visible_ratio(pa, 0.8)
        prior = [1.0]
        incoming = []
        for track in self.tracks:
            track.cloud += rng.normal(0, 0.02, track.cloud.shape)
            points = track.cloud[rng.choice(len(track.cloud), 12, replace=False)]
            lf = _reflection(field, poses[:, None], points, self.bs)
            mass = 0.98 * track.mass
            prior.append(mass)
            incoming.append(_visible_ratio(logsumexp(lf, axis=1) - np.log(len(points)), mass))
            total += incoming[-1]
        weights = softmax(total)
        mean, cov = pose_moments(poses, weights)
        # Exclude each VA's own incoming message for its position update.
        # Integrate the likelihood over a sample from the other pose evidence.
        ratios = [np.zeros(N_VA)]
        for track, msg in zip(self.tracks, incoming, strict=True):
            group = poses[systematic(softmax(total - msg), rng, 16)]
            lf = _reflection(field, group[:, None], track.cloud, self.bs)
            ratios.append(logsumexp(lf, axis=0) - np.log(len(group)))
        if self.mapping:
            present = [a.mean for a in self.tracks if a.mass > 0.25]
            for xy, _ in candidates(field, mean, self.bs, present):
                # Initialize along and across the predicted incident ray.
                distance = np.linalg.norm(xy - mean[:2])
                unit = (xy - mean[:2]) / distance
                spread = np.array([0.35, distance * 0.06])
                axes = np.stack((unit, [-unit[1], unit[0]]))
                cloud = xy + (rng.normal(size=(N_VA, 2)) * spread) @ axes
                self.label += 1
                self.tracks.append(Anchor(self.label, 0.0, cloud))
                prior.append(0.001)
                ratios.append(_reflection(field, mean, cloud, self.bs))
        if self.tracks:
            post, conditional = _probabilities(ratios, prior)
            survivors = []
            for j, track in enumerate(self.tracks, 1):
                if post[j] < 0.04:
                    continue
                track.mass = float(post[j])
                track.cloud = track.cloud[systematic(conditional[:, j], rng)]
                survivors.append(track)
            self.tracks = _distinct(survivors, mean, self.bs, 4 * field.delta)
        keep = systematic(weights, self.rng)
        self.poses = poses[keep]
        self.vel = self.vel[keep]
        self.frame += 1
        return dict(
            pose=mean[:3].tolist(),
            xy_std_m=float(np.sqrt(cov[0, 0] + cov[1, 1])),
            ess=float(1 / (weights @ weights)),
            va=[
                dict(label=t.label, xy=t.mean.tolist(), existence=t.mass)
                for t in self.tracks
                if t.mass > 0.5
            ],
        )
