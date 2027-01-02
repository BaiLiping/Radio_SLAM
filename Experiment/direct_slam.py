"""Direct-SLAM for the experiment's single-station MIMO pilot grids.

Uses UCSD's full-covariance messages and Bernoulli updates from
https://github.com/meyer-ucsd/CodeReleases/tree/main/Direct-SLAM .
The motion, array response, virtual-anchor proposals and joint Gaussian
prediction are specific to this experiment. No channel estimates enter here.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import block_diag
from scipy.special import softmax

from radio_slam.shared.geometry import linearize, move, wrap

from .channel import (
    CARRIER,
    ENERGY_PER_TONE,
    FREQUENCIES,
    N0,
    PILOTS,
    RX,
    SPACING,
    SYMBOLS,
    TONES,
    TX,
    C,
    _steering,
)

SLOPE = -2j * np.pi * FREQUENCIES / C
SCALE = np.sqrt(ENERGY_PER_TONE / (2 * N0)) * C / (4 * np.pi * CARRIER)
POSE = [0, 1, 3, 4]  # receiver height is fixed, as in the other waveform runs


def _geometry(x, bs):
    """Predict paths from a joint receiver and vertical-wall map hypothesis."""
    ue = np.insert(x[..., :4], 2, 0.0, axis=-1)
    direct = linearize("BS", None, ue, bs, derivatives=False)[0]
    xy = x[..., 4:].reshape(*x.shape[:-1], -1, 2)
    points = np.insert(xy, 2, bs[2], axis=-1)
    reflected = linearize("VA", points, ue[..., None, :], bs, derivatives=False)[0]
    return np.concatenate((direct[..., None, :], reflected), axis=-2)


def _atoms(x, bs):
    """Factor each complex steering vector and its derivatives over the three axes."""
    z = _geometry(x, bs)
    distance = z[:, 0] - x[3]
    rms = SCALE / distance
    rms[1:] *= np.sqrt(0.7)
    delay = rms[:, None] * np.exp(z[:, :1] * SLOPE)
    tx, ta, te = (a @ PILOTS.T for a in _steering(z[:, 1:3], TX))
    rx, ra, re = _steering(z[:, 3:5], RX)

    # Six columns per feature: the steering vector, then its derivatives
    # w.r.t. biased range, departure az/el and arrival az/el.
    def rows(*a):
        return np.stack(a, axis=1).reshape(-1, a[0].shape[1])

    factors = (
        rows(delay, delay * SLOPE, delay, delay, delay, delay),
        rows(tx, tx, ta, te, tx, tx),
        rows(rx, rx, rx, rx, ra, re),
    )
    step = 1e-5
    delta = step * np.eye(len(x))
    dz = _geometry(x + delta, bs) - _geometry(x - delta, bs)
    dz[..., [1, 3]] = wrap(dz[..., [1, 3]])
    jac = np.zeros((len(z), 6, len(x)))
    jac[:, 1:] = dz.transpose(1, 2, 0) / (2 * step)
    # Loss depends on physical distance, independently of clock bias.
    jac[:, 0] = -jac[:, 1] / distance[:, None]
    jac[:, 0, 3] = 0
    return factors, jac


def _project(x, bs, y):
    """Orthonormal coordinates spanning all current atoms and first derivatives.

    For the local linear model, the perpendicular observation contributes
    the same likelihood constant for every particle. Factorized Gram products
    avoid allocating a 16384 by 16384 covariance.
    """
    (d, t, r), jac = _atoms(x, bs)
    gram = (d.conj() @ d.T) * (t.conj() @ t.T) * (r.conj() @ r.T)
    spatial = (t[:, :, None] * r[:, None, :]).reshape(len(d), -1)
    matched = ((d.conj() @ y.reshape(TONES, -1)) * spatial.conj()).sum(axis=1)
    values, vectors = np.linalg.eigh(gram)
    keep = values > values[-1] * 1e-12
    root = np.sqrt(values[keep])
    transform = vectors[:, keep].conj().T
    z = (transform @ matched) / root
    basis = (root[:, None] * transform).reshape(len(root), -1, 6)
    return z, basis[:, :, 0], np.einsum("mfi,fij->mfj", basis, jac)


def _fit(x, prior, precision, bs, y):
    """Construct a local Gaussian proposal from the raw signal and motion prior."""
    for _ in range(10):
        z, h, dh = _project(x, bs, y)
        # Integrate out independent unit-variance complex gains. The Woodbury
        # identity leaves a solve with one row per physical or virtual anchor.
        inv = np.linalg.inv(np.eye(h.shape[1]) + h.conj().T @ h)
        gains = inv @ (h.conj().T @ z)
        residual = z - h @ gains
        jac = np.einsum("mfj,f->mj", dh, gains)
        white = jac - h @ (inv @ (h.conj().T @ jac))
        info = precision + 2 * (jac.conj().T @ white).real
        gradient = 2 * (jac.conj().T @ residual).real - precision @ (x - prior)
        step = np.linalg.solve(info, gradient)
        if step @ gradient < 1e-5:
            break
        x = x + step
    return x, np.linalg.inv(info)


def _start(prior, bs, y):
    """Search clock hypotheses around the motion prediction using the physical anchor."""
    (d, t, r), _ = _atoms(prior[:4], bs)
    offsets = np.arange(-4, 4.01, 0.25)
    spatial = np.outer(t[0], r[0]).ravel()
    matched = (d[0] * np.exp(offsets[:, None] * SLOPE)).conj() @ (
        y.reshape(TONES, -1) @ spatial.conj()
    )
    x = prior.copy()
    x[3] += offsets[np.argmax(abs(matched))]
    return x


def _birth(x, bs, y):
    """Search a polar grid of VA positions against the unmodelled pilot residual."""
    (d, t, r), _ = _atoms(x, bs)
    h = np.einsum("ft,fs,fr->tsrf", d[::6], t[::6], r[::6]).reshape(y.size, -1)
    inv = np.linalg.inv(np.eye(h.shape[1]) + h.conj().T @ h)
    gains = inv @ (h.conj().T @ y.ravel())
    residual = y - (h @ gains).reshape(y.shape)

    # Compute correlations for every range cell at once. All delay aliases
    # compete as separate physical locations through both array responses.
    n = 4 * TONES
    surface = np.fft.ifft(residual, n=n, axis=0, norm="forward")
    energy = np.sum(abs(surface) ** 2, axis=(1, 2)) / TONES
    direct = np.linalg.norm(np.r_[x[:2], 0] - bs)
    spacing = C / (SPACING * n)
    bins = np.arange(np.ceil((direct + x[3] + 1) / spacing), (direct + x[3] + 300) / spacing)
    bins = bins.astype(int)
    # Skip noise-only rows of the grid before evaluating the angular dimension.
    channels = SYMBOLS * len(RX)
    bins = bins[energy[bins % n] > channels + 4 * np.sqrt(channels)]
    if not len(bins):
        return None
    az = np.arange(128) * (2 * np.pi / 128)
    direction = np.stack((np.cos(az), np.sin(az)), axis=1)
    radius = np.sqrt((bins * spacing - x[3]) ** 2 - bs[2] ** 2)
    xy = x[:2] + radius[:, None, None] * direction
    va = np.insert(xy.reshape(-1, 2), 2, bs[2], axis=1)
    ray, _, valid = linearize("VA", va, np.insert(x[:4], 2, 0.0), bs, derivatives=False)
    tx = _steering(ray[:, 1:3], TX)[0] @ PILOTS.T
    rx = _steering(ray[:, 3:], RX)[0]
    spatial = (tx[:, :, None] * rx[:, None, :]).reshape(len(bins), len(az), -1)
    matched = (spatial.conj() @ surface[bins % n].reshape(len(bins), -1, 1))[..., 0]
    # Whiten each proposal in the covariance of the current features.
    # This matters when an aliased reflection overlaps the direct signal.
    distance = bins * spacing - x[3]
    rms = SCALE * np.sqrt(0.7) / distance
    delay = rms[:, None] * np.exp((bins * spacing)[:, None] * SLOPE)
    cross = (tx @ t[::6].conj().T) * (rx @ r[::6].conj().T)
    cross *= np.repeat(delay @ d[::6].conj().T, len(az), axis=0)
    q = TONES * rms[:, None] ** 2 * np.sum(abs(spatial) ** 2, axis=2)
    q -= ((cross.conj() @ inv) * cross).sum(1).real.reshape(q.shape)
    ratio = abs(matched * rms[:, None]) ** 2 / (1 + q) - np.log1p(q)
    score = np.where(valid, ratio.ravel(), 0)
    return va[score.argmax(), :2] if score.max() > 40 else None


@dataclass
class Frame:
    pose: np.ndarray
    virtual_anchors: np.ndarray
    existence: np.ndarray
    ess: float


class OFDMDirectSLAM:
    """Sequential direct receiver and virtual-anchor inference for the 28 GHz experiment."""

    def __init__(self, config, *, seed, particles=512):
        self.rng = np.random.default_rng(seed)
        self.particles = particles
        self.bs = np.array(config.base_station)
        self.state = np.array(config.initial_mean)[POSE]
        self.cov = np.diag(np.square(config.initial_std)[POSE])
        self.process = np.square(config.process_std)[POSE]
        self.existence = np.ones(1)

    def step(self, received, dt, speed, turn_rate):
        """Use only the noisy complex pilot grid, known controls and past posterior."""
        if (
            received.shape != (TONES, SYMBOLS, len(RX))
            or not np.iscomplexobj(received)
            or not np.isfinite(received).all()
        ):
            raise ValueError("Expected a finite complex 64 x 16 x 16 pilot grid")
        y = received / np.sqrt(2 * N0)
        prior = self.state.copy()
        prior[:4] = move(prior[:4], dt, speed, turn_rate)
        transition = np.eye(len(prior))
        transition[0, 2] = self.state[1] - prior[1]
        transition[1, 2] = prior[0] - self.state[0]
        cov = transition @ self.cov @ transition.T
        cov[:4, :4] += np.diag(dt * self.process)
        precision = np.linalg.inv(cov)
        x = _start(prior, self.bs, y)
        x[:4], _ = _fit(x[:4], prior[:4], np.linalg.inv(cov[:4, :4]), self.bs, y)
        predicted = self.existence * 0.999
        # Add one hypothesis at a time and recompute the joint residual.
        while True:
            x, proposal = _fit(x, prior, precision, self.bs, y)
            candidate = _birth(x, self.bs, y) if len(predicted) < 9 else None
            if candidate is None:
                break
            x = np.r_[x, candidate]
            prior = np.r_[prior, self.bs[:2]]
            precision = block_diag(precision, np.eye(2) / 150**2)
            predicted = np.r_[predicted, 1e-4]
        return self._update(x, proposal, prior, precision, predicted, y)

    def _update(self, x, proposal, prior, precision, predicted, y):
        """Use UCSD's signal likelihood and feature messages on the local subspace."""
        import torch
        from dslam.messages import feature_posterior, messages

        z, h, dh = _project(x, self.bs, y)
        standard = self.rng.standard_normal((self.particles, len(x)))
        offsets = standard @ np.linalg.cholesky(proposal).T
        samples = x + offsets
        response = h[:, None, :] + np.einsum("mfj,nj->mnf", dh, offsets)
        # Condition the joint position proposal on active features. The
        # separate Bernoulli update uses the survival and birth probabilities.
        active = torch.ones(len(predicted))
        weights = active.expand(self.particles, -1) / self.particles
        msg = messages(
            torch.as_tensor(response, dtype=torch.complex64),
            torch.as_tensor(z, dtype=torch.complex64),
            weights,
            active,
            torch.ones(1),
            torch.tensor(1.0),
            step=10,  # include reflected signals immediately, without PA-only warmup
        )
        existence = torch.tensor(predicted, dtype=torch.float32)
        post, _, _ = feature_posterior(msg.ratio, weights * existence, existence)
        # Correct the data-informed Gaussian proposal to avoid counting the
        # same grid twice in the joint pose and map posterior.
        diff = samples - prior
        correction = 0.5 * (
            np.sum(standard**2, axis=1) - np.sum((diff @ precision) * diff, axis=1)
        )
        mass = softmax(msg.agent.numpy() + correction)
        keep = post.numpy() > 0.5
        keep[0] = True
        self.existence = post.numpy()[keep]
        samples = samples[:, np.r_[np.ones(4, bool), np.repeat(keep[1:], 2)]]
        self.state = mass @ samples
        centered = samples - self.state
        self.cov = (centered.T * mass) @ centered
        self.state[2] = wrap(self.state[2])
        points = self.state[4:].reshape(-1, 2)
        return Frame(
            np.insert(self.state[:4], 2, 0.0),
            np.insert(points, 2, self.bs[2], axis=1),
            self.existence[1:],
            1 / (mass @ mass),
        )
