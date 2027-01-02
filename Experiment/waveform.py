"""Physical scene and an OFDM observation simulator for Ge et al., Eqs. 1–4.

The signal is complex and includes all visible paths. Its local linearized
least-squares error is used to simulate Gaussian path estimates (Eq. 4).
This is a channel *error simulator*, not a blind delay/angle estimator.
"""

from dataclasses import dataclass

import numpy as np

from radio_slam.experiments.simulation import Reference
from radio_slam.model import Scan
from radio_slam.shared.geometry import wrap

from .channel import (
    CARRIER,
    ENERGY_PER_TONE,
    FREQUENCIES,
    N0,
    PILOTS,
    RX,
    TX,
    C,
    _information,
    _steering,
)

# Eq. 2 defines a reflector by a plane point and a unit normal. These are
# physical walls in metres. Only the derived image points enter the scorer.
BS = np.array([0.0, 0.0, 40.0])
SLOPE = -2j * np.pi * FREQUENCIES / C
NORMALS = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])
WALLS = 100 * NORMALS
SP = 99 * NORMALS + [0, 0, 10]
VA = BS - 2 * np.sum((BS - WALLS) * NORMALS, axis=1)[:, None] * NORMALS
INITIAL = np.array([70.7285, 0.0, 0.0, np.pi / 2, 300.0])
STEP_VARIANCE = np.array([0.2, 0.2, 0.0, 0.001, 0.2])
DT, SPEED, TURN, STEPS = 0.5, 22.22, np.pi / 10, 40


def propagate(state, innovation):
    """Eq. 63. Keep simulator dynamics independent of the tracking library."""
    a = state[3]
    b = a + DT * TURN
    increment = np.array(
        [
            SPEED / TURN * (np.sin(b) - np.sin(a)),
            SPEED / TURN * (np.cos(a) - np.cos(b)),
            0.0,
            DT * TURN,
            0.0,
        ]
    )
    next_state = state + increment + np.sqrt(STEP_VARIANCE) * innovation
    next_state[3] = wrap(next_state[3])
    return next_state


def _angles(direction):
    x, y, z = direction.T
    return np.column_stack((np.arctan2(y, x), np.arctan2(z, np.hypot(x, y))))


def rays(state):
    """Direct, plane-reflected, then visible point-scattered rays.

    Image-source construction for the incident and reflected directions also
    defines the analytic continuation on the far side of a wall. As in VII-A
    all four VAs stay visible on every generated trajectory.
    """
    ue = state[:3]
    inside = np.linalg.norm(SP - ue, axis=1) <= 50
    visible = SP[inside]
    incident = ue - VA
    departure = incident - 2 * np.sum(incident * NORMALS, axis=1)[:, None] * NORMALS
    tx = np.vstack((ue - BS, departure, visible - BS))
    rx = np.vstack((BS - ue, VA - ue, visible - ue))
    length = np.linalg.norm(rx, axis=1)
    first = np.linalg.norm(visible - BS, axis=1)
    # Reference [52], eq. 45. The clock contributes to delay, never to loss.
    power = (C / (4 * np.pi * CARRIER * length)) ** 2
    power[1:5] *= 0.7
    power[5:] *= 50 / (4 * np.pi * first**2)
    length[5:] += first
    gain = np.sqrt(power) * np.exp(2j * np.pi * length * CARRIER / C)
    z = np.column_stack((length + state[4], _angles(tx), _angles(rx)))
    z[:, 3] = wrap(z[:, 3] - state[3])
    return z, gain


@dataclass
class Observation:
    paths: np.ndarray
    gain: np.ndarray
    mean: np.ndarray
    received: np.ndarray
    error: np.ndarray
    covariance: np.ndarray

    @property
    def marginal(self):
        idx = 5 * np.arange(len(self.paths))[:, None] + np.arange(5)
        return self.covariance[idx[:, :, None], idx[:, None, :]]


def _pilot_grid(state, rng):
    """Synthesize the noisy pilot grid before any channel estimation."""
    z, gain = rays(state)
    tx = tuple(a @ PILOTS.T for a in _steering(z[:, 1:3], TX))
    rx = _steering(z[:, 3:], RX)
    amp = np.sqrt(ENERGY_PER_TONE) * gain[:, None] * np.exp(z[:, :1] * SLOPE)
    spatial = tx[0][:, :, None] * rx[0][:, None, :]
    mean = (amp.T @ spatial.reshape(len(z), -1)).reshape(len(SLOPE), len(PILOTS), len(RX))
    awgn = rng.standard_normal((*mean.shape, 2))
    received = mean + np.sqrt(N0) * (awgn[..., 0] + 1j * awgn[..., 1])
    return received, mean, z, gain, amp, spatial, tx, rx


def received_grids(seed):
    """Yield only the complex observations, using the same two streams as generate."""
    streams = np.random.SeedSequence(seed).spawn(6)
    motion, thermal = (np.random.default_rng(streams[i]) for i in (0, 5))
    state = INITIAL.copy()
    for _ in range(STEPS):
        state = propagate(state, motion.normal(size=5))
        yield _pilot_grid(state, thermal)[0]


def observe(state, rng):
    """Project the pilot noise onto the joint likelihood score.

    The real and imaginary thermal-noise quadratures each have variance N0,
    consistent with Re(J^H J)/N0 in reference [52], Eq. 10. Normalized gain
    increments are nuisance coordinates. The score approximation is local
    about the simulated rays, so no blind phase/delay ambiguity is resolved.
    """
    received, mean, z, gain, amp, spatial, transmit, receive = _pilot_grid(state, rng)
    tx, tx_az, tx_el = transmit
    rx, rx_az, rx_el = receive

    # Factor the tensor contractions, keeping the SAME complex residual for
    # every path. No dense 16384 x 7L Jacobian is needed.
    residual = (received - mean).reshape(len(SLOPE), -1)
    along = (amp.conj() @ residual).reshape(spatial.shape)
    delay = ((amp * SLOPE).conj() @ residual).reshape(spatial.shape)

    def inner(x, y):
        return np.sum(x.conj() * y, axis=(1, 2))

    base = inner(spatial, along)
    score = (
        np.column_stack(
            (
                inner(spatial, delay),
                inner(tx_az[:, :, None] * rx[:, None, :], along),
                inner(tx_el[:, :, None] * rx[:, None, :], along),
                inner(tx[:, :, None] * rx_az[:, None, :], along),
                inner(tx[:, :, None] * rx_el[:, None, :], along),
                base.real,
                base.imag,
            )
        ).real.ravel()
        / N0
    )
    fim = _information(z, gain)
    scale = np.sqrt(np.diag(fim))
    chol = np.linalg.cholesky(fim / np.outer(scale, scale))
    transform = np.linalg.solve(chol, np.diag(1 / scale))
    coords = np.flatnonzero(np.arange(len(score)) % 7 < 5)
    errors = transform[:, coords].T @ (transform @ score)
    cov = transform[:, coords].T @ transform[:, coords]
    return Observation(z, gain, mean, received, errors.reshape(-1, 5), cov)


def generate(seed, *, audit=None, example=None, signal_digest=None):
    """The channel simulator has no dependency on the estimator or its prior.

    Match every old trial's motion, detection, clutter, and permutation RNG
    draws. Use a distinct stream for the new thermal noise. Truth is returned
    only to the separate evaluator. Audit diagnostics never enter a scan.
    """
    motion, sensor, clutter, order, _, thermal = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(6)
    )
    state = INITIAL.copy()
    scans, states, times = [], {}, {}
    for k in range(1, STEPS + 1):
        state = propagate(state, motion.normal(size=5))
        states[k], times[k] = state, k * DT
        obs = observe(state, thermal)
        if signal_digest is not None:
            signal_digest.update(obs.received.astype("<c16", copy=False).tobytes())
        detected = sensor.random(len(obs.paths)) < 0.9
        # The previous generator consumed 5 normals per retained path here.
        sensor.normal(size=(detected.sum(), 5))
        measured = (obs.paths + obs.error)[detected]
        measured[:, [1, 3]] = wrap(measured[:, [1, 3]])
        count = clutter.poisson(1.0)
        false = clutter.uniform(
            [300, -np.pi, -np.pi / 2, -np.pi, -np.pi / 2],
            [500, np.pi, np.pi / 2, np.pi, np.pi / 2],
            (count, 5),
        )
        proxy = clutter.integers(len(obs.paths), size=count)
        values = np.vstack((measured, false))
        blocks = obs.marginal
        noise = np.concatenate((blocks[detected], blocks[proxy]))
        perm = order.permutation(len(values))
        scans.append(Scan(k, times[k], values[perm], SPEED, TURN, covariance=noise[perm]))
        if audit is not None:
            sigma = np.sqrt(np.diag(obs.covariance))
            corr = obs.covariance / np.outer(sigma, sigma)
            mask = np.arange(len(sigma)) // 5
            white = np.linalg.solve(np.linalg.cholesky(obs.covariance), obs.error.ravel())
            audit.append(
                [
                    len(detected),
                    detected.sum(),
                    count,
                    np.max(abs(corr[mask[:, None] != mask])),
                    white @ white,
                    np.mean(abs(obs.received - obs.mean) ** 2) / (2 * N0),
                    np.any(abs(state[:2]) > 100),
                ]
            )
        if example is not None and k == 1:
            example.update(
                vars(obs), detected=detected, permutation=perm, pilots=PILOTS, state=state
            )
    return scans, Reference(states, times, {"VA": VA.copy(), "SP": SP.copy()})
