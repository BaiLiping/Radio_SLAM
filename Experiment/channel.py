"""OFDM channel Fisher information for Ge et al. (2022), Eq. 3 and Sec. VII-A.

The paper specifies the array sizes, carrier, bandwidth, pilots' duration, power
and noise density. The following choices complete its unspecified signal model.

* Both arrays are centered horizontal square grids at half wavelength spacing,
  with the UE grid rotated by yaw through the public arrival angles. Use unit
  amplitude per antenna, equivalent to normalized steering vectors multiplied
  by sqrt(N_tx N_rx) in the channel. The receive combiner is the identity.
* Each symbol uses one unit-norm beam with independent uniform phases, drawn
  once with seed 529031, fixed across frames/trials, and shared across tones.
  Use equal energy per symbol and tone, centered frequency bins, no cyclic
  prefix, no beam squint, no Doppler and no receiver noise figure.
* Evaluate gain powers from Abu-Shaban et al. (2018), Eq. 45 [Ge ref. 52].
  Phases are uniform and independent per visible path and frame, drawn from a
  separate trial stream. Gains stay constant across a frame. Both quadratures
  are nuisance parameters. Use the 1/N0 information convention in [52] Eq. 10.
* All geometrically visible paths contribute before detection, including
  paths missed by the estimator. Invert their joint information matrix before
  retaining one marginal covariance per path for Eq. 4. The Scan model cannot
  represent between-path noise correlations.
"""

import numpy as np

from radio_slam.shared.geometry import linearize

C = 299_792_458.0
CARRIER = 28e9
SYMBOLS = 16
TONES = 64
SPACING = 200e6 / TONES
POWER = 10 ** ((5 - 30) / 10)
N0 = 10 ** ((-174 - 30) / 10)
ENERGY_PER_TONE = POWER / (SPACING * TONES)  # 16 symbols / spacing = 5.12 μs
FREQUENCIES = (np.arange(TONES) - (TONES - 1) / 2) * SPACING
PILOTS = np.exp(2j * np.pi * np.random.default_rng(529031).random((SYMBOLS, 64))) / 8


def _grid(side):
    axis = np.arange(side) - (side - 1) / 2
    return np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)


TX = _grid(8)
RX = _grid(4)


def _steering(angles, grid):
    """Array responses and derivatives in azimuth, elevation for all paths."""
    az, el = angles.T
    ca, sa = np.cos(az), np.sin(az)
    ce, se = np.cos(el), np.sin(el)
    xy = np.stack((ca, sa), axis=1)
    projection = -1j * np.pi * (xy @ grid.T)
    az_derivative = -1j * np.pi * (np.stack((-sa, ca), axis=1) @ grid.T)
    steering = np.exp(ce[:, None] * projection)
    return (
        steering,
        steering * ce[:, None] * az_derivative,
        -steering * se[:, None] * projection,
    )


def _information(paths, gains):
    """Real joint FIM in path-major order [m, AoD az/el, AoA az/el, Re, Im].

    Each derivative of the signal is a tensor product over tones, symbols and
    receive antennas. Multiply the three small Gram matrices elementwise to
    evaluate the full JᴴJ, including cross terms, without forming a tall J.
    Gain derivatives use local coordinates g = g0 (1 + u + jv) for conditioning.
    """
    tx, tx_az, tx_el = (a @ PILOTS.T for a in _steering(paths[:, 1:3], TX))
    rx, rx_az, rx_el = _steering(paths[:, 3:5], RX)
    slope = -2j * np.pi * FREQUENCIES / C
    delay = gains[:, None] * np.exp(paths[:, :1] * slope)

    def gram(*columns):
        factors = np.stack(columns, axis=1).reshape(7 * len(paths), -1)
        return factors.conj() @ factors.T

    product = gram(slope * delay, delay, delay, delay, delay, delay, 1j * delay)
    product *= gram(tx, tx_az, tx_el, tx, tx, tx, tx)
    product *= gram(rx, rx, rx, rx_az, rx_el, rx, rx)
    return (ENERGY_PER_TONE / N0) * (product.real + product.real.T) / 2


def _channel(state, bs, landmarks, rng):
    """Build the public paths and power gains in BS, VA, visible SP order."""
    va = np.asarray(landmarks["VA"], float).reshape(-1, 3)
    sp = np.asarray(landmarks["SP"], float).reshape(-1, 3)
    sp = sp[np.linalg.norm(sp - state[:3], axis=1) <= 50]
    # Keep VA visibility even on rare out-of-bounds trajectories, as in scenario.
    los, _, _ = linearize("BS", None, state, bs, derivatives=False)
    reflected, _, _ = linearize("VA", va, state, bs, derivatives=False)
    scattered, _, _ = linearize("SP", sp, state, bs, derivatives=False)
    paths = np.vstack((los, reflected, scattered))
    d = np.linalg.norm(np.vstack((bs, va, sp)) - state[:3], axis=1)
    power = (C / (4 * np.pi * CARRIER * d)) ** 2
    power[1 : 1 + len(va)] *= 0.7
    power[1 + len(va) :] *= 50 / (4 * np.pi * np.sum((sp - bs) ** 2, axis=1))
    phases = rng.uniform(-np.pi, np.pi, len(paths))
    return paths, np.sqrt(power) * np.exp(1j * phases)


def channel_covariance(state, bs, landmarks, rng):
    """Return one 5×5 marginal per visible path, range in metres, angles in radians."""
    paths, gains = _channel(np.asarray(state), np.asarray(bs), landmarks, rng)
    information = _information(paths, gains)
    # Normalize units before inversion. Fail explicitly for nonidentifiable
    # geometries instead of setting unobservable directions to zero variance.
    scale = np.sqrt(np.diag(information))
    scaled = information / np.outer(scale, scale)
    root = np.linalg.cholesky(scaled)
    inv_root = np.linalg.solve(root, np.diag(1 / scale))
    covariance = inv_root.T @ inv_root
    idx = np.arange(len(paths))[:, None] * 7 + np.arange(5)
    return covariance[idx[:, :, None], idx[:, None, :]]
