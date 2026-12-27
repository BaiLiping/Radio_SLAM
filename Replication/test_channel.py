"""Numerical checks of the joint multipath OFDM bound."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from radio_slam.shared.geometry import measurement
from Replication.channel import (
    ENERGY_PER_TONE,
    FREQUENCIES,
    N0,
    PILOTS,
    _channel,
    _information,
    channel_covariance,
)


def test_pilot_energy_and_gain_model():
    assert PILOTS.shape == (16, 64)
    assert_allclose(np.sum(np.abs(PILOTS) ** 2, axis=1), 1.0)
    assert_allclose(ENERGY_PER_TONE * 16 * 64, 10 ** (-2.5) * 5.12e-6)
    assert_allclose(np.diff(FREQUENCIES), 3.125e6)
    assert_allclose(N0, 10 ** (-20.4))
    state = np.array([70.7285, 0, 0, np.pi / 2, 300.0])
    bs = np.array([0, 0, 40])
    landmarks = {"VA": [[200, 0, 40]], "SP": [[-99, 0, 10], [99, 0, 10]]}
    paths, gains = _channel(state, bs, landmarks, np.random.default_rng(42))
    assert_allclose(
        paths,
        [
            measurement("BS", None, state, bs),
            measurement("VA", [200, 0, 40], state, bs),
            measurement("SP", [99, 0, 10], state, bs),
        ],
    )
    # Independent distances in Eq. 45 of [52]. Clock bias is excluded.
    d2 = [70.7285**2 + 40**2, 129.2715**2 + 40**2, 28.2715**2 + 10**2]
    losses = np.array([1, 0.7, 50 / (4 * np.pi * (99**2 + 30**2))])
    assert_allclose(np.abs(gains) ** 2, (299792458 / 28e9 / (4 * np.pi)) ** 2 * losses / d2)


def _mean_signal(parameters, gains):
    """Direct sum from Eq. 3, independent of the analytic Jacobian and its factors."""

    def array(azimuth, elevation, n):
        i = np.arange(n) - (n - 1) / 2
        xy = np.cos(azimuth) * i + np.sin(azimuth) * i[:, None]
        return np.exp(-1j * np.pi * np.cos(elevation) * xy).ravel()

    y = np.zeros((64, 16, 16), dtype=complex)
    for (length, az_d, el_d, az_a, el_a, u, v), gain in zip(
        parameters.reshape(-1, 7), gains, strict=True
    ):
        f = (np.arange(64) - 31.5) * 200e6 / 64
        delay = np.exp(-2j * np.pi * f * length / 299792458.0)
        tx = PILOTS @ array(az_d, el_d, 8)
        rx = array(az_a, el_a, 4)
        y += gain * (1 + u + 1j * v) * np.einsum("s,n,r->snr", delay, tx, rx)
    return y.ravel()


def test_full_fim_matches_finite_differences():
    # Two nearby paths exercise non-negligible cross terms in every factor.
    z = np.array([[380.3, 0.23, -0.5, 1.4, 0.37], [380.9, 0.18, -0.32, 1.3, 0.45]])
    gains = np.array([1.2e-5 - 2e-6j, -3e-6 + 4e-6j])
    parameters = np.column_stack((z, np.zeros((2, 2)))).ravel()
    eps = 1e-5
    jac = np.stack(
        [
            (_mean_signal(parameters + h, gains) - _mean_signal(parameters - h, gains))
            / (2 * eps)
            for h in eps * np.eye(len(parameters))
        ]
    )
    exact = _information(z, gains)
    numeric = (jac.conj() @ jac.T).real * (10**-2.5 / 200e6) / 10**-20.4
    scales = np.sqrt(np.diag(exact))
    assert_allclose((exact - numeric) / np.outer(scales, scales), 0, atol=2e-8)
    assert np.linalg.norm(exact[:7, 7:]) > 0.05 * np.linalg.norm(exact[:7, :7])


def test_marginals_include_other_paths_and_gain_uncertainty():
    state = np.array([70.7285, 0, 0, np.pi / 2, 300])
    bs = np.array([0, 0, 40])
    landmarks = {
        "VA": [[200, 0, 40], [-200, 0, 40], [0, 200, 40], [0, -200, 40]],
        "SP": [[99, 0, 10], [-99, 0, 10], [0, 99, 10], [0, -99, 10]],
    }
    paths, gains = _channel(state, bs, landmarks, np.random.default_rng(42))
    fim = _information(paths, gains)
    inverse = np.linalg.inv(fim)
    assert_allclose(inverse @ fim, np.eye(42), atol=1e-10)
    cov = channel_covariance(state, bs, landmarks, np.random.default_rng(42))
    assert cov.shape == (6, 5, 5)
    assert np.all(np.linalg.eigvalsh(cov) > 0)
    assert_allclose(cov, cov.swapaxes(1, 2), atol=1e-14)
    assert_allclose(cov, [inverse[i : i + 5, i : i + 5] for i in range(0, 42, 7)], atol=1e-14)
    assert_array_equal(cov, channel_covariance(state, bs, landmarks, np.random.default_rng(42)))
    # Eliminating nuisances costs information. Ignoring the other paths also
    # understates uncertainty, particularly for the nearby VA and SP.
    isolated = np.linalg.inv(fim[7:14, 7:14])[:5, :5]
    assert np.trace(isolated) > np.trace(np.linalg.inv(fim[7:12, 7:12]))
    assert np.trace(cov[1]) > np.trace(isolated) * 1.001
    state[:2] = 50
    assert channel_covariance(state, bs, landmarks, np.random.default_rng(7)).shape == (5, 5, 5)
