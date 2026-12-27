"""Independent signal, projection and paired-input checks for the OFDM simulator."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from radio_slam.shared.geometry import residual
from Replication import waveform
from Replication.channel import ENERGY_PER_TONE, N0, _channel
from Replication.scenario import simulate
from Replication.test_channel import _mean_signal


def test_complex_noise_projection_matches_dense_jacobian():
    # Include the closely spaced +x VA and SP, and both gain coordinates per path.
    obs = waveform.observe(waveform.INITIAL, np.random.default_rng(42))
    theta = np.column_stack((obs.paths, np.zeros((6, 2)))).ravel()

    def signal(parameters):
        return np.sqrt(ENERGY_PER_TONE) * _mean_signal(parameters, obs.gain)

    assert_allclose(obs.mean.ravel(), signal(theta), atol=1e-21, rtol=0)
    noise = obs.received - obs.mean
    quadratures = np.random.default_rng(42).standard_normal((64, 16, 16, 2))
    expected = np.sqrt(N0) * (quadratures[..., 0] + 1j * quadratures[..., 1])
    assert_allclose(noise, expected, atol=1e-23, rtol=0)

    eps = 1e-5
    jac = np.column_stack(
        [(signal(theta + h) - signal(theta - h)) / (2 * eps) for h in eps * np.eye(len(theta))]
    )
    score = (jac.conj().T @ noise.ravel()).real / N0
    information = (jac.conj().T @ jac).real / N0
    keep = np.arange(len(theta)) % 7 < 5
    error = np.linalg.solve(information, score)[keep]
    cov = np.linalg.inv(information)[keep][:, keep]
    # Normalize by the standard deviations so angles and metres have equal tolerance.
    sigma = np.sqrt(cov.diagonal())
    assert_allclose((obs.error.ravel() - error) / sigma, 0, atol=1e-7)
    assert_allclose((obs.covariance - cov) / np.outer(sigma, sigma), 0, atol=1e-7)
    assert_allclose(
        obs.marginal,
        [cov[i : i + 5, i : i + 5] for i in range(0, 30, 5)],
        atol=1e-10,
        rtol=1e-6,
    )


def test_no_thermal_noise_and_clock_offset():
    class NoNoise:
        def standard_normal(self, size):
            return np.zeros(size)

    obs = waveform.observe(waveform.INITIAL, NoNoise())
    assert_array_equal(obs.received, obs.mean)
    assert_array_equal(obs.error, np.zeros_like(obs.paths))
    assert np.all(np.linalg.eigvalsh(obs.covariance) > 0)
    shifted, gain = waveform.rays(waveform.INITIAL + [0, 0, 0, 0, 50])
    assert_allclose(shifted, obs.paths + [50, 0, 0, 0, 0])
    assert_array_equal(gain, obs.gain)


def test_joint_simulator_pairing(monkeypatch):
    seed = 529032
    old, truth = simulate(seed, "joint")
    frames = []
    observe = waveform.observe

    def record(state, rng):
        frames.append(observe(state, rng))
        return frames[-1]

    monkeypatch.setattr(waveform, "observe", record)
    scans, reference = waveform.generate(seed)
    assert len(scans) == 40
    for kind in ("VA", "SP"):
        assert_array_equal(reference.landmarks[kind], truth.landmarks[kind])
    # Replay the legacy random draws to identify rows and clutter covariance proxies.
    _, sensor, false_rng, order, phases = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5)
    )
    clutter = 0
    for k, (a, b, obs) in enumerate(zip(old, scans, frames, strict=True), 1):
        assert a.frame_id == b.frame_id == k
        assert a.time_s == b.time_s == truth.times[k] == reference.times[k]
        assert (a.speed, a.turn_rate) == (b.speed, b.turn_rate)
        assert_allclose(reference.states[k], truth.states[k], atol=1e-12, rtol=0)
        paths, gains = _channel(truth.states[k], waveform.BS, truth.landmarks, phases)
        assert_allclose(residual(obs.paths, paths), 0, atol=1e-12)
        assert_allclose(abs(obs.gain), abs(gains), rtol=1e-12)
        detected = sensor.random(len(paths)) < 0.9
        white = sensor.normal(size=(detected.sum(), 5))
        assert a.measurements.shape == b.measurements.shape
        inverse = np.argsort(order.permutation(len(a.measurements)))
        hits, false = inverse[: len(white)], inverse[len(white) :]
        legacy_error = (np.linalg.cholesky(a.covariance[hits]) @ white[..., None])[..., 0]
        assert_allclose(
            residual(a.measurements[hits], paths[detected] + legacy_error), 0, atol=1e-12
        )
        assert_allclose(
            residual(b.measurements[hits], (obs.paths + obs.error)[detected]), 0, atol=1e-12
        )
        assert_array_equal(b.covariance[hits], obs.marginal[detected])
        assert_array_equal(a.measurements[false], b.measurements[false])
        assert len(false) == false_rng.poisson(1.0)
        false_rng.random((len(false), 5))  # clutter coordinates
        proxies = false_rng.integers(len(paths), size=len(false))
        assert_array_equal(b.covariance[false], obs.marginal[proxies])
        clutter += len(false)
    assert clutter == 44
