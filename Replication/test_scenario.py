"""Numerical checks for the paper-specific inputs, independent of the estimators."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from radio_slam.experiments.simulation import Reference
from radio_slam.model import Config, Scan
from radio_slam.shared.geometry import measurement, residual
from Replication.scenario import _path_variance, config, simulate


def test_prior_and_per_scan_variances():
    cfg = config()
    assert isinstance(cfg, Config)
    assert cfg.filter_name == "pmbm" and cfg.particles == 2000
    assert cfg.initial_candidates == cfg.motion_candidates == 1
    assert cfg.initial_time == 0
    assert cfg.initial_mean == (70.7285, 0, 0, np.pi / 2, 300)
    assert cfg.base_station == (0, 0, 40)
    assert cfg.los_probability == cfg.detection_probability == 0.9
    assert cfg.scatterer_range == 50
    assert cfg.clutter_density * 200 * 4 * np.pi**4 == pytest.approx(1.0)
    assert_allclose(np.square(cfg.initial_std), [0.3, 0.3, 0, 0.0052, 0.3])
    assert_allclose(0.5 * np.square(cfg.process_std), [0.2, 0.2, 0, 0.001, 0.2])
    assert config(scenario="fixed") == cfg
    src = config(scenario="source", particles=32)
    assert src.particles == 32
    assert_allclose(src.initial_std, [0.3, 0.3, 0, np.pi / 600, 0.3])
    assert_allclose(np.sqrt(0.5) * np.array(src.process_std), [0.2, 0.2, 0, np.pi / 900, 0.2])
    with pytest.raises(ValueError):
        simulate(1, "unknown")


def test_isolated_path_bounds_at_nominal_ue():
    # Nominal x-axis geometry. Evaluate the expected variances independently
    # using horizontal and vertical direction cosines of the two links.
    bs_dist = np.hypot(70.7285, 40)
    va_dist = np.hypot(200 - 70.7285, 40)
    sp_dist = np.hypot(99 - 70.7285, 10)
    bs_sp = np.hypot(99, 30)
    for kind, d, offset, z_tx, z_rx, expected in [
        (
            "BS",
            bs_dist,
            0,
            -40,
            40,
            [9.548236758e-5, 3.560213491e-6, 1.113127608e-5, 1.495289666e-5, 4.675135954e-5],
        ),
        (
            "VA",
            va_dist,
            200,
            -40,
            40,
            [3.782947312e-4, 1.171039724e-5, 1.223086636e-4, 4.918366840e-5, 5.136963873e-4],
        ),
        (
            "SP",
            sp_dist,
            bs_sp,
            -30,
            10,
            [3.497610634e-2, 1.078840946e-3, 1.174857790e-2, 4.669268666e-3, 3.732042377e-2],
        ),
    ]:
        tx_dist = bs_sp if kind == "SP" else d
        z = [0, 0, np.arcsin(z_tx / tx_dist), 0, np.arcsin(z_rx / d)]
        assert_allclose(_path_variance(z, kind, d, offset), expected, rtol=1e-8)


def test_paired_scans_and_truth():
    variable, truth = simulate(529032, "isolated")
    fixed, other = simulate(529032, "fixed")
    assert len(variable) == len(fixed) == 40
    assert isinstance(truth, Reference)
    assert list(truth.states) == list(range(1, 41))
    assert_allclose(truth.states[1], [70.44601438, 10.83817937, 0, 1.77842866, 300.18211933])
    assert_allclose(truth.states[40], [72.14696844, -12.24894508, 0, 1.71404839, 299.08530707])
    assert_array_equal(
        truth.landmarks["VA"], [[200, 0, 40], [-200, 0, 40], [0, 200, 40], [0, -200, 40]]
    )
    assert_array_equal(
        truth.landmarks["SP"], [[99, 0, 10], [-99, 0, 10], [0, 99, 10], [0, -99, 10]]
    )
    false_count = 0
    for frame, (a, b) in enumerate(zip(variable, fixed, strict=True), start=1):
        assert isinstance(a, Scan)
        assert a.frame_id == b.frame_id == frame
        assert a.time_s == b.time_s == truth.times[frame] == 0.5 * frame
        assert a.speed == 22.22 and a.turn_rate == np.pi / 10
        assert_array_equal(truth.states[frame], other.states[frame])
        assert truth.states[frame][2] == 0
        assert a.measurements.shape == b.measurements.shape
        assert a.covariance.shape == (len(a.measurements), 5, 5)
        assert np.all(np.linalg.eigvalsh(a.covariance) > 0)
        assert_allclose(b.covariance, np.diag([0.01, 0.0001, 0.0001, 0.0001, 0.0001]))
        false = a.measurements[np.all(a.measurements == b.measurements, axis=1)]
        false_count += len(false)
        assert np.all((false[:, 0] >= 300) & (false[:, 0] < 500))
        assert np.all(np.abs(false[:, [1, 3]]) <= np.pi)
        assert np.all(np.abs(false[:, [2, 4]]) <= np.pi / 2)
    assert false_count == 44

    # Check that the covariance was shuffled with its measurement, and the
    # same standardized BS residual was used for the fixed-noise first scan.
    los = measurement("BS", None, truth.states[1], config().base_station)
    idx = np.argmin(abs(fixed[0].measurements[:, 0] - los[0]))
    assert_allclose(
        residual(variable[0].measurements[idx], los)
        / np.sqrt(variable[0].covariance[idx].diagonal()),
        residual(fixed[0].measurements[idx], los) / np.sqrt(fixed[0].covariance.diagonal()),
        atol=1e-10,
    )


def test_joint_covariance_matches_whitened_random_draws():
    """Noise changes across the two bounds, but the paired random inputs do not."""
    scans, _ = simulate(529032, "joint")
    fixed, truth = simulate(529032, "fixed")
    los = measurement("BS", None, truth.states[1], config().base_station)
    idx = np.argmin(abs(fixed[0].measurements[:, 0] - los[0]))
    white = []
    for scan in (scans[0], fixed[0]):
        R = scan.covariance if scan.covariance.ndim == 2 else scan.covariance[idx]
        white.append(
            np.linalg.solve(np.linalg.cholesky(R), residual(scan.measurements[idx], los))
        )
    assert_allclose(*white, atol=1e-9)
    assert np.count_nonzero(scans[0].covariance[idx]) > 5
    for a, b in zip(scans, fixed, strict=True):
        assert a.measurements.shape == b.measurements.shape
        assert np.all(np.linalg.eigvalsh(a.covariance) > 0)
