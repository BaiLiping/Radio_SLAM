"""Bundle adjustment must use the same graph without changing incremental results."""

from dataclasses import replace

import numpy as np
import pytest

from radio_slam import Config, RadioSLAM, Scan
from radio_slam.experiments.simulation import demo_config, simulate

gtsam = pytest.importorskip("gtsam")


def test_requires_isam2_and_handles_no_data():
    with pytest.raises(ValueError, match="isam2"):
        RadioSLAM(demo_config(filter_name="pmbm")).bundle_adjust()
    assert RadioSLAM(demo_config()).bundle_adjust() == []


def test_offline_solution_matches_batch_oracle_and_never_mutates_online():
    cfg = demo_config()
    scans, _ = simulate(cfg, seed=7, frames=12)
    model = RadioSLAM(cfg)
    online = [model.step(s) for s in scans[:-1]]
    means = np.stack([e.mean for e in online])
    engine = model.engine
    graph = engine.getFactorsUnsafe()
    n = graph.size()
    start = engine.calculateEstimate()
    offline = model.bundle_adjust()
    stats = model.smoother.bundle_stats
    assert len(offline) == len(online)
    assert stats.initial_error == pytest.approx(graph.error(start))
    assert stats.final_error <= stats.initial_error and stats.iterations > 0
    assert not np.allclose(means[0], offline[0].mean)
    assert graph.size() == n and engine.calculateEstimate().equals(start, 1e-12)
    np.testing.assert_array_equal(np.stack([e.mean for e in online]), means)
    # Construct the same nonlinear least squares problem independently and
    # compare optimized states and marginal covariances, including landmarks.
    params = gtsam.LevenbergMarquardtParams()
    params.setRelativeErrorTol(1e-8)
    params.setAbsoluteErrorTol(1e-9)
    expected = gtsam.LevenbergMarquardtOptimizer(graph, start, params).optimize()
    marginals = gtsam.Marginals(graph, expected)
    track_keys = {track.label: key for key, track in model.smoother.tracks.items()}
    for k, (a, b) in enumerate(zip(online, offline, strict=True), 1):
        assert (a.frame_id, a.time_s, a.isam2_association) == (
            b.frame_id,
            b.time_s,
            b.isam2_association,
        )
        assert [x.label for x in a.landmarks] == [x.label for x in b.landmarks]
        key = gtsam.symbol("x", k)
        np.testing.assert_allclose(b.mean, expected.atVector(key), atol=1e-9)
        np.testing.assert_allclose(b.covariance, marginals.marginalCovariance(key), atol=1e-9)
        for t in b.landmarks:
            key = track_keys[t.label]
            np.testing.assert_allclose(t.best.state.mean, expected.atVector(key))
            np.testing.assert_allclose(
                t.best.state.covariance, marginals.marginalCovariance(key), atol=1e-9
            )
    assert not offline[0].landmarks and offline[-1].landmarks
    again = model.bundle_adjust()
    np.testing.assert_array_equal([x.mean for x in offline], [x.mean for x in again])
    # A subsequent step must be unaffected by the offline pass.
    other = RadioSLAM(cfg)
    for scan in scans:
        last = other.step(scan)
    after = model.step(scans[-1])
    np.testing.assert_allclose(after.mean, last.mean, atol=1e-10)
    assert model.smoother.bundle_stats is None


def test_fixed_pose_and_irregular_time_and_empty_scans():
    cfg = Config(
        base_station=(0.0, 0.0),
        measurement_std=(0.1, 0.01, 0.01),
        initial_mean=(3.0, 1.0, 0.4, 0.0),
        initial_std=(0.0, 0.0, 0.0, 0.0),
        process_std=(0.2, 0.2, 0.04, 0.0),
    )
    model = RadioSLAM(cfg)
    first = model.step(Scan(7, 0.0, [], planar=True))
    held = model.bundle_adjust()
    assert len(held) == 1 and model.smoother.bundle_stats.iterations == 0
    np.testing.assert_array_equal(held[0].mean, first.mean)
    np.testing.assert_array_equal(held[0].covariance, 0)
    second = model.step(Scan(42, 1.3, [], speed=3.0, turn_rate=0.4, planar=True))
    a, b = model.bundle_adjust()
    assert (a.frame_id, b.frame_id) == (7, 42)
    np.testing.assert_allclose(b.mean, second.mean)
    np.testing.assert_allclose(b.covariance, second.covariance)
    np.testing.assert_array_equal(b.covariance[-1], 0)


def test_deterministic_motion_carries_earlier_uncertainty():
    cfg = replace(demo_config(), process_std=(0.0, 0.0, 0.0, 0.0, 0.1))
    model = RadioSLAM(cfg)
    online = [model.step(Scan(i, i * 0.5, [], speed=3.0, turn_rate=0.2)) for i in [3, 5, 7]]
    for a, b in zip(online, model.bundle_adjust(), strict=True):
        np.testing.assert_allclose(a.mean, b.mean, atol=1e-10)
        np.testing.assert_allclose(a.covariance, b.covariance, atol=1e-10)
