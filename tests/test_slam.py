"""End-to-end SLAM invariants. Test observations have no true association fields."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.special import softmax
from scipy.stats import multivariate_normal

from radio_slam import BP_FILTERS, PARTICLE_FILTERS, Config, RadioSLAM, Scan, available_filters
from radio_slam.experiments.simulation import demo_config, score, simulate
from radio_slam.shared.geometry import measurement, move, residual, wrap
from radio_slam.shared.particles import guided_proposal, pose_moments, systematic


@pytest.mark.parametrize("name", PARTICLE_FILTERS)
def test_empty_scans_time_zero_gap_and_duplicate_rejection(name):
    config = demo_config(
        particles=5,
        filter_name=name,
        initial_time=2.0,
        process_std=(0.0,) * 5,
        scatterer_range=None,
    )
    slam = RadioSLAM(config, seed=2)
    prior = slam.particles.copy()
    initial = slam.step(Scan(100, 2.0, [], speed=55))
    np.testing.assert_array_equal(initial.particles, prior)
    np.testing.assert_allclose(initial.weights, 1 / 5)
    assert not initial.landmarks
    np.testing.assert_allclose(
        initial.log_likelihoods,
        np.log(1 - config.los_probability)
        - (
            0 if name in BP_FILTERS else config.detection_probability * sum(config.initial_mass)
        ),
    )
    later = slam.step(Scan(124, 2.3, [], speed=3.0, turn_rate=-0.2, climb_rate=1.0))
    np.testing.assert_allclose(later.particles, move(prior, 0.3, 3.0, -0.2, 1.0))
    assert later.frame_id == 124 and later.time_s == 2.3
    for invalid in (Scan(124, 3, []), Scan(123, 3, []), Scan(125, 2.3, []), Scan(128, 2, [])):
        with pytest.raises(ValueError):
            slam.step(invalid)
        np.testing.assert_array_equal(slam.particles, later.particles)
    with pytest.raises(ValueError):
        RadioSLAM(config).step(Scan(0, 1.9, []))


@pytest.mark.parametrize("name", PARTICLE_FILTERS)
def test_direct_path_posterior_matches_analytic_mixture_with_miss_and_clutter(name):
    cfg = demo_config(
        filter_name=name,
        particles=12,
        initial_candidates=1,
        motion_candidates=1,
        resample_ratio=0,
        initial_mass=(0, 0),
        birth_mass=(0, 0),
        gate=1e6,
    )
    slam = RadioSLAM(cfg, seed=4)
    z = measurement("BS", None, cfg.initial_mean, cfg.base_station)
    poses = slam.particles.copy()
    pd = cfg.los_probability
    for frame in range(2):
        before = slam.weights.copy()
        e = slam.step(Scan(frame, frame, [z]))
        values = measurement("BS", None, e.particles, cfg.base_station)
        direct = multivariate_normal.pdf(residual(z, values), cov=slam.noise)
        # GNN keeps the most likely joint assignment. The others marginalize.
        combine = np.maximum if name == "gnn-pmb" else np.add
        expected = combine((1 - pd) * cfg.clutter_density, pd * direct)
        # BP uses likelihood ratios with respect to the clutter density.
        scale = cfg.clutter_density if name in BP_FILTERS else 1.0
        np.testing.assert_allclose(np.exp(e.log_likelihoods) * scale, expected, rtol=1e-10)
        np.testing.assert_allclose(
            e.weights, before * expected / (before @ expected), atol=1e-12
        )
        assert not e.landmarks
        if not frame:
            np.testing.assert_array_equal(poses, e.particles)


@pytest.mark.parametrize("name", PARTICLE_FILTERS)
def test_reobserved_scatterer_corrects_pose_without_any_direct_path(name):
    c = Config(
        base_station=(0, 0, 4),
        initial_mean=(4, 1, 1, 0, 0),
        initial_std=(0,) * 5,
        particles=64,
        process_std=(0.4, 0, 0, 0, 0),
        filter_name=name,
        los_probability=0,
        initial_mass=(0, 6),
        birth_mass=(0, 0),
        resample_ratio=0,
    )
    slam = RadioSLAM(c, seed=1)
    first, second = [
        measurement("SP", (12, 17, 7), (x, 1, 1, 0, 0), c.base_station) for x in (4, 5)
    ]
    a = slam.step(Scan(0, 0, [first]))
    (landmark,) = a.landmarks
    assert landmark.best.kind == "SP"
    assert landmark.label == (0, 0)
    original = landmark.best.state.covariance.copy()
    b = slam.step(Scan(1, 1, [second]))
    assert len(b.landmarks) == 1 and b.landmarks[0].label == landmark.label
    assert abs(b.mean[0] - 5) < 0.6 * abs(np.mean(b.particles[:, 0]) - 5)
    np.testing.assert_array_equal(landmark.best.state.covariance, original)
    with pytest.raises(ValueError):
        landmark.best.state.mean[0] = 100


def test_guided_sampling_corrects_selection_and_supports_per_ray_noise():
    cfg = demo_config(
        filter_name="pmbm", particles=8, initial_candidates=6, motion_candidates=1
    )
    poses = np.random.default_rng(42).normal(cfg.initial_mean, cfg.initial_std, (48, 5))
    noise = np.diag(np.square(cfg.measurement_std))
    paths = measurement("BS", None, poses[[6, 33]], cfg.base_station)
    scan = Scan(21, 0, paths, covariance=[noise, noise / 2])
    selected, correction = guided_proposal(
        poses, scan, cfg, scan.covariance, np.random.default_rng(1), initial=True
    )
    direct = np.zeros(len(poses))
    for z, r in zip(paths, scan.covariance, strict=True):
        delta = residual(z, measurement("BS", None, poses, cfg.base_station))
        d = np.sum((delta @ np.linalg.inv(r)) * delta, axis=1)
        direct += multivariate_normal.pdf(delta, cov=r) * (d <= cfg.gate)
    density = cfg.clutter_density * (1 - cfg.los_probability) + cfg.los_probability * direct
    proposal = 0.9 * density / density.sum() + 0.1 / len(poses)
    indices = systematic(proposal, np.random.default_rng(1), cfg.particles)
    np.testing.assert_array_equal(selected, poses[indices])
    np.testing.assert_allclose(np.exp(correction), 1 / (len(poses) * proposal[indices]))
    slam = RadioSLAM(cfg, seed=42)
    e = slam.step(scan)
    np.testing.assert_allclose(
        e.weights, softmax(e.log_likelihoods + e.log_proposal_correction)
    )
    later = slam.step(Scan(22, 1, paths))
    np.testing.assert_array_equal(later.log_proposal_correction, 0)


def test_resampling_uses_one_snapshot_and_preserves_returned_posterior():
    cfg = demo_config(filter_name="pmbm", particles=24, resample_ratio=1)
    scans, _ = simulate(cfg, frames=2)
    slam = RadioSLAM(cfg, seed=2)
    first = slam.step(scans[0])
    assert first.ancestors is not None
    assert len(set(first.ancestors)) < cfg.particles
    np.testing.assert_array_equal(slam.particles, first.particles[first.ancestors])
    from scipy.stats import ncx2

    delta = first.particles[:, :3] - cfg.base_station
    nc = np.sum(delta**2, axis=1) / cfg.prior_std[1] ** 2
    visible = ncx2.cdf((cfg.scatterer_range / cfg.prior_std[1]) ** 2, 3, nc)
    expected = cfg.initial_mass[1] * (1 - cfg.detection_probability * visible)
    np.testing.assert_allclose(
        [p["SP"].weight for p in slam.poisson], expected[first.ancestors]
    )

    np.testing.assert_allclose(slam.weights, 1 / cfg.particles)
    np.testing.assert_allclose(first.mean[:3], first.weights @ first.particles[:, :3])
    original = first.particles.copy()
    old_maps = slam.maps
    ancestor = old_maps[0][0].tracks[0].best.state.mean.copy()
    slam.step(scans[1])
    np.testing.assert_array_equal(first.particles, original)
    np.testing.assert_array_equal(old_maps[0][0].tracks[0].best.state.mean, ancestor)


def test_circular_heading():
    poses = np.zeros((2, 5))
    poses[:, 3] = [-np.pi + 0.04, np.pi - 0.04]
    mean, cov = pose_moments(poses, np.array([0.5, 0.5]))
    assert abs(mean[3]) == pytest.approx(np.pi)
    assert cov[3, 3] == pytest.approx(0.04**2)


@pytest.mark.parametrize("name", available_filters())
def test_demo_does_not_consume_reference_and_scores_by_source_frame(name):
    c = demo_config(filter_name=name, particles=8)
    scans, truth = simulate(c, frames=3)
    assert tuple(truth.states) == (1, 2, 3) and scans[0].time_s == 0.5
    first = RadioSLAM(c, seed=5)
    estimates = [first.step(s) for s in scans]
    assert [r["frame_id"] for r in score(estimates, truth)] == [1, 2, 3]
    with pytest.raises(ValueError, match="frames"):
        score(estimates[1:], truth)
    with pytest.raises(ValueError, match="timestamp"):
        score([replace(estimates[0], time_s=0), *estimates[1:]], truth)
    for state in [*truth.states.values(), *truth.landmarks.values()]:
        state.fill(np.nan)
    second = RadioSLAM(c, seed=5)
    for expected, scan in zip(estimates, scans, strict=True):
        actual = second.step(scan)
        np.testing.assert_array_equal(actual.mean, expected.mean)
        np.testing.assert_array_equal(actual.weights, expected.weights)
        np.testing.assert_array_equal(
            [t.best.state.mean for t in actual.landmarks],
            [t.best.state.mean for t in expected.landmarks],
        )


@pytest.mark.parametrize("name", ["pmbm", *BP_FILTERS])
def test_fixed_height_replay_remains_supported(name):
    cfg = replace(
        demo_config(filter_name=name),
        initial_std=(2, 2, 0, 0.04, 2),
        process_std=(0.25, 0.25, 0, 0.005, 0.25),
    )
    scans, truth = simulate(cfg)
    slam = RadioSLAM(cfg, seed=123)
    estimates = [slam.step(s) for s in scans]
    rows = score(estimates, truth)
    assert [r["frame_id"] for r in rows] == list(range(1, 41))
    assert rows[-1]["time_s"] == 20
    assert 0 < np.sqrt(np.mean([r["position_m"] ** 2 for r in rows])) < 2.0
    assert rows[-1]["va_gospa_m"] < 6 and rows[-1]["sp_gospa_m"] < 6
    assert sorted(t.best.kind for t in estimates[-1].landmarks) == ["SP"] * 4 + ["VA"] * 4
    for e in estimates:
        assert e.weights.sum() == pytest.approx(1)
        assert 1 - 1e-9 <= e.effective_particles <= cfg.particles + 1e-9
        assert np.linalg.eigvalsh(e.covariance).min() >= -1e-10
        if name in BP_FILTERS:
            assert e.bp_association is not None
            assert e.converged
            np.testing.assert_array_equal(e.hypothesis_counts, 0)
        else:
            assert e.bp_association is None
            assert (
                1 <= min(e.hypothesis_counts) <= max(e.hypothesis_counts) <= cfg.max_hypotheses
            )
        for landmark in e.landmarks:
            assert 0 < landmark.existence <= 1
            assert sum(m.probability for m in landmark.modes) == pytest.approx(1)
            for mode in landmark.modes:
                assert np.linalg.eigvalsh(mode.state.covariance).min() >= -1e-10


@pytest.mark.parametrize("name", available_filters())
def test_vertical_motion_and_offset_base_station_are_observable(name):
    cfg = Config(
        filter_name=name,
        base_station=(3.0, -6.0, 25.0),
        initial_mean=(40.0, 20.0, 8.0, 0.45, 2.0),
        initial_std=(0.0, 0.0, 3.0, 0.0, 0.0),
        process_std=(0.0, 0.0, 0.1, 0.0, 0.0),
        initial_candidates=32,
        motion_candidates=8,
        initial_mass=(0.0, 0.0),
        birth_mass=(0.0, 0.0),
        particles=96,
    )
    slam = RadioSLAM(cfg, seed=10)
    truth = np.array([40.0, 20.0, 6.0, 0.45, 2.0])
    for frame in range(1, 6):
        truth = move(truth, 0.7, 2.0, -0.05, 0.8)
        obs = measurement("BS", None, truth, cfg.base_station)
        e = slam.step(Scan(frame, frame * 0.7, [obs], 2.0, -0.05, 0.8))
        assert abs(e.mean[2] - truth[2]) < 0.2
        assert e.covariance[2, 2] > 0
    assert e.mean[2] == pytest.approx(8.8, abs=0.2)


@pytest.mark.parametrize("name", PARTICLE_FILTERS)
def test_motion_proposal_samples_each_ancestor_and_corrects_weights(name):
    from radio_slam.shared.particles import map_guide

    cfg = demo_config(
        filter_name=name,
        particles=5,
        initial_candidates=4,
        motion_candidates=7,
        los_probability=0,
        resample_ratio=0,
    )
    slam = RadioSLAM(cfg, seed=97)
    scans, _ = simulate(cfg, seed=7, frames=2)
    a = slam.step(scans[0])
    assert not a.log_proposal_correction.any()
    scan = replace(scans[1], covariance=np.stack([slam.noise] * len(scans[1].measurements)))
    rng = np.random.default_rng()
    rng.bit_generator.state = slam.rng.bit_generator.state
    candidates = np.repeat(move(slam.particles, 0.5, scan.speed, scan.turn_rate), 7, axis=0)
    candidates += rng.normal(size=candidates.shape) * cfg.process_std * np.sqrt(0.5)
    candidates[:, 3] = wrap(candidates[:, 3])
    guide = map_guide(cfg, candidates, slam.proposal_tracks, scan, scan.covariance)
    assert guide.shape == (5, 7)
    assert np.max(np.ptp(guide, axis=1)) > 1.0
    q = 0.9 * softmax(guide, axis=1) + 0.1 / 7
    columns = (np.cumsum(q[:, :-1], axis=1) < rng.random((5, 1))).sum(axis=1)
    rows = np.arange(5)
    previous = slam.log_weights.copy()
    b = slam.step(scan)
    np.testing.assert_array_equal(b.particles, candidates[7 * rows + columns])
    np.testing.assert_allclose(np.exp(b.log_proposal_correction), 1 / (7 * q[rows, columns]))
    np.testing.assert_allclose(
        b.weights, softmax(previous + b.log_likelihoods + b.log_proposal_correction)
    )


@pytest.mark.parametrize("name", available_filters())
def test_reporting_threshold_never_changes_map_or_pose_recursion(name):
    cfg = demo_config(filter_name=name, particles=6, initial_candidates=4, motion_candidates=4)
    scans, _ = simulate(cfg, frames=5)
    low = RadioSLAM(replace(cfg, extraction_threshold=0.01), seed=22)
    high = RadioSLAM(replace(cfg, extraction_threshold=0.99), seed=22)
    for scan in scans:
        a, b = low.step(scan), high.step(scan)
        assert len(a.landmarks) >= len(b.landmarks)
        np.testing.assert_array_equal(a.mean, b.mean)
        np.testing.assert_array_equal(a.covariance, b.covariance)
        np.testing.assert_array_equal(a.particles, b.particles)
        np.testing.assert_array_equal(a.weights, b.weights)
        np.testing.assert_array_equal(a.hypothesis_counts, b.hypothesis_counts)


@pytest.mark.parametrize("name", available_filters())
def test_default_lap_estimates_noisy_height_and_all_landmarks(name):
    cfg = demo_config(filter_name=name)
    assert (
        min(cfg.initial_std) > 0 and min(cfg.process_std) > 0 and min(cfg.measurement_std) > 0
    )
    scans, truth = simulate(cfg)
    assert np.std([x[2] for x in truth.states.values()]) > 0
    slam = RadioSLAM(cfg, seed=123)
    estimates = [slam.step(s) for s in scans]
    rows = score(estimates, truth)
    assert [r["frame_id"] for r in rows] == list(range(1, 41))
    assert np.std([e.mean[2] for e in estimates]) > 0
    for e, row in zip(estimates, rows, strict=True):
        assert e.covariance[2, 2] > 0
        assert np.linalg.eigvalsh(e.covariance).min() >= -1e-10
        assert 0 <= row["height_m"] <= row["position_m"]
        assert row["height_m"] == abs(e.mean[2] - truth.states[e.frame_id][2])
        for track in e.landmarks:
            assert np.linalg.eigvalsh(track.best.state.covariance).min() > 0
    horizontal = np.array([e.mean[:2] - truth.states[e.frame_id][:2] for e in estimates])
    assert np.sqrt(np.mean(np.sum(horizontal**2, axis=1))) < 2.0
    assert np.sqrt(np.mean([r["height_m"] ** 2 for r in rows])) < cfg.initial_std[2]
    assert rows[-1]["va_gospa_m"] < 6 and rows[-1]["sp_gospa_m"] < 6
    assert sorted(t.best.kind for t in estimates[-1].landmarks) == ["SP"] * 4 + ["VA"] * 4
