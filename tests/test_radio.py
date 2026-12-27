"""Radio likelihoods, including normalization across competing UE poses."""

import numpy as np
import pytest
from rfs_filters import PMBParameters
from rfs_filters.util.gaussian import Gaussian
from scipy.stats import multivariate_normal

from radio_slam import Scan
from radio_slam.experiments.simulation import demo_config
from radio_slam.pmbm_slam import poisson, tracks
from radio_slam.shared import likelihoods
from radio_slam.shared.geometry import linearize, measurement

BS = np.array([4.0, -6.0, 25.0])
UE = np.array([39.0, 22.0, 4.0, 0.6, -7.0])
SP = np.array([-60.0, 82.0, 18.0])
R = np.diag([0.04, 0.0002, 0.0003, 0.0002, 0.0003])
R[1, 3] = R[3, 1] = -0.0001


def test_poisson_mass_and_geometry_use_the_installed_spatial_model():
    config = demo_config(initial_mass=(3.0, 0.0), birth_mass=(0.25, 0.1))
    models = poisson.spatial_models(config)
    assert models["VA"].dimensions == 3
    first = poisson.predict_poisson(models, {}, True)
    assert list(first) == ["VA"]
    assert first["VA"].weight == 3.0
    np.testing.assert_array_equal(first["VA"].state.mean, config.base_station)
    np.testing.assert_array_equal(
        first["VA"].state.covariance, np.eye(3) * config.prior_std[0] ** 2
    )
    missed = poisson.thin_poisson(models, first, PMBParameters())
    assert missed["VA"].weight == pytest.approx(0.3)
    second = poisson.predict_poisson(models, missed, False)
    assert second["VA"].weight == pytest.approx(0.25 + 0.3 * config.survival_probability)
    assert second["SP"].weight == pytest.approx(0.1)


def test_laplace_fit_integral_recovers_exact_linear_gaussian_limit(monkeypatch):
    prior = Gaussian(np.array([1.0, 2.0, 3.0]), np.diag([2.0, 3.0, 1.0]))
    h = np.array([[1.0, 0, 0], [0, 0.1, 0], [0, 0, 0.1], [0.02, 0.05, 0], [0.05, 0, 0.1]])
    z = np.array([[2.0, 0.21, 0.29, 0.15, 0.41], [0.0, 0.18, 0.34, 0.08, 0.27]])
    noise = np.stack((R, 1.5 * R))

    def seed(kind, observations, ue, bs):
        shape = (len(ue), len(observations))
        return np.zeros((*shape, 3)), np.ones(shape, bool)

    def linear(kind, points, ue, bs):
        shape = points.shape[:-1]
        return points @ h.T, np.broadcast_to(h, (*shape, 5, 3)), np.ones(shape, bool)

    monkeypatch.setattr(likelihoods, "inverse", seed)
    monkeypatch.setattr(likelihoods, "linearize", linear)
    densities, means, covs, _ = likelihoods._fit_birth("SP", prior, UE[None], z, BS, noise)
    for j in range(len(z)):
        S = h @ prior.covariance @ h.T + noise[j]
        gain = prior.covariance @ h.T @ np.linalg.inv(S)
        expected = multivariate_normal.pdf(z[j], mean=h @ prior.mean, cov=S)
        assert densities[0, j] == pytest.approx(expected, rel=1e-10)
        np.testing.assert_allclose(means[0, j], prior.mean + gain @ (z[j] - h @ prior.mean))
        np.testing.assert_allclose(
            covs[0, j], prior.covariance - gain @ h @ prior.covariance, atol=1e-12
        )


def test_first_detection_has_normalized_marks_and_existence():
    cfg = demo_config(scatterer_range=None)
    pose = np.asarray(cfg.initial_mean)
    z = measurement("SP", SP, pose, cfg.base_station)
    scan = Scan(17, 0, [z, [-150, 0, 0, 0, 0]])
    priors = poisson.predict_poisson(poisson.spatial_models(cfg), {}, True)
    total, new = poisson.first_detections(cfg, [priors], pose[None], scan, R)
    assert total[0, 1] == cfg.clutter_density
    assert list(new[0]) == [0]
    track = new[0][0]
    assert track.label == (17, 0)
    assert track.existence == pytest.approx(1 - cfg.clutter_density / total[0, 0])
    assert track.existence > 0.9
    assert sum(m.probability for m in track.modes) == pytest.approx(1)
    assert track.best.kind == "SP"
    assert np.linalg.norm(track.best.state.mean - SP) < 0.1
    assert np.linalg.eigvalsh(track.best.state.covariance).min() > 0
    assert not track.best.state.mean.flags.writeable


@pytest.mark.parametrize("per_path", [False, True])
def test_repeat_hits_against_gaussian_integral_and_conditional(per_path):
    p = np.diag([0.2, 0.4, 0.3])
    z, h, _ = linearize("SP", SP, UE, BS)
    offset = np.array([0.12, -0.008, 0.001, 0.007, -0.015])
    observed = np.stack((z + offset, z + offset, z + [20, 0, 0, 0, 0]))
    observed[1, 1] += 2 * np.pi
    noise = np.stack((R, R * 2, R)) if per_path else R
    scan = Scan(0, 0, observed, covariance=noise)
    rows, cols, density, means, covs = likelihoods.gaussian_hits(
        "SP", SP[None], p[None], UE[None], scan, BS, noise, 25
    )
    np.testing.assert_array_equal(rows, [0, 0])
    np.testing.assert_array_equal(cols, [0, 1])
    for j in cols:
        S = h @ p @ h.T + (noise[j] if per_path else noise)
        gain = p @ h.T @ np.linalg.inv(S)
        assert density[j] == pytest.approx(multivariate_normal.pdf(offset, cov=S), rel=1e-10)
        np.testing.assert_allclose(means[j], SP + gain @ offset)
        np.testing.assert_allclose(covs[j], p - gain @ h @ p)


def test_scatterer_visibility_uses_3d_distance_and_conditions_mark_probabilities():
    from radio_slam import Landmark, Mode

    cfg = demo_config(scatterer_range=50.0)
    pose = np.zeros(5)
    sp = Mode("SP", 1.0, Gaussian(np.array([30.0, 0.0, 40.0]), np.eye(3)))
    track = Landmark((2, 0), 0.8, (sp,))
    r = track.existence * cfg.survival_probability
    miss, _, visible, _ = tracks._predict_track(track, cfg, pose)
    assert visible == (True,)
    assert miss == pytest.approx(1 - r * cfg.detection_probability)
    pose[2] = -0.01
    miss, missed, visible, _ = tracks._predict_track(track, cfg, pose)
    assert visible == (False,)
    assert miss == pytest.approx(1)
    assert missed.existence == pytest.approx(r)
    mixed = Landmark((2, 1), 0.8, (Mode("SP", 0.6, sp.state), Mode("VA", 0.4, sp.state)))
    miss, missed, visible, _ = tracks._predict_track(mixed, cfg, pose)
    assert visible == (False, True)
    assert miss == pytest.approx(1 - r * 0.4 * cfg.detection_probability)
    assert missed.best.kind == "SP"
    assert missed.best.probability == pytest.approx(
        0.6 / (0.6 + 0.4 * (1 - cfg.detection_probability))
    )


def test_limited_visibility_first_hit_and_poisson_thinning():
    from scipy.stats import chi2

    cfg = demo_config(initial_mass=(0, 3), scatterer_range=50)
    models = poisson.spatial_models(cfg)
    center = [*cfg.base_station, 0.0, 0.0]
    far = [1000, 0, 40, 0.0, 0.0]
    poses = np.array([center, far])
    predicted, missed, detected = poisson.poisson_step(
        cfg, models, ({}, {}), True, poses, PMBParameters()
    )
    expected = 3 * cfg.detection_probability * chi2.cdf((50 / cfg.prior_std[1]) ** 2, 3)
    np.testing.assert_allclose(detected, [expected, 0], atol=1e-12)
    assert missed[0]["SP"].weight == pytest.approx(3 - expected)
    assert missed[1]["SP"].weight == pytest.approx(3)
    ue = np.array(cfg.initial_mean)
    scan = Scan(1, 0, [measurement("SP", SP, ue, cfg.base_station)])
    total, new = poisson.first_detections(cfg, predicted[:1], ue[None], scan, R)
    assert total[0, 0] == cfg.clutter_density
    assert not new[0]


def test_physical_clutter_competes_with_birth_even_without_scatterer_visibility():
    from dataclasses import replace

    cfg = demo_config(clutter_box=((-100, -100, 0), (100, 100, 40)), scatterer_range=None)
    pose = np.asarray(cfg.initial_mean)
    scan = Scan(1, 0, [measurement("SP", SP, pose, cfg.base_station)])
    predicted = [poisson.predict_poisson(poisson.spatial_models(cfg), {}, True)]
    uniform = replace(cfg, clutter_box=None)
    base, first = poisson.first_detections(uniform, predicted, pose[None], scan, R)
    total, new = poisson.first_detections(cfg, predicted, pose[None], scan, R)
    assert total[0, 0] > base[0, 0]
    assert new[0][0].existence < first[0][0].existence
    assert new[0][0].existence * total[0, 0] == pytest.approx(
        first[0][0].existence * base[0, 0]
    )
    clutter_only = replace(cfg, scatterer_range=1, detection_probability=0)
    clutter_weight, no_birth = poisson.first_detections(clutter_only, [{}], pose[None], scan, R)
    assert not no_birth[0]
    assert clutter_weight[0, 0] == pytest.approx(total[0, 0] - base[0, 0] + cfg.clutter_density)


def test_box_integration_scales_with_rate_and_truncates_at_boundary():
    cfg = demo_config(clutter_box=((-50, -50, -50), (50, 50, 50)), box_clutter_rate=2.0)
    means = np.array([[0.0, 0.0, 0.0], [50.0, 0.0, 0.0], [90.0, 0.0, 0.0]])
    result = likelihoods._box_clutter(
        cfg, means, np.stack([np.eye(3)] * 3), np.log([3.0, 3.0, 3.0])
    )
    np.testing.assert_allclose(result, [6e-6, 3e-6, 0.0])
