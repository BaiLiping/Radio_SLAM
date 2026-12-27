"""Small exact checks for the radio adapter around the published BP trackers."""

from unittest.mock import patch

import numpy as np
import pytest
from bp_filters.filters import BPEKF, BPPF
from rfs_filters.util.gaussian import Gaussian
from scipy.stats import multivariate_normal

from radio_slam import BP_FILTERS, Config, Landmark, Mode, RadioSLAM, Scan
from radio_slam.bp_slam.evidence import gaussian_evidence, particle_evidence
from radio_slam.experiments.simulation import demo_config, simulate
from radio_slam.shared.geometry import linearize, measurement, residual


@pytest.mark.parametrize(("name", "tracker"), [("bp-ekf", BPEKF), ("bp-pf", BPPF)])
def test_one_published_graph_per_scan_and_one_shared_map(name, tracker):
    c = demo_config(
        filter_name=name,
        particles=12,
        bp_landmark_particles=17,
        initial_candidates=8,
        motion_candidates=3,
        resample_ratio=1.0,
    )
    with patch(
        "radio_slam.pmbm_slam.filter.make_filter",
        side_effect=AssertionError("RFS backend called"),
    ):
        slam = RadioSLAM(c, seed=8)
    assert isinstance(slam.engine, tracker)
    assert not slam.maps and not slam.poisson
    scans, _ = simulate(c, frames=3)
    scans.append(Scan(49, 3.25, [], covariance=[]))
    with patch.object(slam.engine, "associate", wraps=slam.engine.associate) as associate:
        for i, scan in enumerate(scans):
            old = slam.bp_map.tracks
            e = slam.step(scan)
            assert e.bp_labels == tuple(t.label for t in old)
            assert all(x is slam.bp_map.tracks for x in slam.proposal_tracks)
            graph = e.bp_association
            assert graph is slam.engine.association
            assert associate.call_count == i + 1
            assert associate.call_args.args[-1] == pytest.approx(0.5 if i < 3 else 1.75)
            assert graph.hit.shape == (len(old), len(scan.measurements))
            np.testing.assert_allclose(graph.miss + graph.hit.sum(axis=1), 1)
            np.testing.assert_allclose(graph.unused + graph.hit.sum(axis=0), 1, atol=1e-8)
            assert np.all((0 <= graph.birth) & (graph.birth <= graph.unused))
            if i == 0:
                assert e.ancestors is not None
                assert len(slam.bp_map.tracks) > 1
            if name == "bp-pf":
                clouds = slam.bp_map.clouds
                assert set(clouds) == {
                    (t.label, m.kind) for t in slam.bp_map.tracks[1:] for m in t.modes
                }
                assert all(points.shape == (17, 3) for points in clouds.values())
            else:
                assert not slam.bp_map.clouds


@pytest.mark.parametrize("name", BP_FILTERS)
def test_one_ray_two_legacy_tracks_matches_enumeration_and_extrinsic_pose_update(name):
    """The graph is a tree. The BS and a collinear scatterer compete for one ray."""
    c = Config(
        filter_name=name,
        base_station=(0, 0, 3),
        initial_mean=(10, 1, 1, 0, 0),
        initial_std=(1, 1, 0, 0, 0),
        process_std=(0,) * 5,
        particles=3,
        bp_landmark_particles=4,
        los_probability=0.7,
        detection_probability=0.8,
        survival_probability=0.85,
        clutter_density=0.5,
        measurement_std=(1, 0.3, 0.3, 0.3, 0.3),
        initial_mass=(0, 0),
        birth_mass=(0, 0),
        resample_ratio=0,
        gate=1e5,
    )
    slam = RadioSLAM(c, seed=1)
    poses = np.array(
        [c.initial_mean, (10.35, 1.3, 1.4, 0.1, 0.15), (9.5, 1.65, 0.78, -0.2, 0.5)]
    )
    prior = np.array([0.2, 0.3, 0.5])
    slam.particles[:] = poses
    slam.log_weights = np.log(prior)
    xyz = np.array([5.0, 0.5, 2.0])
    sp = Landmark((3, 1), 0.8, (Mode("SP", 1.0, Gaussian(xyz, np.zeros((3, 3)))),))
    slam.bp_map.tracks += (sp,)
    if name == "bp-pf":
        slam.bp_map.clouds[sp.label, "SP"] = np.tile(xyz, (4, 1))
    z = measurement("BS", None, c.initial_mean, c.base_station)
    e = slam.step(Scan(8, 0, [z]))
    graph = e.bp_association
    assert e.bp_labels == (None, sp.label)
    r = sp.existence * c.survival_probability
    rates = np.array([c.los_probability, r * c.detection_probability])
    misses = 1 - rates
    densities = np.stack(
        [
            multivariate_normal.pdf(
                residual(z, measurement(kind, point, poses, c.base_station)), cov=slam.noise
            )
            for kind, point in [("BS", None), ("SP", xyz)]
        ]
    )
    hits = rates[:, None] * densities / c.clutter_density
    h = hits @ prior
    joint = np.array([misses.prod(), h[0] * misses[1], h[1] * misses[0]])
    joint /= joint.sum()
    np.testing.assert_allclose(graph.hit[:, 0], joint[1:])
    np.testing.assert_allclose(graph.unused[0], joint[0])
    assert graph.birth[0] == 0
    # Each incoming message contains only the OTHER track's competing odds.
    incoming = 1 / (1 + (h / misses)[::-1])
    np.testing.assert_allclose(graph.to_track[:, 0], incoming)
    factors = misses[:, None] + incoming[:, None] * hits
    weights = prior * factors.prod(axis=0)
    np.testing.assert_allclose(e.weights, weights / weights.sum())
    np.testing.assert_allclose(np.exp(e.log_likelihoods), factors.prod(axis=0))
    updated = (r * (1 - c.detection_probability) + h[1] * incoming[1]) / (factors[1] @ prior)
    assert slam.bp_map.tracks[1].existence == pytest.approx(updated)


@pytest.mark.parametrize("name", BP_FILTERS)
def test_newborn_does_not_localize_its_own_first_scan_and_misses_thin_presence(name):
    c = Config(
        filter_name=name,
        base_station=(0, 0, 4),
        initial_mean=(4, 1, 1, 0, 0),
        initial_std=(0.4, 0.3, 0.2, 0.02, 0.2),
        process_std=(0,) * 5,
        particles=16,
        los_probability=0,
        initial_mass=(0, 6),
        birth_mass=(0, 0),
        existence_threshold=0,
        extraction_threshold=0,
        resample_ratio=0,
    )
    slam = RadioSLAM(c, seed=1)
    z = measurement("SP", (12, 17, 7), c.initial_mean, c.base_station)
    e = slam.step(Scan(55, 0, [z]))
    (track,) = e.landmarks
    assert track.label == (55, 0) and e.bp_labels == (None,)
    assert 0 < e.bp_association.birth[0] == track.existence < e.bp_association.unused[0] == 1
    np.testing.assert_allclose(e.log_likelihoods, 0)
    np.testing.assert_allclose(e.weights, 1 / c.particles)
    np.testing.assert_allclose(
        slam.bp_map.unseen, np.array(c.initial_mass) * (1 - c.detection_probability)
    )
    later = slam.step(Scan(81, 0.1, []))
    r = track.existence * c.survival_probability
    assert later.landmarks[0].existence == pytest.approx(
        r * (1 - c.detection_probability) / (1 - r * c.detection_probability)
    )
    assert later.bp_labels == (None, track.label)
    np.testing.assert_allclose(later.weights, e.weights)
    assert later.landmarks[0].best.state is track.best.state


def test_particle_map_marginalizes_both_directions_with_correlated_noise_and_visibility():
    c = Config(
        filter_name="bp-pf",
        base_station=(0, 0, 4),
        initial_mean=(4, 1, 1, 0, 0),
        initial_std=(0.4, 0.3, 0.2, 0.02, 0.2),
        detection_probability=0.72,
        scatterer_range=5.1,
    )
    poses = np.array([c.initial_mean, (4.8, 1.2, 1.0, 0.1, 0.2), (3.3, 1.4, 0.7, -0.1, 0.25)])
    points = np.array([[8.0, 4, 1], [7.6, 4.1, 1.2], [8.4, 3.9, 1.3], [9.0, 5.0, 1.0]])
    prior = np.array([0.35, 0.45, 0.2])
    z = measurement("SP", points[:2], poses[:2], c.base_station)
    z[:, 1] += 2 * np.pi
    z[:, 3] -= 2 * np.pi
    noise = np.diag([0.25, 0.02, 0.03, 0.04, 0.02])
    noise[0, 3] = noise[3, 0] = 0.05
    scan = Scan(1, 0, z, covariance=[noise, noise / 2])
    clutter = np.array([[1.0, 2.0], [1.5, 2.2], [0.4, 0.6]])
    mode = Mode("SP", 1.0, Gaussian(points.mean(axis=0), np.cov(points.T, ddof=0)))
    ev = particle_evidence(
        c, mode, points, poses, prior, scan, scan.covariance, clutter, np.random.default_rng(42)
    )
    message = np.array([0.1, 0.6])
    # Explicit sum over the Cartesian product. Clouds have different sizes.
    hits = np.zeros((3, 4, 2))
    misses = np.ones((3, 4))
    for k, pose in enumerate(poses):
        for sample, xyz in enumerate(points):
            if np.linalg.norm(xyz - pose[:3]) > c.scatterer_range:
                continue
            misses[k, sample] -= c.detection_probability
            predicted = measurement("SP", xyz, pose, c.base_station)
            for j, cov in enumerate(scan.covariance):
                delta = residual(z[j], predicted)
                if delta @ np.linalg.solve(cov, delta) <= c.gate:
                    hits[k, sample, j] = (
                        c.detection_probability
                        * multivariate_normal.pdf(delta, cov=cov)
                        / clutter[k, j]
                    )
    np.testing.assert_allclose(ev.hit, hits.mean(axis=1))
    np.testing.assert_allclose(ev.miss, misses.mean(axis=1))
    mass, state, cloud = ev.condition(message)
    w = prior @ (misses + hits @ message)
    assert mass == pytest.approx(w.mean())
    w /= w.sum()
    np.testing.assert_allclose(state.mean, w @ points)
    np.testing.assert_allclose(state.covariance, np.cov(points.T, aweights=w, ddof=0))
    assert cloud.shape == points.shape


@pytest.mark.parametrize("name", BP_FILTERS)
def test_guided_first_graph_integrates_all_prior_draws_before_pose_selection(name):
    c = demo_config(
        filter_name=name,
        particles=7,
        initial_candidates=11,
        initial_mass=(0, 0),
        birth_mass=(0, 0),
        gate=1e5,
    )
    slam = RadioSLAM(c, seed=35)
    n = c.particles * c.initial_candidates
    candidates = np.random.default_rng(35).normal(c.initial_mean, c.initial_std, (n, 5))
    paths = measurement("BS", None, candidates, c.base_station)
    scan = Scan(21, 0, paths[[8, 72]])
    with patch.object(slam.engine, "associate", wraps=slam.engine.associate) as associate:
        e = slam.step(scan)
    miss, hit, odds, *_ = associate.call_args.args
    density = multivariate_normal.pdf(
        residual(scan.measurements, paths[:, None]), cov=slam.noise
    )
    expected = c.los_probability * density / c.clutter_density
    np.testing.assert_allclose(miss, 1 - c.los_probability)
    np.testing.assert_allclose(hit[0], expected.mean(axis=0))
    np.testing.assert_array_equal(odds, 0)
    scores = 1 - c.los_probability + expected.sum(axis=1)
    q = 0.9 * scores / scores.sum() + 0.1 / n
    indices = [np.argmin(np.linalg.norm(candidates - p, axis=1)) for p in e.particles]
    np.testing.assert_allclose(np.exp(e.log_likelihoods), scores[indices])
    np.testing.assert_allclose(np.exp(e.log_proposal_correction), 1 / (n * q[indices]))
    w = scores[indices] / q[indices]
    np.testing.assert_allclose(e.weights, w / w.sum())


@pytest.mark.parametrize("name", BP_FILTERS)
def test_permuting_paths_and_their_covariances_preserves_bp_beliefs(name):
    c = demo_config(
        filter_name=name,
        particles=11,
        initial_candidates=4,
        motion_candidates=3,
        bp_landmark_particles=23,
    )
    a, b = RadioSLAM(c, seed=8), RadioSLAM(c, seed=8)
    for scan in simulate(c, frames=5)[0]:
        n = len(scan.measurements)
        cov = np.linspace(0.90, 1.10, n)[:, None, None] * a.noise
        first = a.step(
            Scan(
                scan.frame_id,
                scan.time_s,
                scan.measurements,
                scan.speed,
                scan.turn_rate,
                covariance=cov,
            )
        )
        other = b.step(
            Scan(
                scan.frame_id,
                scan.time_s,
                scan.measurements[::-1],
                scan.speed,
                scan.turn_rate,
                covariance=cov[::-1],
            )
        )
        np.testing.assert_allclose(first.weights, other.weights, atol=1e-10)
        np.testing.assert_allclose(first.mean, other.mean, atol=1e-10)
        np.testing.assert_allclose(
            first.bp_association.hit, other.bp_association.hit[:, ::-1], atol=1e-10
        )
        for t, u in zip(a.bp_map.tracks, b.bp_map.tracks, strict=True):
            assert t.existence == pytest.approx(u.existence)
            np.testing.assert_allclose(t.best.state.mean, u.best.state.mean, atol=1e-9)


def test_gaussian_landmark_matches_mixture_of_missed_and_conditional_posteriors():
    c = demo_config(filter_name="bp-ekf", scatterer_range=None, gate=1e5)
    poses = np.array([c.initial_mean, (70.0, -2.0, 1.0, 1.56, 300.1)])
    prior = np.array([0.6, 0.4])
    state = Gaussian(np.array([95.0, 5.0, 8.0]), np.diag([1.0, 0.6, 0.25]))
    mode = Mode("SP", 1.0, state)
    obs = measurement("SP", state.mean, poses, c.base_station)
    base = np.diag(np.square(c.measurement_std))
    scan = Scan(4, 0.3, obs, covariance=[base, base * 1.5])
    clutter = np.array([[1.0, 2.0], [3.0, 1.0]])
    message = np.array([0.002, 0.0005])
    ev = gaussian_evidence(c, mode, poses, prior, scan, scan.covariance, clutter)
    mass, posterior, samples = ev.condition(message)
    assert samples is None
    # Compute individual Kalman posteriors and integrate raw second moments.
    parts = [(1 - c.detection_probability, state.mean, state.covariance)]
    for k, pose in enumerate(poses):
        expected, h, _ = linearize("SP", state.mean, pose, c.base_station)
        for j, cov in enumerate(scan.covariance):
            delta = residual(obs[j], expected)
            innovation = h @ state.covariance @ h.T + cov
            gain = np.linalg.solve(innovation, h @ state.covariance).T
            likelihood = multivariate_normal.pdf(delta, cov=innovation)
            w = prior[k] * message[j] * c.detection_probability * likelihood / clutter[k, j]
            parts.append(
                (w, state.mean + gain @ delta, state.covariance - gain @ h @ state.covariance)
            )
    total = sum(w for w, _, _ in parts)
    mean = sum(w * x for w, x, _ in parts) / total
    second = sum(w * (p + np.outer(x, x)) for w, x, p in parts) / total
    assert mass == pytest.approx(total)
    np.testing.assert_allclose(posterior.mean, mean)
    np.testing.assert_allclose(posterior.covariance, second - np.outer(mean, mean), atol=1e-10)
