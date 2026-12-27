"""Regression tests for standalone radio bundle adjustment on unlabelled scans."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from radio_slam import BundleAdjustment, Config, PathMatch, RadioSLAM, Scan
from radio_slam.bundle import _Lap, _Problem, _Track
from radio_slam.experiments.simulation import demo_config
from radio_slam.shared.geometry import inverse, measurement, move


def planar_config():
    return Config(
        filter_name="ba",
        base_station=(0.0, 0.0),
        measurement_std=(0.1, 0.01, 0.01),
        initial_mean=(3.0, 1.0, 0.4, 0.0),
        initial_std=(0.3, 0.2, 0.05, 0.1),
        process_std=(0.2, 0.2, 0.04, 0.0),
    )


@pytest.mark.parametrize("cfg", [planar_config(), demo_config(filter_name="ba")])
def test_whitened_joint_jacobian_by_finite_differences(cfg):
    """Check all BS, VA and SP rows, motion history and landmark coordinates together."""
    dim = cfg.dimensions
    bs = np.array(cfg.base_station)
    va = np.array([-110.0, 54.0, 26.0])[:dim]
    sp = np.array([43.0, 17.0, 8.0])[:dim]
    # Correlated, path-specific errors also exercise whitening and block ordering.
    root = np.diag(cfg.measurement_std)
    root[1, 0] = 0.003
    noise = np.stack([scale * (root @ root.T) for scale in (1, 2, 3)])
    state = np.array(cfg.initial_mean)
    scans = []
    time = 0.0
    for i, dt in enumerate([0.0, 0.4, 1.2]):
        time += dt
        climb = 0.0 if cfg.planar else 0.3
        state = move(state, dt, 3.0, -0.5, climb, 0.7)
        z = [measurement(k, p, state, bs) for k, p in (("BS", None), ("VA", va), ("SP", sp))]
        scans.append(
            Scan(
                i,
                time,
                z,
                speed=3,
                turn_rate=-0.5,
                climb_rate=climb,
                covariance=noise,
                lateral_speed=0.7,
                planar=cfg.planar,
            )
        )
    lap = _Lap(cfg, scans)
    direct = np.arange(0, 9, 3)
    problem = _Problem(
        lap, direct, [_Track("VA", direct + 1, va), _Track("SP", direct + 2, sp)]
    )
    x = np.r_[np.zeros(lap.width), (va - bs) / cfg.prior_std[0], (sp - bs) / cfg.prior_std[1]]
    assert_allclose(problem.linearize(x)[0][len(x) :], 0, atol=1e-10)
    x += np.linspace(-0.02, 0.02, len(x))
    _, analytic = problem.linearize(x)
    eps = 1e-6
    numeric = np.column_stack(
        [
            (problem.linearize(x + d)[0] - problem.linearize(x - d)[0]) / (2 * eps)
            for d in eps * np.eye(len(x))
        ]
    )
    assert_allclose(analytic, numeric, atol=1e-6, rtol=2e-6)


def test_empty_input_and_zero_noise_coordinates():
    cfg = replace(planar_config(), initial_std=(0.0,) * 4)
    solver = BundleAdjustment(cfg)
    assert solver.solve([]) == []
    first = Scan(7, 0.0, [], planar=True)
    (fixed,) = solver.solve([first])
    assert solver.stats.iterations == 0
    assert_allclose(fixed.mean, cfg.initial_mean)
    assert_array_equal(fixed.covariance, 0)
    scans = [first, Scan(42, 1.3, [], planar=True), Scan(59, 2.8, [], speed=2.0, planar=True)]
    estimates = solver.solve(iter(scans))
    assert [e.frame_id for e in estimates] == [7, 42, 59]
    assert all(not e.landmarks and e.bundle_association == () for e in estimates)
    assert_allclose(estimates[1].mean, cfg.initial_mean)
    expected = move(cfg.initial_mean, 1.5, 2.0, 0.0)
    assert_allclose(estimates[2].mean, expected)
    # Translation with deterministic controls propagates earlier yaw uncertainty.
    F = np.eye(4)
    F[:2, 2] = [cfg.initial_mean[1] - expected[1], expected[0] - cfg.initial_mean[0]]
    Q = np.diag(np.square(cfg.process_std))
    assert_allclose(estimates[1].covariance, 1.3 * Q)
    assert_allclose(estimates[2].covariance, F @ (1.3 * Q) @ F.T + 1.5 * Q)
    assert_array_equal(estimates[2].covariance[-1], 0)


def test_fixed_state_retains_measurement_cost_without_free_variables():
    cfg = replace(demo_config(filter_name="ba"), initial_std=(0,) * 5)
    direct = measurement("BS", None, cfg.initial_mean, cfg.base_station)
    solver = BundleAdjustment(cfg)
    (estimate,) = solver.solve([Scan(0, 0, [direct + [0.1, 0, 0, 0, 0]])])
    assert estimate.bundle_association == (PathMatch("BS"),)
    assert_array_equal(estimate.covariance, 0)
    expected = 0.5 * (0.1 / cfg.measurement_std[0]) ** 2
    assert solver.stats.initial_error == solver.stats.final_error == pytest.approx(expected)
    assert solver.stats.converged and solver.stats.iterations == 0


def test_fixed_pose_batch_clock_has_closed_form_posterior():
    cfg = replace(
        demo_config(filter_name="ba"),
        initial_std=(0, 0, 0, 0, 1),
        process_std=(0,) * 5,
        detection_probability=0,
    )
    direct = measurement("BS", None, cfg.initial_mean, cfg.base_station)
    z = direct + [0.2, 0, 0, 0, 0]
    # Repeated identical rows in one scan can supply only one BS observation.
    scans = [Scan(1, 0, [z, z]), Scan(2, 0.5, []), Scan(3, 1, [z])]
    estimates = BundleAdjustment(cfg).solve(scans)
    precision = 2 / cfg.measurement_std[0] ** 2
    for e in estimates:
        assert_allclose(e.mean[:-1], cfg.initial_mean[:-1])
        assert e.mean[-1] - cfg.initial_mean[-1] == pytest.approx(
            0.2 * precision / (1 + precision)
        )
        assert_allclose(e.covariance, np.diag([0, 0, 0, 0, 1 / (1 + precision)]))
    assert estimates[0].bundle_association.count(PathMatch("BS")) == 1
    disabled = BundleAdjustment(replace(cfg, los_probability=0)).solve(scans)
    for e in disabled:
        assert_allclose(e.mean, cfg.initial_mean)
        assert all(m.kind == "clutter" for m in e.bundle_association)


@pytest.mark.parametrize("min_hits", [2, 3])
def test_distinct_observations_and_first_map_eligibility(monkeypatch, min_hits):
    cfg = replace(
        demo_config(filter_name="ba"),
        initial_mean=(70, 0, 0, np.pi / 2, 300),
        initial_std=(0, 0, 0, 0, 0.3),
        process_std=(0,) * 5,
        isam2_min_hits=42,
    )
    points = {"BS": None, "VA": [-200, 0, 40], "SP": [90, 15, 12]}
    kinds = [
        ("BS", "VA", "VA"),
        ("SP", "BS"),
        ("SP", "VA", "BS"),
        (),
        ("BS", "SP", "VA"),
        ("VA", "SP", "BS"),
    ]
    scans = []
    for i, row in enumerate(kinds):
        state = move(cfg.initial_mean, i, 6, 0)
        z = [measurement(k, points[k], state, cfg.base_station) for k in row]
        scans.append(Scan(7 + 3 * i, i, z, speed=6))
    # Verify row uniqueness in the actual objective. A duplicated assignment
    # could be invisible in the returned tuple if a second label overwrote it.
    original = _Problem.__init__

    def check_rows(self, lap, direct, tracks):
        rows = list(direct)
        for track in tracks:
            assert len(np.unique(lap.ids[track.rows])) == len(track.rows)
            rows.extend(track.rows)
        assert len(rows) == len(set(rows))
        original(self, lap, direct, tracks)

    monkeypatch.setattr(_Problem, "__init__", check_rows)
    monkeypatch.setattr(
        RadioSLAM, "__init__", lambda *a, **k: pytest.fail("online initialization")
    )
    solver = BundleAdjustment(cfg, min_hits=min_hits)
    estimates = solver.solve(scans)
    assert solver.stats.final_error < solver.stats.initial_error
    assert solver.stats.iterations > 0
    assert solver.stats.converged and all(e.converged for e in estimates)
    hits = {"VA": 0, "SP": 0}
    labels = {"VA": (7, 1), "SP": (10, 0)}
    for e, row in zip(estimates, kinds, strict=True):
        assert e.isam2_association is None and e.particles is None
        assert len(e.bundle_association) == len(row)
        for kind in hits:
            if kind in row:
                hits[kind] += 1
                assert e.bundle_association[row.index(kind)] == PathMatch(
                    kind, labels[kind], hits[kind]
                )
        assert {t.label for t in e.landmarks} == {
            labels[k] for k, n in hits.items() if n >= min_hits
        }
        for t in e.landmarks:
            assert_allclose(t.best.state.mean, points[t.best.kind], atol=0.005)
            assert np.linalg.eigvalsh(t.best.state.covariance).min() > 0
    assert estimates[0].bundle_association[2] == PathMatch("clutter")


def test_scatterer_visibility_uses_candidate_instead_of_noisy_inverse():
    cfg = replace(
        demo_config(filter_name="ba", los_probability=0),
        initial_mean=(70, -39.47, 0, np.pi / 2, 300),
        initial_std=(0, 0, 0, 0, 0.1),
        process_std=(0,) * 5,
    )
    point = np.array([99, 0, 10])
    scans = []
    for i in range(3):
        state = move(cfg.initial_mean, i, 20, 0)
        z = measurement("SP", point, state, cfg.base_station)
        if i == 0:
            # Half a range standard deviation pushes only the first inverse
            # from 49.989 to 50.056 m. Later rays seed the in-range point.
            z[0] += 0.1
            seed, valid = inverse("SP", z, state, cfg.base_station)
            assert valid and np.linalg.norm(point - state[:3]) < cfg.scatterer_range
            assert np.linalg.norm(seed - state[:3]) > cfg.scatterer_range
        scans.append(Scan(i, i, [z], speed=20))
    for i, e in enumerate(BundleAdjustment(cfg).solve(scans)):
        assert e.bundle_association == (PathMatch("SP", (0, 0), i + 1),)
        assert len(e.landmarks) == int(i == 2)


def test_input_validation():
    cfg = demo_config(filter_name="ba")
    with pytest.raises(ValueError, match="offline"):
        RadioSLAM(cfg)
    for n in (1, 2.5):
        with pytest.raises(ValueError, match="min_hits"):
            BundleAdjustment(cfg, min_hits=n)
    batch = BundleAdjustment(replace(cfg, initial_time=1.0))
    with pytest.raises(ValueError, match="dimensions"):
        batch.solve([Scan(1, 1, [], planar=True)])
    for scans in (
        [Scan(1, 0, [])],
        [Scan(1, 1, []), Scan(2, 1, [])],
        [Scan(2, 1, []), Scan(2, 2, [])],
    ):
        with pytest.raises(ValueError, match="increasing"):
            batch.solve(scans)
