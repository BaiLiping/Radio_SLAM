"""Independent checks for the optional GTSAM smoother and unknown association."""

import subprocess
import sys
from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from radio_slam import Config, PathMatch, RadioSLAM, Scan
from radio_slam.experiments.simulation import demo_config, simulate
from radio_slam.shared.geometry import measurement, move, residual, wrap

pytest.importorskip("gtsam")
from gtsam import ISAM2, symbol  # noqa: E402

from radio_slam.isam2.association import Match, associate  # noqa: E402
from radio_slam.isam2.factors import motion_model, radio_model  # noqa: E402


@pytest.mark.parametrize(
    ("kind", "point"),
    [("BS", None), ("VA", np.array([-95.0, 52.0, 30.0])), ("SP", np.array([58.0, 32.0, 6.0]))],
)
def test_joint_radio_jacobians(kind, point):
    bs = np.array([4.0, 2.0, 26.0])
    ue = np.array([44.0, 8.0, 1.0, 3.12, 234.0])
    h, receiver, landmark = radio_model(kind, point, ue, bs)
    np.testing.assert_allclose(h, measurement(kind, point, ue, bs))
    for j, diff in enumerate(1e-5 * np.eye(5)):
        plus = measurement(kind, point, ue + diff, bs)
        minus = measurement(kind, point, ue - diff, bs)
        np.testing.assert_allclose(receiver[:, j], residual(plus, minus) / 2e-5, atol=1e-8)
    if point is not None:
        for j, diff in enumerate(1e-5 * np.eye(3)):
            plus = measurement(kind, point + diff, ue, bs)
            minus = measurement(kind, point - diff, ue, bs)
            np.testing.assert_allclose(landmark[:, j], residual(plus, minus) / 2e-5, atol=1e-8)
    assert radio_model("BS", None, np.array([4, 2, 15, 0, 0]), bs) is None


def test_discrete_map_matches_enumeration_with_misses_and_competing_types():
    rng = np.random.default_rng(42)
    assert associate([]) == {}
    for rows, sources in [(2, 4), (4, 2), (3, 3)]:
        for _ in range(10):
            # Two interpretations of one track must not claim two detections.
            options = [
                [None]
                + [
                    Match(i, j, kind, rng.uniform(0.1, 1500))
                    for i in range(sources)
                    for kind in (["BS"] if i == 0 else ["VA", "SP"])
                    if rng.random() < 0.7
                ]
                for j in range(rows)
            ]
            best = 0
            for combination in product(*options):
                assigned = [edge for edge in combination if edge]
                if len({edge.source for edge in assigned}) == len(assigned):
                    best = max(best, sum(edge.log_gain for edge in assigned))
            matches = associate(edge for row in options for edge in row if edge)
            assert all(j == edge.row for j, edge in matches.items())
            assert len({edge.source for edge in matches.values()}) == len(matches)
            assert sum(edge.log_gain for edge in matches.values()) == pytest.approx(best)


@pytest.mark.parametrize(
    "process",
    [
        (0.25, 0.25, 0.25, 0.005, 0.25),
        (0.0, 0.0, 0.0, 0.0, 0.0),
        (0.0, 0.25, 0.0, 0.005, 0.0),
    ],
)
def test_uncertainty_propagation_empty_scans_time_gaps_and_heading_wrap(process):
    cfg = demo_config(filter_name="isam2", initial_time=2.0, process_std=process)
    solver = RadioSLAM(cfg)
    assert isinstance(solver.engine, ISAM2)
    state = np.array(cfg.initial_mean)
    cov = np.diag(np.square(cfg.initial_std))
    first = solver.step(Scan(100, 2, [], speed=55))
    np.testing.assert_allclose(first.covariance, cov)
    np.testing.assert_allclose(first.mean, state)
    assert first.isam2_association == () and not first.landmarks
    time = cfg.initial_time
    for i, dt in enumerate((0.3, 1.5, 0.6, 2), 1):
        time += dt
        controls = dt, 3.0, 1.4, 0.8
        _, F = motion_model(state, controls)
        for j, step in enumerate(np.eye(5) * 1e-5):
            delta = move(state + step, *controls) - move(state - step, *controls)
            delta[3] = wrap(delta[3])
            np.testing.assert_allclose(F[:, j], delta / 2e-5, atol=1e-8)
        state = move(state, *controls)
        cov = F @ cov @ F.T + np.diag(np.square(process) * dt)
        e = solver.step(Scan(100 + i * 7, time, [], *controls[1:]))
        np.testing.assert_allclose(e.mean, state, atol=1e-10)
        np.testing.assert_allclose(e.covariance, cov, atol=1e-9)
    for scan in (Scan(128, time + 1, []), Scan(129, time, []), Scan(129, 1.9, [])):
        with pytest.raises(ValueError):
            solver.step(scan)
    assert solver.frame_id == 128 and solver.time_s == time


def test_direct_path_information_includes_full_noise_and_applies_only_once():
    cfg = demo_config(filter_name="isam2", initial_mass=(0, 0), birth_mass=(0, 0))
    ue, bs = np.array(cfg.initial_mean), np.array(cfg.base_station)
    z, J, _ = radio_model("BS", None, ue, bs)
    R = np.diag(np.square(cfg.measurement_std))
    R[0, 3] = R[3, 0] = 0.001
    # Same observation twice. The smaller Gaussian volume wins, once only.
    solver = RadioSLAM(cfg)
    e = solver.step(Scan(11, 0, [z, z], covariance=[4 * R, R]))
    assert e.isam2_association == (PathMatch("clutter"), PathMatch("BS"))
    prior = np.diag(np.square(cfg.initial_std))
    expected = np.linalg.inv(np.linalg.inv(prior) + J.T @ np.linalg.solve(R, J))
    np.testing.assert_allclose(e.mean, ue)
    np.testing.assert_allclose(e.covariance, expected, atol=1e-11)
    assert np.linalg.eigvalsh(e.covariance).min() > 0
    assert 0 < e.covariance[2, 2] < prior[2, 2]
    assert solver.engine.getFactorsUnsafe().size() == 2


def test_no_direct_path_revisit_uses_two_raw_returns_and_updates_prior_pose():
    cfg = Config(
        filter_name="isam2",
        base_station=(0, 0, 4),
        initial_mean=(4, 1, 1, 0, 0),
        initial_std=(0.1, 0.1, 0.1, 0.01, 0.05),
        process_std=(0.4, 0.01, 0.01, 0.001, 0.01),
        los_probability=0,
        initial_mass=(0, 6),
        birth_mass=(0, 0),
    )
    first, second = [
        measurement("SP", (12, 17, 7), (x, 1, 1, 0, 0), cfg.base_station) for x in (4, 5)
    ]
    slam = RadioSLAM(cfg)
    a = slam.step(Scan(6, 0, [first]))
    assert a.isam2_association == (PathMatch("new", (6, 0), 1),)
    assert not a.landmarks
    b = slam.step(Scan(18, 1, [second]))
    assert b.isam2_association == (PathMatch("SP", (6, 0), 2),)
    assert not b.landmarks and abs(b.mean[0] - 5) < 0.5
    # One prior, one motion, one spatial prior and the two original hits.
    assert slam.engine.getFactorsUnsafe().size() == 5
    saved = slam.engine.calculateEstimateVector(symbol("x", 0))
    assert np.linalg.norm(saved - a.mean) > 1e-4
    np.testing.assert_allclose(a.mean, cfg.initial_mean)
    c = slam.step(Scan(125, 2, [second]))
    (landmark,) = c.landmarks
    assert landmark.label == (6, 0) and landmark.best.kind == "SP"
    assert np.linalg.eigvalsh(landmark.best.state.covariance).min() > 0
    with pytest.raises(ValueError):
        landmark.best.state.mean[0] = 100


def test_unknown_ids_row_order_seed_and_reporting_do_not_steer_the_solver():
    cfg = demo_config(filter_name="isam2")
    scans, _ = simulate(cfg)
    solver = RadioSLAM(cfg, seed=7)
    other = RadioSLAM(replace(cfg, isam2_min_hits=2, particles=2), seed=991)
    rng = np.random.default_rng(38)
    labels = {}
    for scan in scans:
        count = len(scan.measurements)
        order = rng.permutation(count)
        cov = np.linspace(0.9, 1.1, count)[:, None, None] * solver.noise
        a = solver.step(replace(scan, covariance=cov))
        b = other.step(
            replace(scan, measurements=scan.measurements[order], covariance=cov[order])
        )
        np.testing.assert_allclose(a.mean, b.mean, atol=1e-8)
        np.testing.assert_allclose(a.covariance, b.covariance, atol=1e-8)
        assert len(a.landmarks) <= len(b.landmarks)
        assert len(a.isam2_association) == count
        assert sum(p.kind == "BS" for p in a.isam2_association) <= 1
        used = [p.label for p in a.isam2_association if p.label is not None]
        assert len(used) == len(set(used))
        for i, j in enumerate(order):
            original = a.isam2_association[j]
            shuffled = b.isam2_association[i]
            assert original.kind == shuffled.kind
            assert original.hits == shuffled.hits
            if original.kind == "new":
                assert original.label == (scan.frame_id, j)
                assert shuffled.label == (scan.frame_id, i)
                labels[original.label] = shuffled.label
            if original.label is not None:
                assert labels[original.label] == shuffled.label
        by_label = {t.label: t for t in b.landmarks}
        for t in a.landmarks:
            match = by_label[labels[t.label]]
            assert match.best.kind == t.best.kind
            np.testing.assert_allclose(t.best.state.mean, match.best.state.mean, atol=1e-8)
            np.testing.assert_allclose(
                t.best.state.covariance, match.best.state.covariance, atol=1e-8
            )
    assert any(p.hits > 2 for p in a.isam2_association)
    assert a.particles is a.weights is a.effective_particles is None


def test_singletons_expire_after_three_scans_including_empty_records():
    cfg = demo_config(filter_name="isam2", los_probability=0, scatterer_range=None)
    slam = RadioSLAM(cfg)
    z = measurement("SP", (12, 17, 7), cfg.initial_mean, cfg.base_station)
    first = slam.step(Scan(0, 0, [z]))
    assert first.isam2_association == (PathMatch("new", (0, 0), 1),)
    for i in range(1, 4):
        assert not slam.step(Scan(10 * i, i, [])).landmarks
    e = slam.step(Scan(45, 4, [z]))
    assert e.isam2_association == (PathMatch("new", (45, 0), 1),)
    assert not e.landmarks


def test_isam2_requires_no_particle_tracker_at_runtime():
    """Import and run a complete scan with both particle packages unavailable."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules["bp_filters"] = sys.modules["rfs_filters"] = None
from radio_slam import RadioSLAM
from radio_slam.experiments.simulation import demo_config, simulate

cfg = demo_config(filter_name="isam2")
scan = simulate(cfg, frames=1)[0][0]
assert RadioSLAM(cfg).step(scan).isam2_association is not None
""",
        ],
        check=True,
    )
