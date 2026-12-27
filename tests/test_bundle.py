"""Regression tests for standalone radio bundle adjustment on unlabelled scans."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from radio_slam import BundleAdjustment, Config, PathMatch, RadioSLAM, Scan
from radio_slam.bundle import _BatchGraph, _Lap, _Track
from radio_slam.experiments.simulation import demo_config
from radio_slam.shared.geometry import measurement, move

gtsam = pytest.importorskip("gtsam")
from radio_slam.shared import gnn  # noqa: E402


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
    scans, guesses = [], []
    time = 0.0
    for i, dt in enumerate([0.0, 0.4, 1.2]):
        time += dt
        climb = 0.0 if cfg.planar else 0.3
        state = move(state, dt, 3.0, -0.5, climb, 0.7)
        guesses.append(state)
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
    batch = _BatchGraph(lap, direct, guesses)
    batch.add_landmarks([_Track("VA", direct + 1, va), _Track("SP", direct + 2, sp)])
    graph, values = batch.graph, batch.values
    # One initial prior, two motion factors, two landmark priors and nine radio rows.
    assert graph.nrFactors() == 1 + 2 + 2 + 9
    keys = list(values.keys())
    jacobian, rhs = graph.linearize(values).jacobian(gtsam.Ordering(keys))

    def whitened(point):
        return np.concatenate([graph.at(i).whitenedError(point) for i in range(graph.size())])

    assert_allclose(-rhs, whitened(values), atol=1e-10)
    eps = 1e-6
    numeric = []
    for key in keys:
        v = values.atVector(key)
        for d in eps * np.eye(len(v)):
            plus, minus = gtsam.Values(values), gtsam.Values(values)
            plus.update(key, v + d)
            minus.update(key, v - d)
            numeric.append((whitened(plus) - whitened(minus)) / (2 * eps))
    assert_allclose(jacobian, np.column_stack(numeric), atol=1e-6, rtol=2e-6)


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


def test_exact_horizontal_steps_propagate_yaw_and_joint_marginals():
    cfg = replace(
        demo_config(filter_name="ba"),
        initial_mean=(70, 0, 1.3, 3.10, 300),
        initial_std=(0.05, 0.02, 0, 0.03, 0.2),
        process_std=(0, 0, 0.05, 0.02, 0.1),
    )
    scans = [
        Scan(2 * k, t, [], 4, 0.2, 0.1, lateral_speed=2)
        for k, t in enumerate((0.5, 1.3, 3.5), 1)
    ]
    state = np.array(cfg.initial_mean)
    covariance = np.diag(np.square(cfg.initial_std))
    time = cfg.initial_time
    for scan, e in zip(scans, BundleAdjustment(cfg).solve(scans), strict=True):
        dt = scan.time_s - time
        expected = move(state, dt, 4, 0.2, 0.1, 2)
        F = np.eye(5)
        F[:2, -2] = [state[1] - expected[1], expected[0] - state[0]]
        covariance = F @ covariance @ F.T + dt * np.diag(np.square(cfg.process_std))
        assert_allclose(e.mean, expected, atol=1e-12)
        assert_allclose(e.covariance, covariance, atol=1e-12)
        state, time = expected, scan.time_s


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


def _revisits(planar=False):
    """Two returning landmarks, a duplicate observation and an empty frame."""
    cfg = replace(
        demo_config(filter_name="ba"),
        initial_mean=(70, 0, 0, np.pi / 2, 300),
        initial_std=(0, 0, 0, 0, 0.3),
        process_std=(0,) * 5,
        isam2_min_hits=42,
    )
    points = {"BS": None, "VA": [-200, 0, 40], "SP": [90, 15, 12]}
    if planar:
        cfg = replace(
            planar_config(),
            initial_mean=(70, 0, np.pi / 2, 300),
            initial_std=(0, 0, 0, 0.3),
            process_std=(0,) * 4,
            scatterer_range=50,
        )
        points = {"BS": None, "VA": [-200, 0], "SP": [90, 15]}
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
        scans.append(Scan(7 + 3 * i, i, z, speed=6, planar=planar))
    return cfg, points, kinds, scans


@pytest.mark.parametrize("method", ["ba", "isam2"])
@pytest.mark.parametrize("planar", [False, True])
def test_both_solvers_use_shared_gnn_for_every_nonempty_frame(monkeypatch, method, planar):
    cfg, _, _, scans = _revisits(planar)
    calls = []
    associate = gnn.associate

    def spy(edges, *, dense):
        assert dense == planar
        candidates = list(edges)
        chosen = associate(candidates, dense=dense)
        assert all(m in candidates and j == m.row for j, m in chosen.items())
        assert len({m.source for m in chosen.values()}) == len(chosen)
        assert len({m.row for m in chosen.values()}) == len(chosen)
        calls.append(chosen)
        return chosen

    monkeypatch.setattr(gnn, "associate", spy)
    if method == "ba":
        result = BundleAdjustment(cfg).solve(scans)
    else:
        online = RadioSLAM(replace(cfg, filter_name=method))
        result = [online.step(s) for s in scans]
    observed = [e for s, e in zip(scans, result, strict=True) if len(s.measurements)]
    assert len(calls) == len(observed)
    for selected, e in zip(calls, observed, strict=True):
        paths = e.bundle_association if method == "ba" else e.isam2_association
        actual = {j: m.kind for j, m in enumerate(paths) if m.kind == "BS" or m.hits > 1}
        assert actual == {j: m.kind for j, m in selected.items()}
    assert max(map(len, calls)) == 3


@pytest.mark.parametrize("min_hits", [2, 3])
def test_standalone_lm_and_first_map_eligibility(monkeypatch, min_hits):
    from radio_slam.isam2 import smoother

    def forbid(*args, **kwargs):
        pytest.fail("BA must not initialize an online solver")

    monkeypatch.setattr(RadioSLAM, "__init__", forbid)
    monkeypatch.setattr(gtsam, "ISAM2", forbid)
    monkeypatch.setattr(smoother, "ISAM2", forbid)
    monkeypatch.setattr(smoother.ISAM2SLAM, "__init__", forbid)
    optimizers = []
    lm = gtsam.LevenbergMarquardtOptimizer

    def capture(graph, values, params):
        optimizer = lm(graph, values, params)
        optimizers.append((graph, optimizer))
        return optimizer

    monkeypatch.setattr(gtsam, "LevenbergMarquardtOptimizer", capture)
    cfg, points, kinds, scans = _revisits()
    solver = BundleAdjustment(cfg, min_hits=min_hits)
    estimates = solver.solve(iter(scans))
    ((graph, optimizer),) = optimizers
    # One free clock, two landmarks. The motion is exact. Each direct or
    # confirmed row contributes one radio factor, including the first hits.
    assert graph.nrFactors() == 1 + 2 + 5 + 2 * 4
    assert solver.stats.iterations == optimizer.iterations()
    assert solver.stats.final_error == pytest.approx(optimizer.error())
    values = optimizer.values()
    marginals = gtsam.Marginals(graph, values)
    for e in estimates:
        assert_allclose(
            e.covariance[-1, -1], marginals.marginalCovariance(gtsam.symbol("x", 0))[0, 0]
        )
        assert_array_equal(e.covariance[:-1], 0)
    for i, t in enumerate(estimates[-1].landmarks, 1):
        key = gtsam.symbol("l", i)
        assert_allclose(t.best.state.mean, values.atVector(key))
        assert_allclose(t.best.state.covariance, marginals.marginalCovariance(key))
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


def test_singleton_expiry_and_two_hit_graph_before_reporting():
    cfg, points, _, _ = _revisits()
    cfg = replace(cfg, los_probability=0, scatterer_range=50)
    z = measurement("VA", points["VA"], cfg.initial_mean, cfg.base_station)
    scans = [Scan(i, i, [z] if i in (0, 4, 5) else []) for i in range(6)]
    result = BundleAdjustment(cfg).solve(scans)
    assert result[0].bundle_association == (PathMatch("clutter"),)
    assert result[4].bundle_association == (PathMatch("VA", (4, 0), 1),)
    assert result[5].bundle_association == (PathMatch("VA", (4, 0), 2),)
    assert not any(e.landmarks for e in result)
    assert result[0].covariance[-1, -1] < cfg.initial_std[-1] ** 2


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


def test_virtual_anchor_seed_respects_every_matched_pose():
    # A GNN update at the second pose can put the provisional wall through
    # the first receiver. Its initialization must keep both raw factors.
    cfg = replace(planar_config(), initial_std=(0,) * 4)
    poses = [np.array(cfg.initial_mean), move(cfg.initial_mean, 1, -2, 0)]
    true_va = np.array([8.0, 0.0])
    observations = [measurement("VA", true_va, p, cfg.base_station) for p in poses]
    scans = [Scan(i, i, [z], speed=-2, planar=True) for i, z in enumerate(observations)]
    batch = _BatchGraph(_Lap(cfg, scans), [], poses)
    provisional = np.array([5.0, 0.0])
    batch.add_landmarks([_Track("VA", np.array([0, 1]), provisional)])
    assert batch.graph.nrFactors() == 4  # motion, VA prior, two radio factors
    start = batch.values.atVector(gtsam.symbol("l", 1))
    assert start[0] / 2 > poses[0][0]
    assert start[1] == 0
    assert_array_equal(provisional, [5, 0])
    stats = batch.optimize()
    assert stats.final_error < stats.initial_error
    assert_allclose(batch.landmark(0).mean, true_va, atol=0.005)
