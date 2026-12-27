"""Integration and identity checks against the installed public filter engines."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
from bayesian_filter.distributions import Gaussian
from rfs_filters.filters.pmb import PMB
from rfs_filters.filters.pmbm import PMBM, Hypothesis

from radio_slam import Landmark, Mode, RadioSLAM, Scan
from radio_slam.pmbm_slam.tracks import extract
from radio_slam.shared.geometry import move
from Replication.adapter import JointEK, reduce_map
from Replication.run import EK, evaluate, settings
from Replication.scenario import DT, SPEED, TURN_RATE, simulate


def test_engine_dispatch_and_single_history():
    cfg = replace(settings("fixed"), particles=4)
    one = RadioSLAM(replace(cfg, filter_name="gnn-pmb"), seed=2)
    same = RadioSLAM(replace(cfg, max_hypotheses=1), seed=2)
    assert type(one.engine) is type(same.engine) is PMBM
    assert one.engine.max_hypotheses == same.engine.max_hypotheses == 1
    for scan in simulate(529032, "fixed")[0][:4]:
        a, b = one.step(scan), same.step(scan)
        np.testing.assert_array_equal(a.mean, b.mean)
        np.testing.assert_array_equal(a.weights, b.weights)
        assert np.all(a.hypothesis_counts == 1)


@pytest.mark.parametrize("name", EK)
def test_rfs_calls_and_normalization(name):
    model = JointEK(settings("joint"), name)
    assert isinstance(model.engine, PMBM)
    assert model.engine.max_hypotheses == (1 if name == "EK-PMB-1" else 10)
    pmb = not name.startswith("EK-PMBM")
    assert isinstance(model.reducer, PMB) == pmb
    scans, _ = simulate(529032)
    engine = model.engine
    with (
        patch.object(engine, "children", wraps=engine.children) as rank,
        patch.object(engine, "prune", wraps=engine.prune) as prune,
        patch.object(PMB, "tomb", autospec=True, side_effect=PMB.tomb) as tomb,
    ):
        for scan in scans[:5]:
            e = model.step(scan)
            assert e.mean[2] == 0 and 1 <= len(model.maps) <= engine.max_hypotheses
            assert np.linalg.eigvalsh(e.covariance).min() >= -1e-10
            assert sum(h.weight for h in model.maps) == pytest.approx(1.0)
            for h in model.maps:
                assert len({t.label for t in h.tracks}) == len(h.tracks)
                for track in h.tracks:
                    assert 0 < track.existence <= 1
                    assert sum(m.probability for m in track.modes) == pytest.approx(1)
        assert rank.call_count >= 5 and prune.call_count == 5
        assert tomb.call_count == (5 if pmb else 0)


def test_tomb_preserves_joint_type_moments():
    # The same birth label has different states and existence under two
    # assignments, and is absent under a third. Compare to public extraction.
    def mode(kind, prob, x):
        return Mode(kind, prob, Gaussian(np.full(3, x), np.eye(3)))

    a = Landmark((3, 1), 0.6, (mode("VA", 0.4, 1), mode("SP", 0.6, 2)))
    b = Landmark((3, 1), 1, (mode("VA", 1, 5),))
    maps = (Hypothesis(0.3, (a,)), Hypothesis(0.5, (b,)), Hypothesis(0.2, ()))
    reducer = JointEK(settings("fixed"), "EK-PMB-10").reducer
    estimated = reduce_map(reducer, maps, 1e-4)[0].tracks[0]
    target = extract([maps], [1.0], 1e-4)[0]
    assert estimated.existence == pytest.approx(0.68)
    assert target.label == estimated.label
    for m in estimated.modes:
        other = next(a for a in target.modes if m.kind == a.kind)
        assert other.probability == pytest.approx(m.probability)
        np.testing.assert_allclose(other.state.mean, m.state.mean)
        np.testing.assert_allclose(other.state.covariance, m.state.covariance)


def test_empty_then_common_covariance_scan():
    cfg = settings("fixed")
    model = JointEK(cfg, "EK-PMBM-10")
    empty = Scan(1, DT, [], SPEED, TURN_RATE)
    e = model.step(empty)
    np.testing.assert_allclose(e.mean, move(cfg.initial_mean, DT, SPEED, TURN_RATE))
    assert not e.landmarks
    with pytest.raises(ValueError):
        model.step(empty)
    scans, _ = simulate(529032, "fixed")
    model.step(replace(scans[1], covariance=None))


def test_scoring_cannot_change_posterior():
    scans, ref = simulate(529032, "fixed")
    alt = replace(
        ref, states={k: v + np.array([100, 0, 0, 0, 0]) for k, v in ref.states.items()}
    )

    def run(truth):
        return evaluate(JointEK(settings("fixed"), "EK-PMB-1"), scans[:2], truth)

    x, y = run(ref), run(alt)
    np.testing.assert_array_equal(x[:, :5], y[:, :5])
    assert np.all(y[:, 5] > x[:, 5] + 90)


def test_primary_paper_parameters_and_poisson_thinning():
    from Replication.run import particle_model

    cfg = replace(settings("joint"), particles=6)
    assert cfg.initial_mass == (1.5e-5, 1.5e-5)
    assert cfg.existence_threshold == 1e-4 and cfg.survival_probability == 1
    model = particle_model(cfg, "gnn", "joint", 71)
    assert model.engine.params.poisson_threshold == 0
    model.step(Scan(1, DT, [], SPEED, TURN_RATE))
    for particle in model.poisson:
        assert particle["VA"].weight == pytest.approx(1.5e-6)
        assert 1.5e-6 < particle["SP"].weight <= 1.5e-5


def test_reporting_merge_uses_50_squared_mahalanobis_without_mutating_map():
    from radio_slam import Estimate
    from Replication.readout import merge_report

    def track(i, x):
        return Landmark(
            (1, i), 0.6, (Mode("VA", 1, Gaussian(np.array([x, 0.0, 0.0]), np.eye(3))),)
        )

    est = Estimate(1, 0.5, np.zeros(5), np.eye(5), (track(1, 0), track(2, 7), track(3, 15)))
    merged = merge_report(est)
    assert len(merged.landmarks) == 2 and len(est.landmarks) == 3
    np.testing.assert_allclose(
        sorted(t.best.state.mean[0] for t in merged.landmarks), [3.5, 15]
    )
