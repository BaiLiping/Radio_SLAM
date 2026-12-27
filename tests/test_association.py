"""Small association graphs with hand-enumerated normalizing constants."""

from unittest.mock import patch

import numpy as np
import pytest
from rfs_filters.filters.pmbm import Hypothesis
from rfs_filters.util.bernoulli import Alternatives
from rfs_filters.util.gaussian import Gaussian

from radio_slam import Landmark, Mode, RadioSLAM
from radio_slam.experiments.simulation import demo_config
from radio_slam.pmbm_slam.association import pmb_update, pmbm_update
from radio_slam.pmbm_slam.tracks import extract


def track(label, existence=1.0, x=0.0, pv=0.4):
    return Landmark(
        (1, label),
        existence,
        tuple(
            Mode(kind, pk, Gaussian(np.array([x, y, 5.0]), np.eye(3)))
            for kind, pk, y in (("VA", pv, 8), ("SP", 1 - pv, -8))
            if pk > 0
        ),
    )


def backend(name, **options):
    return RadioSLAM(demo_config(filter_name=name, particles=2, **options), seed=1).engine


def competition():
    t0, t1 = track(0), track(1)
    a = Alternatives(0.2, track(0, 0.3), np.array([3.0]), {0: track(0, x=1.0)})
    b = Alternatives(0.4, track(1, 0.2), np.array([4.0]), {0: track(1, x=2.0)})
    return Hypothesis(1.0, (t0, t1)), {t0: a, t1: b}, np.array([0.6]), {0: track(2, 0.5)}


@pytest.mark.parametrize(("name", "k"), [("pmbm", 3), ("gnn-pmb", 1)])
def test_ranked_children_compete_for_one_measurement_and_restore_unused_weight(name, k):
    engine = backend(name)
    parent, choices, new, born = competition()
    with (
        patch.object(engine, "children", wraps=engine.children) as children,
        patch.object(engine, "prune", wraps=engine.prune) as prune,
    ):
        updated, score = pmbm_update(engine, [parent], choices, new, born)
    children.assert_called_once()
    prune.assert_called_once()
    # The possible assignments are track 0, track 1, or neither.
    expected = np.array([3 * 0.4, 4 * 0.2, 0.2 * 0.4 * 0.6])[:k]
    assert np.exp(score) == pytest.approx(sum(expected))
    np.testing.assert_allclose([h.weight for h in updated], expected / expected.sum())
    assert len(updated) == k
    for h in updated:
        assert sum(t.existence == 1 for t in h.tracks) <= 1
        assert (born[0] in h.tracks) == (len(h.tracks) == 3)


def test_pmbm_global_top_k_across_parents_scores_before_probability_pruning():
    engine = backend("pmbm", max_hypotheses=2, hypothesis_threshold=0.45)
    parent, choices, new, born = competition()
    a, b = parent.tracks
    parents = [Hypothesis(0.3, (a,)), Hypothesis(0.7, (b,))]
    result, score = pmbm_update(engine, parents, choices, new, born)
    assert np.exp(score) == pytest.approx(0.3 * 3 + 0.7 * 4)
    assert len(result) == 1 and result[0].weight == 1
    assert result[0].tracks == (choices[b].detected[0],)


def test_pmb_bethe_is_exact_for_a_tree_and_calls_tomb():
    engine = backend("pmb")
    parent, choices, new, born = competition()
    with (
        patch.object(engine, "belief_propagation", wraps=engine.belief_propagation) as bp,
        patch.object(engine, "tomb", wraps=engine.tomb) as tomb,
    ):
        updated, score = pmb_update(engine, parent, choices, new, born, 0.0)
    bp.assert_called_once()
    tomb.assert_called_once()
    masses = np.array([3 * 0.4, 4 * 0.2, 0.2 * 0.4 * 0.6])
    assert np.exp(score) == pytest.approx(masses.sum())
    p0, p1, unused = masses / masses.sum()
    tracks = updated[0].tracks
    assert [t.existence for t in tracks] == pytest.approx(
        [p0 + (1 - p0) * 0.3, p1 + (1 - p1) * 0.2, unused * 0.5]
    )
    assert tracks[0].best.state.mean[0] == pytest.approx(p0 / tracks[0].existence)


def test_pmb_marks_are_conditional_on_existence_and_association():
    engine = backend("pmb")
    t = track(1)
    choice = Alternatives(
        0.5, track(1, 0.3, pv=0.1), np.array([0.5]), {0: track(1, x=2, pv=0.9)}
    )
    (updated,), score = pmb_update(
        engine, Hypothesis(1, (t,)), {t: choice}, np.ones(1), {}, 0.0
    )
    assert score == pytest.approx(0)
    (result,) = updated.tracks
    assert result.existence == pytest.approx(0.65)
    assert result.best.kind == "VA"
    assert result.best.probability == pytest.approx((0.15 * 0.1 + 0.5 * 0.9) / 0.65)
    assert result.best.state.mean[0] == pytest.approx(2 * 0.5 * 0.9 / (0.15 * 0.1 + 0.5 * 0.9))
    assert result.best.state.mean[1] == pytest.approx(8.0)


def test_extract_marginalizes_existences_and_between_particle_variance():
    maps = [
        [Hypothesis(0.5, (track(1, 0.8, x=2),)), Hypothesis(0.5, ())],
        [Hypothesis(1, (track(1, 0.6, x=4),))],
    ]
    weights = np.array([0.6, 0.4])
    (t,) = extract(maps, weights, 0.4)
    assert t.existence == pytest.approx(0.48)
    assert t.best.kind == "SP"
    assert t.best.probability == pytest.approx(0.6)
    assert t.best.state.mean[0] == pytest.approx(3.0)
    assert t.best.state.covariance[0, 0] == pytest.approx(2.0)
    assert not extract(maps, weights, 0.5)
