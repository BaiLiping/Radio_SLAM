"""Small end-to-end check of the additional graph comparison on archived inputs."""

import numpy as np
import pytest

from .environment import load_trial
from .isam2 import GRAPH_COLUMNS, STATS, replay
from .run import fingerprint

pytest.importorskip("gtsam")


def test_same_lap_with_frozen_online_and_two_post_lap_trajectories():
    scans, truth = load_trial(1)
    result = replay(1)
    assert result["inputs"] == fingerprint(scans)
    assert result["online"].shape == result["batch"].shape == (40, len(GRAPH_COLUMNS))
    assert result["smoothed"].shape == (40, 8)
    stats = dict(zip(STATS, result["stats"], strict=True))
    assert 0 < stats["iterations"] <= 50
    assert stats["final_cost"] <= stats["initial_cost"]
    reference = np.stack(list(truth.states.values()))
    for stage in ("online", "smoothed", "batch"):
        series = result[stage]
        assert np.all(series[:, 2] == 0)
        np.testing.assert_allclose(
            series[:, 5], np.linalg.norm(series[:, :3] - reference[:, :3], axis=1)
        )
    # iSAM2 re-estimates earlier poses as it adds factors. Its last pose
    # already includes every scan when it is returned online.
    np.testing.assert_allclose(result["online"][-1, :5], result["smoothed"][-1, :5])
    assert not np.allclose(result["online"][0, :5], result["smoothed"][0, :5])
