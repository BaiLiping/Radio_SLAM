"""Replays of the two independent solvers on archived OFDM inputs."""

import numpy as np
import pytest

from . import graph_trials
from .environment import load_trial
from .graph_trials import BA_STATS, GRAPH_COLUMNS, replay
from .run import fingerprint


@pytest.mark.parametrize("method", ["ba", "isam2"])
def test_replay_one_solver_without_using_the_other(method, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("A standalone replay cannot initialize the other solver")

    if method == "isam2":
        pytest.importorskip("gtsam")
    monkeypatch.setattr(
        graph_trials, "RadioSLAM" if method == "ba" else "BundleAdjustment", forbidden
    )
    scans, truth = load_trial(1)
    digest, values, _, stats = replay((1, method, False))
    assert digest == fingerprint(scans)
    assert values.shape == (len(scans), len(GRAPH_COLUMNS))
    assert np.all(values[:, 2] == 0)
    reference = np.stack(list(truth.states.values()))
    np.testing.assert_allclose(
        values[:, 5], np.linalg.norm(values[:, :3] - reference[:, :3], axis=1)
    )
    if method == "ba":
        result = dict(zip(BA_STATS, stats, strict=True))
        assert 0 < result["iterations"] <= 50
        assert result["final_cost"] < result["initial_cost"]
        assert result["converged"]
    else:
        assert stats is None


def test_ba_cannot_use_isam2_prior_control():
    with pytest.raises(ValueError, match="specific to iSAM2"):
        graph_trials.estimate([], "ba", particle_prior=True)


def test_frame_report_includes_independent_methods_and_uses_frame_rmse(tmp_path):
    import csv

    pytest.importorskip("matplotlib")
    from .run import CAP10, EK, GNN, RBP
    from .wave_report import frame_comparison

    methods = [*EK, GNN, CAP10, RBP, "isam2", "ba"]
    values = {m: np.zeros((2, 40, len(GRAPH_COLUMNS))) for m in methods}
    values["ba"][:, 0, 5] = [3, 4]
    values["isam2"][:, -1, 5] = [2, 2]
    values["ba"][0, -1, 10:12] = [4, 4]
    frame_comparison(values, tmp_path)
    with (tmp_path / "frame-results.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 40 * len(methods)
    index = {(int(r["frame"]), r["method"]): r for r in rows}
    assert set(index) == {(i, m) for i in range(1, 41) for m in methods}
    assert float(index[1, "ba"]["position_rmse_m"]) == pytest.approx(np.sqrt(12.5))
    assert float(index[40, "isam2"]["position_rmse_m"]) == 2
    assert int(index[40, "ba"]["both_counts_correct"]) == 1
    assert (
        "iSAM2 online | Standalone BA (offline)" in (tmp_path / "frame-results.md").read_text()
    )
