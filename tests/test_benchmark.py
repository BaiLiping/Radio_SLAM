"""Check the per-lap benchmark's online and offline iSAM2 rows."""

from pathlib import Path

import numpy as np
import pytest

from radio_slam import RadioSLAM
from radio_slam.experiments.simulation import demo_config, simulate


def test_benchmark_adjusts_the_same_graph_and_scores_each_trajectory(monkeypatch):
    pytest.importorskip("gtsam")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import benchmark

    assert benchmark.CASES[-2:] == ("isam2", "isam2-ba")
    # Skip unrelated particle experiments and track the actual session used.
    monkeypatch.setattr(benchmark, "CASES", ("motion", "isam2", "isam2-ba"))
    sessions, online, adjusted = [], [], []

    class RecordingSLAM(RadioSLAM):
        def step(self, scan):
            if not sessions:
                sessions.append(self)
            assert self is sessions[0]
            online.append(super().step(scan))
            return online[-1]

        def bundle_adjust(self):
            assert self is sessions[0] and len(online) == 40
            adjusted.extend(super().bundle_adjust())
            return adjusted

    monkeypatch.setattr(benchmark, "RadioSLAM", RecordingSLAM)
    rows = benchmark.trial(300)
    assert tuple(row["case"] for row in rows) == benchmark.CASES
    _, truth = simulate(demo_config(), seed=300)
    for row, estimates in zip(rows[1:], (online, adjusted), strict=True):
        assert len(estimates) == 40
        errors = [e.mean[:3] - truth.states[e.frame_id][:3] for e in estimates]
        expected = np.sqrt(np.mean(np.sum(np.square(errors), axis=1)))
        assert row["position_m"] == pytest.approx(expected)
        assert row["first_ess"] is row["mean_ess"] is None
    assert rows[1]["position_m"] != pytest.approx(rows[2]["position_m"])
    for before, after in zip(online, adjusted, strict=True):
        assert {t.label for t in before.landmarks} == {t.label for t in after.landmarks}
