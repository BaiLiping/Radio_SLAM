"""Check the per-lap benchmark's independent batch estimator."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from radio_slam import BundleAdjustment
from radio_slam.experiments.simulation import demo_config, simulate

ROOT = Path(__file__).resolve().parents[1]


def test_benchmark_offers_ba_without_gtsam():
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            """
import sys
sys.modules["gtsam"] = None
from scripts import benchmark
from radio_slam.experiments.simulation import simulate
assert "isam2" not in benchmark.CASES
assert "ba" in benchmark.CASES
benchmark.CASES = ("motion", "ba")
benchmark.simulate = lambda config, seed: simulate(config, seed=seed, frames=5)
assert [r["case"] for r in benchmark.trial(300)] == ["motion", "ba"]
""",
        ],
        cwd=ROOT,
        check=True,
    )


def test_standalone_ba_uses_unlabelled_scans_and_scores_its_own_solution(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from scripts import benchmark

    assert benchmark.CASES.count("ba") == 1
    monkeypatch.setattr(benchmark, "CASES", ("motion", "ba"))
    monkeypatch.setattr(benchmark, "RadioSLAM", lambda *a, **k: pytest.fail("Online solver"))
    original = BundleAdjustment.solve
    scans, truth = simulate(demo_config(), seed=300)
    estimates = []

    def record(self, inputs):
        for a, b in zip(inputs, scans, strict=True):
            np.testing.assert_array_equal(a.measurements, b.measurements)
        estimates.extend(original(self, inputs))
        return estimates

    monkeypatch.setattr(BundleAdjustment, "solve", record)
    motion, batch = benchmark.trial(300)
    assert (motion["case"], batch["case"]) == ("motion", "ba")
    assert len(estimates) == 40
    errors = [e.mean[:3] - truth.states[e.frame_id][:3] for e in estimates]
    expected = np.sqrt(np.mean(np.sum(np.square(errors), axis=1)))
    assert batch["position_m"] == pytest.approx(expected)
    assert batch["first_ess"] is batch["mean_ess"] is None
