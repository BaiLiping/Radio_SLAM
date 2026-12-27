"""Measure incremental and post-lap latency separately on the first saved lap."""

from time import perf_counter

import numpy as np

from radio_slam import RadioSLAM

from .environment import DATA, load_scans
from .readout import merge_report
from .run import fingerprint
from .scenario import config
from .summarize import save_csv


def benchmark():
    scans = load_scans(1)
    cfg = config("isam2", scenario="joint")
    with np.load(DATA / "isam2.npz") as f:
        assert fingerprint(scans) == f["inputs"][0]
        expected = f["online"][0, :, :5], f["batch"][0, :, :5]
    rows = []
    for repeat in range(4):  # one warm-up, then three timed laps
        model = RadioSLAM(cfg)
        steps = []
        poses = []
        for scan in scans:
            start = perf_counter()
            estimate = merge_report(model.step(scan))
            steps.append((perf_counter() - start) * 1000)
            poses.append(estimate.mean)
        start = perf_counter()
        offline = [merge_report(e) for e in model.bundle_adjust()]
        batch_ms = (perf_counter() - start) * 1000
        np.testing.assert_allclose(poses, expected[0], rtol=0, atol=1e-8)
        np.testing.assert_allclose([e.mean for e in offline], expected[1], rtol=0, atol=1e-8)
        if repeat:
            rows.append(
                [
                    repeat,
                    len(scans),
                    np.mean(steps),
                    np.sum(steps),
                    batch_ms,
                    np.sum(steps) + batch_ms,
                ]
            )
    save_csv(
        DATA / "isam2_timing.csv",
        [
            "repeat",
            "steps",
            "online_ms_per_scan",
            "online_ms_per_lap",
            "extra_batch_ms_per_lap",
            "total_ms_per_lap",
        ],
        rows,
    )
    print(
        "Mean times (ms): online per scan, online per lap, BA per lap, total per lap",
        np.mean(rows, axis=0)[2:],
    )


if __name__ == "__main__":
    benchmark()
