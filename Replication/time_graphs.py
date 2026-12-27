"""Measure standalone batch and online iSAM2 latency on the same saved lap."""

import argparse
from time import perf_counter

import numpy as np

from radio_slam import BundleAdjustment, RadioSLAM

from .environment import DATA, load_scans
from .graph_trials import METHODS
from .readout import merge_report
from .run import fingerprint
from .scenario import config
from .summarize import save_csv


def benchmark(method):
    scans = load_scans(1)
    cfg = config(method, scenario="joint")
    with np.load(DATA / f"{method}.npz") as f:
        assert fingerprint(scans) == f["inputs"][0]
        expected = f["estimates"][0, :, :5]
    rows = []
    for repeat in range(4):  # one warm-up, then three timed laps
        start = perf_counter()
        if method == "ba":
            estimates = [merge_report(e) for e in BundleAdjustment(cfg).solve(scans)]
        else:
            model = RadioSLAM(cfg)
            estimates = [merge_report(model.step(scan)) for scan in scans]
        elapsed = (perf_counter() - start) * 1000
        np.testing.assert_allclose([e.mean for e in estimates], expected, rtol=0, atol=1e-8)
        if repeat:
            rows.append([repeat, len(scans), elapsed, elapsed / len(scans)])
    save_csv(
        DATA / f"{method}_timing.csv",
        ["repeat", "steps", "ms_per_lap", "ms_per_scan_amortized"],
        rows,
    )
    print(method, "mean ms per lap", np.mean(rows, axis=0)[2])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, nargs="+", default=METHODS)
    for name in parser.parse_args().method:
        benchmark(name)
