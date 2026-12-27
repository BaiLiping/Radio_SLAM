"""Independent waveform replays: offline BA uses only the saved input scans.

Each invocation can run one method without loading another method's estimates.
The score is computed after estimation. The prior control is specific to iSAM2.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from importlib.metadata import version
from time import perf_counter

import numpy as np

from radio_slam import BundleAdjustment, RadioSLAM
from radio_slam.experiments.simulation import score

from .environment import BASE, DATA, TRIALS, load_trial
from .readout import merge_report
from .run import COLUMNS, fingerprint, settings
from .scenario import config

METHODS = ("isam2", "ba")
GRAPH_COLUMNS = COLUMNS[:12]
BA_STATS = ("initial_cost", "final_cost", "iterations", "converged")


def _scored(estimates, truth):
    reported = [merge_report(e) for e in estimates]
    errors = score(reported, truth)
    return np.array(
        [
            (
                *e.mean,
                r["position_m"],
                r["heading_deg"],
                r["clock_m"],
                r["va_gospa_m"],
                r["sp_gospa_m"],
                *(sum(t.best.kind == kind for t in e.landmarks) for kind in ("VA", "SP")),
            )
            for e, r in zip(reported, errors, strict=True)
        ]
    )


def estimate(scans, method, *, particle_prior=False):
    """Solve using only the requested backend. No reference data are accepted."""
    cfg = config(method, scenario="joint")
    if method == "ba":
        if particle_prior:
            raise ValueError("The particle prior control is specific to iSAM2")
        solver = BundleAdjustment(cfg)
        results = solver.solve(scans)
        stats = solver.stats
        return results, np.array(
            [stats.initial_error, stats.final_error, stats.iterations, stats.converged]
        )
    if method != "isam2":
        raise ValueError(method)
    if particle_prior:
        cfg = replace(settings("joint"), filter_name="isam2")
    solver = RadioSLAM(cfg)
    return [solver.step(scan) for scan in scans], None


def replay(job):
    i, method, control = job
    scans, truth = load_trial(i)
    start = perf_counter()
    estimates, stats = estimate(scans, method, particle_prior=control)
    elapsed = 1000 * (perf_counter() - start)
    assert len(estimates) == len(scans)
    assert all(e.mean[2] == 0 and np.isfinite(e.covariance).all() for e in estimates)
    values = _scored(estimates, truth)
    assert np.isfinite(values).all()
    return fingerprint(scans), values, elapsed, stats


def run(method, jobs, control=False):
    name = "isam2_prior_control" if control else method
    count = 10 if control else TRIALS
    start = perf_counter()
    records = []
    tasks = [(i, method, control) for i in range(1, count + 1)]
    with ProcessPoolExecutor(jobs) as pool:
        for i, result in enumerate(pool.map(replay, tasks), 1):
            records.append(result)
            if i % 50 == 0 or i == count:
                print(name, i, "of", count, round(perf_counter() - start, 1), "s", flush=True)
    inputs, values, elapsed, stats = zip(*records, strict=True)
    extra = {}
    if method == "ba":
        costs = np.stack(stats)
        assert np.all(costs[:, 1] <= costs[:, 0] + 1e-8)
        extra = dict(stats=costs, stats_columns=BA_STATS)
    path = DATA / f"{name}.npz"
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temp,
        inputs=inputs,
        seeds=BASE + np.arange(1, count + 1),
        method=method,
        association="GNN",
        backend="GTSAM iSAM2" if method == "isam2" else "GTSAM LevenbergMarquardtOptimizer",
        gtsam_version=version("gtsam"),
        estimates=np.stack(values),
        elapsed_ms=elapsed,
        columns=GRAPH_COLUMNS,
        workers=jobs,
        particle_prior=control,
        **extra,
    )
    temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--method", choices=METHODS, nargs="+", default=METHODS)
    args = parser.parse_args()
    for method in args.method:
        run(method, args.jobs)
        if method == "isam2":
            run(method, args.jobs, control=True)
