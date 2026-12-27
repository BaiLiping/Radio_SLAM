"""Replay the archived OFDM experiment through iSAM2 and fixed-association BA.

Run from the repository root with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m Replication.isam2 --jobs 8. The baseline uses the public iSAM2
landmark birth settings, with the same motion and radio inputs as the EK runs.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from time import perf_counter

import numpy as np

from radio_slam import RadioSLAM
from radio_slam.experiments.simulation import score
from radio_slam.shared.geometry import wrap

from .environment import BASE, DATA, TRIALS, load_trial
from .readout import merge_report
from .run import COLUMNS, fingerprint, settings
from .scenario import config

METHODS = ("isam2", "isam2-ba")
GRAPH_COLUMNS = COLUMNS[:12]
STATS = (
    "initial_cost",
    "final_cost",
    "iterations",
    "factor_count",
    "online_ms_per_scan",
    "ba_ms_per_lap",
)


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


def replay(i, *, particle_prior=False):
    scans, truth = load_trial(i)
    cfg = config("isam2", scenario="joint")
    if particle_prior:
        cfg = replace(settings("joint"), filter_name="isam2")
    model = RadioSLAM(cfg)
    start = perf_counter()
    online = [model.step(s) for s in scans]
    online_ms = (perf_counter() - start) * 1000 / len(scans)
    # Isolate smoothing from the extra effect of LM. The last incremental
    # estimate already includes later observations for the earlier poses.
    smoother = model.smoother
    incremental = model.engine.calculateEstimate()
    smoothed = np.stack([f.pose.evaluate(incremental.atVector)[0] for f in smoother.frames])
    factors = model.engine.getFactorsUnsafe().size()
    start = perf_counter()
    adjusted = model.bundle_adjust()
    batch_ms = (perf_counter() - start) * 1000
    stats = smoother.bundle_stats
    assert len(online) == len(adjusted) == len(scans)
    assert model.engine.getFactorsUnsafe().size() == factors
    for a, b in zip(online, adjusted, strict=True):
        assert a.isam2_association == b.isam2_association
        assert [(t.label, t.best.kind) for t in a.landmarks] == [
            (t.label, t.best.kind) for t in b.landmarks
        ]
        assert a.mean[2] == b.mean[2] == 0.0
        assert np.isfinite(b.covariance).all()
    # Scoring truth is read only after both estimators are finished.
    result = np.stack([_scored(x, truth) for x in (online, adjusted)])
    delta = smoothed - np.stack(list(truth.states.values()))
    diagnostics = np.column_stack(
        (
            smoothed,
            np.linalg.norm(delta[:, :3], axis=1),
            np.abs(np.rad2deg(wrap(delta[:, 3]))),
            np.abs(delta[:, 4]),
        )
    )
    assert np.isfinite(result).all() and np.isfinite(diagnostics).all()
    return dict(
        inputs=fingerprint(scans),
        online=result[0],
        batch=result[1],
        smoothed=diagnostics,
        stats=np.array(
            [
                stats.initial_error,
                stats.final_error,
                stats.iterations,
                factors,
                online_ms,
                batch_ms,
            ]
        ),
    )


def worker(job):
    i, folder, control = job
    file = folder / f"{i:04d}.npz"
    if not file.exists():
        record = replay(i, particle_prior=control)
        temp = file.with_suffix(".tmp.npz")
        np.savez(temp, **record)
        temp.replace(file)
    return i


def run(jobs, control=False):
    name = "isam2_prior_control" if control else "isam2"
    count = 10 if control else TRIALS
    folder = DATA / f".{name}-work"
    folder.mkdir(exist_ok=True)
    start = perf_counter()
    with ProcessPoolExecutor(jobs) as pool:
        for i in pool.map(worker, [(i, folder, control) for i in range(1, count + 1)]):
            if i % 50 == 0 or i == count:
                print(name, i, "of", count, round(perf_counter() - start, 1), "s", flush=True)
    records = []
    for i in range(1, count + 1):
        with np.load(folder / f"{i:04d}.npz") as f:
            records.append(dict(f))
    out = {k: np.stack([r[k] for r in records]) for k in records[0]}
    with np.load(DATA / "waveform_ek.npz") as f:
        np.testing.assert_array_equal(out["inputs"], f["inputs"][:count])
    assert np.all(out["stats"][:, 1] <= out["stats"][:, 0] + 1e-8)
    path = DATA / f"{name}.npz"
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temp,
        **out,
        seeds=BASE + np.arange(1, count + 1),
        columns=GRAPH_COLUMNS,
        stats_columns=STATS,
        workers=jobs,
        particle_prior=control,
    )
    temp.replace(path)
    for i in range(1, count + 1):
        (folder / f"{i:04d}.npz").unlink()
    folder.rmdir()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    run(args.jobs)
    run(args.jobs, control=True)
