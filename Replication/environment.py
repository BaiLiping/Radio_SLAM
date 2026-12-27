"""Generate once, then replay identical paper-scene observations in every filter."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from radio_slam import Scan
from radio_slam.experiments.simulation import Reference

from .waveform import DT, SP, SPEED, STEPS, TURN, VA, generate

DATA = Path(__file__).resolve().parent / "outputs" / "waveform"
TRIALS = 1000
BASE = 529031
AUDIT = (
    "visible",
    "detected",
    "clutter",
    "max_cross_path_correlation",
    "whitened_squared_error",
    "relative_noise_power",
    "beyond_walls",
)


def _batch(i):
    seed = BASE + i
    audit = []
    example = {} if i == 1 else None
    scans, truth = generate(seed, audit=audit, example=example)
    sizes = np.array([len(z.measurements) for z in scans], dtype=np.int32)
    measurements = np.concatenate([s.measurements for s in scans])
    cov = np.concatenate([s.covariance for s in scans])
    # Store only the triangular part of each symmetric matrix.
    p, q = np.tril_indices(5)
    return (
        sizes,
        measurements,
        cov[:, p, q],
        np.array(list(truth.states.values())),
        np.array(audit),
        example,
    )


def build(jobs):
    DATA.mkdir(parents=True, exist_ok=True)
    records, states = [], []
    with ProcessPoolExecutor(jobs) as pool:
        for first in range(1, TRIALS + 1, 100):
            shard = {}
            for i, parts in enumerate(pool.map(_batch, range(first, first + 100)), first):
                sizes, paths, blocks, truth, audit, example = parts
                shard[f"counts_{i}"] = sizes
                shard[f"paths_{i}"] = np.column_stack((paths, blocks))
                records.append(audit)
                states.append(truth)
                if example is not None:
                    np.savez_compressed(DATA / "pilot_example.npz", **example)
            np.savez_compressed(DATA / f"scans_{first:04d}.npz", **shard)
            print(f"Generated {first + 99} of {TRIALS} trajectories", flush=True)
    np.savez_compressed(
        DATA / "truth.npz", states=states, VA=VA, SP=SP, seeds=BASE + np.arange(1, TRIALS + 1)
    )
    np.savez_compressed(DATA / "diagnostics.npz", audit=records, columns=AUDIT)


def load_scans(i):
    if not 1 <= i <= TRIALS:
        raise ValueError("Invalid trial number")
    first = i - (i - 1) % 100
    with np.load(DATA / f"scans_{first:04d}.npz") as pack:
        sizes, rows = pack[f"counts_{i}"], pack[f"paths_{i}"]
    if len(sizes) != STEPS or sum(sizes) != len(rows):
        raise ValueError("Inconsistent scan archive")
    p, q = np.tril_indices(5)
    scans = []
    for k, data in enumerate(np.split(rows, np.cumsum(sizes)[:-1]), 1):
        cov = np.empty((len(data), 5, 5))
        cov[:, p, q] = cov[:, q, p] = data[:, 5:]
        scans.append(Scan(k, k * DT, data[:, :5], SPEED, TURN, covariance=cov))
    return scans


def load_trial(i):
    scans = load_scans(i)
    with np.load(DATA / "truth.npz") as pack:
        truth = Reference(
            dict(enumerate(pack["states"][i - 1], 1)),
            {s.frame_id: s.time_s for s in scans},
            {kind: pack[kind] for kind in ("VA", "SP")},
        )
    return scans, truth


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    build(parser.parse_args().jobs)
