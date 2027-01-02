"""Run Direct-SLAM on the noisy OFDM grids and compare paired trajectories."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from bayesian_filter.metrics import calculate_gospa

from radio_slam.shared.geometry import wrap

from .direct_slam import OFDMDirectSLAM
from .environment import BASE, DATA, TRIALS
from .scenario import DT, SPEED, STEPS, TURN_RATE, config
from .summarize import LABELS, per_trial, read_results, save_csv
from .waveform import received_grids

NAME = "Direct-SLAM (OFDM)"
METRICS = ("position_rmse_m", "heading_rmse_deg", "clock_rmse_m")


def estimate(i):
    """Run a complete trial without opening any scan, reference or estimate files."""
    solver = OFDMDirectSLAM(config(), seed=7100 + i)
    digest = hashlib.sha256()
    poses, anchors, ess = [], [], []
    for frame, y in enumerate(received_grids(BASE + i), 1):
        digest.update(y.astype("<c16", copy=False).tobytes())
        result = solver.step(y, DT, SPEED, TURN_RATE)
        poses.append(result.pose)
        ess.append(result.ess)
        for point, mass in zip(result.virtual_anchors, result.existence, strict=True):
            anchors.append((i, frame, *point, mass))
    return digest.hexdigest(), poses, ess, np.asarray(anchors).reshape(-1, 6)


def score(output, records):
    """Load scoring truth and archived baselines only after all estimation has finished."""
    identities, states, ess, declarations = zip(*records, strict=True)
    count = len(records)
    seeds = BASE + np.arange(1, count + 1)
    states = np.array(states)
    anchors = np.concatenate(declarations)
    if states.shape != (count, STEPS, 5) or not np.isfinite(states).all():
        raise ValueError("Incomplete Direct-SLAM trajectories")
    with np.load(DATA / "truth.npz") as archive:
        np.testing.assert_array_equal(archive["seeds"][:count], seeds)
        truth, va = archive["states"][:count], archive["VA"]
    delta = states - truth
    errors = np.stack(
        (
            np.linalg.norm(delta[:, :, :3], axis=2),
            abs(np.rad2deg(wrap(delta[:, :, 3]))),
            abs(delta[:, :, 4]),
        ),
        axis=2,
    )
    final = [a[a[:, 1] == STEPS, 2:5] for a in declarations]
    distances = [calculate_gospa(va, points, c=20, dimensions=3).distance for points in final]
    np.savez_compressed(
        output / "estimates.npz",
        seeds=seeds,
        signal_sha256=identities,
        states=states,
        effective_particles=ess,
        anchors=anchors,
        anchor_columns=["trial", "frame", "x_m", "y_m", "z_m", "existence"],
    )
    trials = np.sqrt(np.mean(errors**2, axis=1))
    save_csv(
        output / "trials.csv",
        ("seed", *METRICS, "final_va_count", "final_va_gospa_m"),
        [
            (s, *row, len(a), g)
            for s, row, a, g in zip(seeds, trials, final, distances, strict=True)
        ],
    )
    baseline = read_results({"waveform": ("ek", "gnn", "cap10", "rbp", "isam2", "ba")}, DATA)[
        "waveform"
    ]
    summary, curves = [], []
    for n in sorted({min(10, count), count}):
        for key, rows in baseline.items():
            if len(rows) >= n:
                summary.append((n, LABELS[key], *per_trial(rows[:n]).mean(axis=0)))
                curves.extend(
                    (n, LABELS[key], step, *v)
                    for step, v in enumerate(np.sqrt(np.mean(rows[:n, :, 5:8] ** 2, axis=0)), 1)
                )
        summary.append((n, NAME, *trials[:n].mean(axis=0)))
        curves.extend(
            (n, NAME, step, *v)
            for step, v in enumerate(np.sqrt(np.mean(errors[:n] ** 2, axis=0)), 1)
        )
    save_csv(output / "summary.csv", ("trials", "method", *METRICS), summary)
    save_csv(output / "frames.csv", ("trials", "method", "frame", *METRICS), curves)
    for n, label, position, _, _ in summary:
        print(f"{n:4} laps | {label:27} | {position:.4f} m")
    print(
        f"Final VA GOSPA {np.mean(distances):.3f} m | correct counts {sum(len(a) == len(va) for a in final)}/{count}"
    )


def run(output, trials, jobs):
    if not 1 <= trials <= TRIALS or jobs < 1:
        raise ValueError("Choose 1 to 1000 trials and positive jobs")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Choose an empty output directory ({output})")
    records = []
    with ProcessPoolExecutor(jobs) as pool:
        for i, record in enumerate(pool.map(estimate, range(1, trials + 1)), 1):
            records.append(record)
            if i % 50 == 0:
                print(f"Direct-SLAM | {i}/{trials} laps", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    score(output, records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.output, args.trials, args.jobs)
