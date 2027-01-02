"""Evaluate the signal tracker separately with and without survey displacements."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from radio_slam.experiments.indoor import _controls
from radio_slam.io import write_csv, write_json, write_jsonl
from radio_slam.shared.geometry import wrap

from .indoor_direct import BeamLikelihood, IndoorDirectSLAM
from .indoor_iq import checksums

# The two receiver-only runs remove all reflected feedback.
MODES = {
    "radio": (False, True),
    "radio-pa": (False, False),
    "survey": (True, True),
    "survey-pa": (True, False),
}


def survey(path):
    with path.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if [(int(r["frame_index"]), int(r["position"])) for r in rows] != [
        (i, i + 1) for i in range(45)
    ]:
        raise ValueError("Expected survey frames 0 to 44 in position order")

    def poses(name):
        return np.array(
            [
                [
                    float(r[name + "_x_m"]),
                    float(r[name + "_y_m"]),
                    np.deg2rad(float(r[name + "_yaw_deg"])),
                ]
                for r in rows
            ]
        )

    tx, rx = poses("tx"), poses("rx")
    if not (np.isfinite(rx).all() and np.isfinite(tx).all() and np.all(tx == tx[0])):
        raise ValueError("Expected finite poses and a fixed transmitter")
    return tx[0], rx


def observation(source, number, tx_yaw):
    file = source / f"pos{number:02d}.npz"
    with np.load(file, allow_pickle=False) as data:
        if data["position"].item() != number:
            raise ValueError(f"Incorrect position in {file}")
        hashes = checksums()
        if len(data["files"]) != 2:
            raise ValueError(f"Expected two source files for {file}")
        for ch, raw, digest in zip("IQ", data["files"], data["sha256"], strict=True):
            if not raw.startswith(f"pos{number}_{ch}_") or hashes.get(raw) != digest:
                raise ValueError(f"Unexpected recording identity for {file}")
        field = BeamLikelihood(data["iq"], data["ranges"], data["tx"], data["rx"], tx_yaw)
        inputs = dict(
            position=number,
            raw_files=data["files"].tolist(),
            raw_sha256=data["sha256"].tolist(),
            profiles_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
        )
    return field, inputs


def estimate(source, tx, start, controls, seeds):
    """Use a common sweep for every run. Only the survey branch receives controls."""
    trackers = {
        (mode, seed): IndoorDirectSLAM(tx[:2], start, seed=seed, mapping=mapping)
        for mode, (_, mapping) in MODES.items()
        for seed in seeds
    }
    inputs, records = [], []
    for frame in range(45):
        field, info = observation(source, frame + 1, tx[2])
        inputs.append(info)
        for (mode, seed), tracker in trackers.items():
            step = controls[frame] if MODES[mode][0] else None
            result = tracker.step(field, step)
            records.append(
                dict(frame_id=frame, position=frame + 1, mode=mode, seed=seed, **result)
            )
        if (frame + 1) % 5 == 0:
            print(f"Processed {frame + 1}/45 sweeps", flush=True)
    return inputs, records


def evaluate(records, truth, seeds):
    """Join the survey coordinates after tracking, including the fixed initial pose."""
    frames, summary = [], []
    for seed in seeds:
        for mode in MODES:
            rows = [r for r in records if r["seed"] == seed and r["mode"] == mode]
            if [r["frame_id"] for r in rows] != list(range(45)):
                raise ValueError("Expected one estimate per position")
            x = np.array([r["pose"] for r in rows])
            error = np.linalg.norm(x[:, :2] - truth[:, :2], axis=1)
            yaw = np.rad2deg(wrap(x[:, 2] - truth[:, 2]))
            for i, r in enumerate(rows):
                frames.append(
                    dict(
                        mode=mode,
                        seed=seed,
                        frame_id=i,
                        position=i + 1,
                        x_m=x[i, 0],
                        y_m=x[i, 1],
                        yaw_deg=np.rad2deg(x[i, 2]),
                        reference_x_m=truth[i, 0],
                        reference_y_m=truth[i, 1],
                        position_error_m=error[i],
                        yaw_error_deg=abs(yaw[i]),
                        va_count=len(r["va"]),
                        ess=r["ess"],
                        xy_std_m=r["xy_std_m"],
                    )
                )
            summary.append(
                dict(
                    mode=mode,
                    seed=seed,
                    position_rmse_m=np.sqrt(np.mean(error**2)),
                    after_start_rmse_m=np.sqrt(np.mean(error[1:] ** 2)),
                    median_error_m=np.median(error),
                    max_error_m=error.max(),
                    worst_position=int(error.argmax()) + 1,
                    yaw_rmse_deg=np.sqrt(np.mean(yaw**2)),
                    final_va_count=len(rows[-1]["va"]),
                )
            )
    return frames, summary


def run(source, data, output, seeds):
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Please use a new or empty output directory")
    if not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds):
        raise ValueError("Use distinct nonnegative filter seeds")
    tx, truth = survey(data / "survey.csv")
    controls = [None] + [_controls(p, q) for p, q in zip(truth[:-1], truth[1:], strict=True)]
    inputs, records = estimate(source, tx, truth[0], controls, seeds)
    frames, summary = evaluate(records, truth, seeds)
    output.mkdir(parents=True, exist_ok=True)
    write_json(
        output / "inputs.json",
        dict(
            source="10.21227/xskh-dk87",
            station=tx.tolist(),
            start=truth[0].tolist(),
            survey_sha256=hashlib.sha256((data / "survey.csv").read_bytes()).hexdigest(),
            signals=inputs,
        ),
    )
    write_jsonl(output / "estimates.jsonl", records)
    write_csv(output / "frames.csv", frames)
    write_csv(output / "summary.csv", summary)
    for mode in MODES:
        errors = [s["position_rmse_m"] for s in summary if s["mode"] == mode]
        print(
            f"{mode:10}  mean position RMSE {np.mean(errors):.4f} m  range {min(errors):.4f} to {max(errors):.4f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--signals", type=Path, required=True, help="Directory written by Experiment.indoor_iq"
    )
    parser.add_argument(
        "--data", type=Path, required=True, help="Survey directory containing survey.csv"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(123, 128)))
    args = parser.parse_args()
    run(args.signals, args.data, args.output, args.seeds)
