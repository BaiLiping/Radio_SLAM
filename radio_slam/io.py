"""Portable replay inputs and per-scan posterior outputs."""

import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .model import Config, Scan


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8") as file:
        for record in rows:
            file.write(json.dumps(record, allow_nan=False) + "\n")


def scan_record(scan):
    record = asdict(scan)
    record["measurements"] = scan.measurements.tolist()
    if scan.covariance is None:
        del record["covariance"]
    else:
        record["covariance"] = scan.covariance.tolist()
    return record


def read_config(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != {"config", "filter_seed"}:
        raise ValueError("Expected config and filter_seed in the replay settings")
    seed = data["filter_seed"]
    if type(seed) is not int or seed < 0:
        raise ValueError("filter_seed must be a nonnegative integer")
    try:
        return Config(**data["config"]), seed
    except (ValueError, TypeError) as error:
        raise ValueError(f"Invalid filter config in {path} ({error})") from error


def read_scans(path):
    """Yield only unlabelled Scan records. Unknown fields fail closed."""
    with Path(path).open(encoding="utf-8") as file:
        for line_no, line in enumerate(file, 1):
            if line.strip():
                try:
                    scan = Scan(**json.loads(line))
                except (ValueError, TypeError) as error:
                    raise ValueError(
                        f"Invalid scan on line {line_no} of {path} ({error})"
                    ) from error
                yield scan


def estimate_record(e):
    record = dict(
        frame_id=e.frame_id,
        time_s=e.time_s,
        mean=e.mean.tolist(),
        covariance=e.covariance.tolist(),
        effective_particles=e.effective_particles,
        resampled=e.ancestors is not None,
        converged=bool(e.converged),
        landmarks=[
            dict(
                label=track.label,
                existence=track.existence,
                modes=[
                    dict(
                        kind=mode.kind,
                        probability=mode.probability,
                        mean=mode.state.mean.tolist(),
                        covariance=mode.state.covariance.tolist(),
                    )
                    for mode in track.modes
                ],
            )
            for track in e.landmarks
        ],
    )
    if e.bp_association is not None:
        graph = e.bp_association
        record["bp"] = dict(
            labels=e.bp_labels,
            miss=graph.miss.tolist(),
            hit=graph.hit.tolist(),
            birth=graph.birth.tolist(),
            unused=graph.unused.tolist(),
            to_track=graph.to_track.tolist(),
            iterations=graph.iterations,
        )
    return record


def save_results(output, config, seed, estimates):
    """Save a replayable configuration and posterior, with no simulator dependencies."""
    write_json(output / "config.json", dict(config=asdict(config), filter_seed=seed))
    write_jsonl(output / "estimates.jsonl", map(estimate_record, estimates))
    rows = []
    for e in estimates:
        rows.append(
            dict(
                frame_id=e.frame_id,
                time_s=e.time_s,
                x_m=e.mean[0],
                y_m=e.mean[1],
                z_m=e.mean[2],
                heading_rad=e.mean[3],
                clock_m=e.mean[4],
                va=sum(t.best.kind == "VA" for t in e.landmarks),
                sp=sum(t.best.kind == "SP" for t in e.landmarks),
                effective_particles=e.effective_particles,
                resampled=e.ancestors is not None,
                converged=e.converged,
            )
        )
        if e.bp_association is not None:
            rows[-1]["bp_iterations"] = e.bp_association.iterations
    write_csv(output / "trajectory.csv", rows)
    # Row t contains the posterior before resampling. The ancestor vector
    # maps the next population back to this row and is identity if skipped.
    arrays = {
        key: np.stack([getattr(e, key) for e in estimates])
        for key in (
            "frame_id",
            "time_s",
            "particles",
            "weights",
            "log_likelihoods",
            "log_proposal_correction",
            "hypothesis_counts",
        )
    }
    identity = np.arange(config.particles)
    arrays["ancestors"] = np.stack(
        [identity if e.ancestors is None else e.ancestors for e in estimates]
    )
    np.savez_compressed(output / "particles.npz", **arrays)


def matlab_scans(
    path,
    *,
    variable="measurements",
    first_frame=1,
    first_time,
    period,
    speed=0.0,
    turn_rate=0.0,
    climb_rate=0.0,
):
    """Import a MATLAB cell vector of 5 x M radio scans, with explicit timing.

    Only the requested measurement variable is read. Cell zero corresponds
    to first_time, independent of how a separate truth array is indexed.
    """
    from scipy.io import loadmat

    if not 0 < period < np.inf:
        raise ValueError("period must be positive and finite")
    data = loadmat(path, variable_names=[variable])
    if variable not in data:
        raise ValueError(f"No measurement variable {variable!r} in {path}")
    cells = data[variable]
    if cells.dtype != object or cells.ndim != 2 or 1 not in cells.shape or not cells.size:
        raise ValueError("Expected a nonempty MATLAB row or column cell vector")
    for i, cell in enumerate(cells.ravel()):
        if cell.shape == (0, 0):
            cell = np.empty((5, 0))
        if cell.ndim != 2 or cell.shape[0] != 5 or not np.isrealobj(cell):
            raise ValueError(f"Expected a real 5 by M path matrix at MATLAB cell {i + 1}")
        yield Scan(
            first_frame + i, first_time + i * period, cell.T, speed, turn_rate, climb_rate
        )
