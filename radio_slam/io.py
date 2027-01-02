"""Portable replay inputs and per-scan posterior outputs."""

import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .direct_slam import DirectConfig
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
    if scan.planar:
        del record["climb_rate"]
    else:
        del record["planar"]
    if not scan.lateral_speed:
        del record["lateral_speed"]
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
        settings = data["config"]
        if isinstance(settings, dict) and settings.get("filter_name") == "direct-slam":
            if not 2001 <= seed <= 2100:
                raise ValueError("Direct-SLAM filter_seed must be 2001 to 2100")
            return DirectConfig(**settings), seed
        # Older indoor replays stored a common, deterministic height in the
        # 3D container. Remove just that coordinate, never a free state.
        if (
            isinstance(settings, dict)
            and np.shape(settings.get("measurement_std")) == (3,)
            and np.shape(settings.get("base_station")) == (3,)
            and all(
                np.shape(settings.get(k)) == (5,)
                for k in ("initial_mean", "initial_std", "process_std")
            )
        ):
            if (
                settings["initial_mean"][2] != settings["base_station"][2]
                or settings["initial_std"][2]
                or settings["process_std"][2]
            ):
                raise ValueError("Legacy planar replays require a fixed common height")
            for key in ("base_station", "initial_mean", "initial_std", "process_std"):
                del settings[key][2]
        return Config(**settings), seed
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
        resampled=None if e.particles is None else e.ancestors is not None,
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
    if e.isam2_association is not None:
        record["isam2"] = dict(paths=[asdict(path) for path in e.isam2_association])
    if e.bundle_association is not None:
        record["ba"] = dict(paths=[asdict(path) for path in e.bundle_association])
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
                **(
                    {}
                    if config.planar
                    else dict(z_m=e.mean[2], height_std_m=np.sqrt(e.covariance[2, 2]))
                ),
                heading_rad=e.mean[-2],
                clock_m=e.mean[-1],
                va=sum(t.best.kind == "VA" for t in e.landmarks),
                sp=sum(t.best.kind == "SP" for t in e.landmarks),
                effective_particles=e.effective_particles,
                resampled=None if e.particles is None else e.ancestors is not None,
                converged=e.converged,
            )
        )
        if e.bp_association is not None:
            rows[-1]["bp_iterations"] = e.bp_association.iterations
        paths = (
            e.bundle_association if e.bundle_association is not None else e.isam2_association
        )
        if paths is not None:
            rows[-1].update(
                direct=sum(p.kind == "BS" for p in paths),
                matched=sum(p.kind in ("SP", "VA") for p in paths),
                new=sum(p.kind == "new" for p in paths),
                clutter=sum(p.kind == "clutter" for p in paths),
            )
    write_csv(output / "trajectory.csv", rows)
    if estimates[0].particles is None:
        return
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
