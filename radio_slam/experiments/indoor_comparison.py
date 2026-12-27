"""Compare six online filters and standalone offline BA on the same indoor survey."""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from .. import BundleAdjustment
from ..io import save_results, scan_record, write_csv, write_json, write_jsonl
from ..model import FILTERS, available_filters
from ..shared.geometry import move, wrap
from ..slam import RadioSLAM
from .comparison import BA, NAMES, STYLES
from .indoor import TABLE_RUNS, indoor_config, load_indoor

METHODS = (*FILTERS, BA)


def _track(job):
    """The filter receives only its initialization, controls and observed paths."""
    output, config, seed, scans = job
    if config.filter_name == BA:
        # Solve the entire survey directly from its unlabelled observations.
        estimates = BundleAdjustment(config).solve(scans)
    else:
        solver = RadioSLAM(config, seed=seed)
        estimates = [solver.step(scan) for scan in scans]
    output.mkdir()
    save_results(output, config, seed, estimates)
    return [
        dict(
            method=config.filter_name,
            frame_id=e.frame_id,
            x_m=float(e.mean[0]),
            y_m=float(e.mean[1]),
            yaw_deg=float(np.rad2deg(e.mean[-2])),
            xy_std_m=float(np.sqrt(np.trace(e.covariance[:2, :2]))),
            va=sum(t.best.kind == "VA" for t in e.landmarks),
            sp=sum(t.best.kind == "SP" for t in e.landmarks),
            ess=e.effective_particles,
            converged=bool(e.converged),
        )
        for e in estimates
    ]


def _score(data, config, trajectories):
    """Join estimates to survey positions only after every method has finished."""
    state = np.array(config.initial_mean)
    reference, results, table = [], [], []
    for i, scan in enumerate(data.scans):
        x, y, yaw = data.survey[i]
        if i:
            state = move(
                state,
                scan.time_s - data.scans[i - 1].time_s,
                scan.speed,
                scan.turn_rate,
                scan.climb_rate,
                scan.lateral_speed,
            )
        frame = dict(
            frame_id=scan.frame_id, position=data.positions[i], paths=len(scan.measurements)
        )
        reference.append(
            dict(
                **frame,
                x_m=x,
                y_m=y,
                yaw_deg=np.rad2deg(yaw),
                controls_only_error_m=np.hypot(state[0] - x, state[1] - y),
            )
        )
        errors = {}
        for trajectory in trajectories:
            row = trajectory[i]
            if row["frame_id"] != scan.frame_id:
                raise ValueError("Unpaired indoor estimates")
            distance = np.hypot(row["x_m"] - x, row["y_m"] - y)
            angle = np.rad2deg(wrap(np.deg2rad(row["yaw_deg"]) - yaw))
            results.append(
                {**frame, **row, "position_error_m": distance, "yaw_error_deg": abs(angle)}
            )
            errors[row["method"]] = distance
        table.append({**frame, **errors})

    summary = []
    for name in METHODS:
        group = [r for r in results if r["method"] == name]
        errors = np.array([r["position_error_m"] for r in group])
        summary.append(
            dict(
                method=name,
                frames=len(group),
                position_rmse_m=np.sqrt(np.mean(errors**2)),
                yaw_rmse_deg=np.sqrt(np.mean(np.square([r["yaw_error_deg"] for r in group]))),
                median_position_error_m=np.median(errors),
                max_position_error_m=errors.max(),
                final_va=group[-1]["va"],
                final_sp=group[-1]["sp"],
                unconverged=sum(not r["converged"] for r in group),
            )
        )
    return reference, results, table, summary


def _report(output, runs, seed, config):
    template = Path(__file__).with_name("indoor.html").read_text(encoding="utf-8")
    payload = dict(
        station=config.base_station[:2],
        runs=runs,
        seed=seed,
        particles=config.particles,
        bp_landmark_particles=config.bp_landmark_particles,
        sigma=[config.process_std[0], round(np.rad2deg(config.process_std[-2]), 6)],
        names=NAMES,
        colors={k: v[0] for k, v in STYLES.items()},
    )
    html = template.replace("__EXPERIMENT__", json.dumps(payload, allow_nan=False))
    (output / "index.html").write_text(html, encoding="utf-8")


def _compare_peaks(output, runs):
    """Report signed changes for matching methods and frames."""
    original, expanded = runs["canonical"], runs["expanded"]
    rows = []
    for a, b in zip(original["estimates"], expanded["estimates"], strict=True):
        if (a["method"], a["frame_id"]) != (b["method"], b["frame_id"]):
            raise ValueError("Mismatched peak comparisons")
        rows.append(
            dict(
                frame_id=a["frame_id"],
                position=a["position"],
                method=a["method"],
                original_paths=a["paths"],
                extra_peaks=b["paths"] - a["paths"],
                original_xy_m=a["position_error_m"],
                expanded_xy_m=b["position_error_m"],
                change_xy_m=b["position_error_m"] - a["position_error_m"],
                original_yaw_deg=a["yaw_error_deg"],
                expanded_yaw_deg=b["yaw_error_deg"],
                change_yaw_deg=b["yaw_error_deg"] - a["yaw_error_deg"],
            )
        )
    write_csv(output / "peak-impact.csv", rows)


def compare_indoor(
    root,
    output,
    *,
    paths="canonical",
    particles=64,
    bp_landmark_particles=128,
    seed=123,
    jobs=1,
    position_std=0.05,
    yaw_std_deg=1.0,
):
    """Save paired online and offline results with replay files for every method."""
    if jobs < 1 or seed < 0:
        raise ValueError("Use positive jobs and a nonnegative filter seed")
    if set(available_filters()) != set(FILTERS):
        raise ValueError(
            "The seven-method indoor comparison requires GTSAM 4.3. "
            "Install on supported Python 3.11–3.14."
        )
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Choose an empty output directory ({output} already contains data)")
    choices = {"paired": ("expanded", "canonical"), "tables": TABLE_RUNS}.get(paths, (paths,))
    inputs = {name: load_indoor(root, paths=name) for name in choices}
    data = inputs[choices[0]]
    config = indoor_config(
        data,
        particles=particles,
        position_std=position_std,
        yaw_std_deg=yaw_std_deg,
        bp_landmark_particles=bp_landmark_particles,
    )
    # Different path sets may read different files, but common inputs must be identical.
    hashes = {}
    for release in inputs.values():
        for path, digest in release.inputs.items():
            if hashes.setdefault(path, digest) != digest:
                raise ValueError("Dataset changed between reads")
    runs = {}
    for name, release in inputs.items():
        dest = output / name if len(inputs) > 1 else output
        print(
            f"Running {name} with {sum(len(s.measurements) for s in release.scans)} measurements",
            flush=True,
        )
        runs[name] = _run_set(release, dest, name, config, seed, jobs)
    if paths == "paired":
        _compare_peaks(output, runs)
    if len(runs) > 1:
        write_csv(
            output / "summary.csv",
            [dict(paths=name, **row) for name, run in runs.items() for row in run["summary"]],
        )
    _report(output, runs, seed, config)


def _run_set(data, output, paths, config, seed, jobs):
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "scans.jsonl", map(scan_record, data.scans))
    if data.combination:
        write_csv(output / "combination.csv", data.combination)
    write_json(
        output / "inputs.json",
        dict(
            dataset="https://github.com/BaiLiping/60GHz_Indoor_Data",
            format=data.format,
            sha256=data.inputs,
            paths=paths,
            frames=len(data.scans),
            measurements=sum(len(s.measurements) for s in data.scans),
            controls="Exact body-frame increments from the survey. One nominal second per transition.",
            prior="Known first survey pose and zero residual clock bias.",
            receiver_order=["x_m", "y_m", "yaw_rad", "clock_m"],
            landmark_order=["x_m", "y_m"],
            measurement_order=["path_length_m", "world_tx_azimuth_rad", "local_rx_azimuth_rad"],
        ),
    )
    tasks = [
        (output / name, replace(config, filter_name=name), seed, data.scans) for name in METHODS
    ]
    if jobs == 1:
        trajectories = list(map(_track, tasks))
    else:
        with ProcessPoolExecutor(max_workers=min(jobs, len(tasks))) as pool:
            trajectories = list(pool.map(_track, tasks))
    reference, results, table, summary = _score(data, config, trajectories)
    write_csv(output / "reference.csv", reference)
    write_csv(output / "frame-results.csv", results)
    write_csv(output / "position-errors-m.csv", table)
    write_csv(output / "summary.csv", summary)
    for r in summary:
        print(
            f"{NAMES[r['method']]:8s}  XY RMSE {r['position_rmse_m']:.3f} m  "
            f"yaw RMSE {r['yaw_rmse_deg']:.2f} deg  unconverged {r['unconverged']}"
        )
    print(f"Saved {len(results)} estimates across {len(reference)} survey frames in {output}")
    return dict(reference=reference, estimates=results, summary=summary)
