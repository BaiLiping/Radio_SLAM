"""Paired one-lap trials. Run from an environment with radio-slam installed."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from radio_slam import RadioSLAM
from radio_slam.experiments.comparison import BA, NAMES
from radio_slam.experiments.comparison import CASES as COMPARISON_CASES
from radio_slam.experiments.simulation import demo_config, score, simulate
from radio_slam.io import write_csv
from radio_slam.shared.geometry import move, wrap

CASES = ("motion", "direct", "pmbm-prior", *COMPARISON_CASES)


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def trial(seed):
    config = demo_config()
    scans, truth = simulate(config, seed=seed)
    runs = {}
    for name in CASES[1:]:
        if name == BA:
            continue  # This is a second readout of the existing iSAM2 session.
        if name == "direct":
            cfg = replace(
                config,
                filter_name="pmbm",
                initial_mass=(0.0, 0.0),
                birth_mass=(0.0, 0.0),
                clutter_box=None,
            )
        elif name == "pmbm-prior":
            cfg = replace(config, filter_name="pmbm", initial_candidates=1, motion_candidates=1)
        else:
            cfg = replace(config, filter_name=name)
        slam = RadioSLAM(cfg, seed=seed + 1000)
        runs[name] = [slam.step(scan) for scan in scans]
        if name == "isam2":
            runs[BA] = slam.bundle_adjust()

    # Integrate the same controls from the same prior mean, without updates.
    x = np.asarray(config.initial_mean)
    t = config.initial_time
    deltas = []
    for scan in scans:
        x = move(x, scan.time_s - t, scan.speed, scan.turn_rate, scan.climb_rate)
        t = scan.time_s
        deltas.append(x - truth.states[scan.frame_id])
    deltas = np.stack(deltas)
    results = [
        dict(
            seed=seed,
            case="motion",
            position_m=rms(np.linalg.norm(deltas[:, :3], axis=1)),
            height_m=rms(deltas[:, 2]),
            heading_deg=rms(np.rad2deg(wrap(deltas[:, 3]))),
            clock_m=rms(deltas[:, 4]),
            final_va_gospa_m=None,
            final_sp_gospa_m=None,
            final_va=None,
            final_sp=None,
            first_ess=None,
            mean_ess=None,
            unconverged_scans=None,
        )
    ]
    for name, estimates in runs.items():
        rows = score(estimates, truth)
        map_stats = name != "direct"
        results.append(
            dict(
                seed=seed,
                case=name,
                position_m=rms([r["position_m"] for r in rows]),
                height_m=rms([r["height_m"] for r in rows]),
                heading_deg=rms([r["heading_deg"] for r in rows]),
                clock_m=rms([r["clock_m"] for r in rows]),
                final_va_gospa_m=rows[-1]["va_gospa_m"] if map_stats else None,
                final_sp_gospa_m=rows[-1]["sp_gospa_m"] if map_stats else None,
                final_va=sum(t.best.kind == "VA" for t in estimates[-1].landmarks)
                if map_stats
                else None,
                final_sp=sum(t.best.kind == "SP" for t in estimates[-1].landmarks)
                if map_stats
                else None,
                first_ess=estimates[0].effective_particles,
                mean_ess=float(np.mean([e.effective_particles for e in estimates]))
                if estimates[0].effective_particles is not None
                else None,
                unconverged_scans=sum(not e.converged for e in estimates),
            )
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--first-seed", type=int, default=300)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("results/benchmark.csv"))
    args = parser.parse_args()
    if "isam2" not in CASES:
        print('Running without GTSAM. Include iSAM2 with pip install -e ".[isam2]"')
    if args.jobs < 1 or args.trials < 1 or args.first_seed < 0:
        parser.error("Use positive jobs and trials and a nonnegative first seed")
    seeds = range(args.first_seed, args.first_seed + args.trials)
    results = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i, rows in enumerate(pool.map(trial, seeds), 1):
            results.extend(rows)
            print(f"Completed {i}/{args.trials} paired laps", flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    write_csv(args.output, results)
    print(
        "case                  pos(m)   z(m)   yaw(deg) clock(m) VA(m)  SP(m)  mean ESS   4+4   warnings"
    )
    for case in CASES:
        rows = [r for r in results if r["case"] == case]
        values = []
        for field in (
            "position_m",
            "height_m",
            "heading_deg",
            "clock_m",
            "final_va_gospa_m",
            "final_sp_gospa_m",
            "mean_ess",
        ):
            data = [r[field] for r in rows if r[field] is not None]
            fn = np.mean if field == "mean_ess" else rms
            values.append(f"{fn(data):7.3f}" if data else "      -")
        exact = sum(r["final_va"] == r["final_sp"] == 4 for r in rows)
        warnings = sum(r["unconverged_scans"] or 0 for r in rows)
        label = NAMES.get(case, case)
        print(
            f"{label:20} {' '.join(values)}   {exact if rows[0]['final_va'] is not None else '-':>4}   {warnings}"
        )


if __name__ == "__main__":
    main()
