"""Run a radio SLAM demo, compare filters or replay recorded measurements."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from .io import (
    matlab_scans,
    read_config,
    read_scans,
    save_results,
    scan_record,
    write_csv,
    write_jsonl,
)
from .model import FILTERS
from .slam import RadioSLAM


def run(args):
    output = args.output
    if args.command == "convert-matlab":
        if output.exists():
            raise ValueError(f"Choose a new output file ({output} already exists)")
        scans = list(
            matlab_scans(
                args.input,
                variable=args.variable,
                first_frame=args.first_frame,
                first_time=args.first_time,
                period=args.period,
                speed=args.speed,
                turn_rate=args.turn_rate,
                climb_rate=args.climb_rate,
            )
        )
        output.parent.mkdir(exist_ok=True, parents=True)
        write_jsonl(output, map(scan_record, scans))
        print(f"Saved {len(scans)} scans to {output}")
        return
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Choose an empty output directory ({output} already contains data)")
    if args.command == "compare":
        from .comparison import compare

        compare(output, trials=args.trials, first_seed=args.first_seed, jobs=args.jobs)
        return
    if args.plot:
        from .plot import plot_results

    overrides = {
        key: getattr(args, key)
        for key in ("bp_landmark_particles", "bp_max_iterations", "bp_tolerance")
        if getattr(args, key) is not None
    }
    if args.filter is not None:
        overrides["filter_name"] = args.filter
    if args.command == "demo":
        from .simulation import demo_config, score, simulate

        config = demo_config(
            particles=args.particles,
            initial_candidates=args.initial_candidates,
            motion_candidates=args.motion_candidates,
            scatterer_range=args.scatterer_range,
            **overrides,
        )
        seed = args.filter_seed
        scans, reference = simulate(config, seed=args.seed, frames=args.frames)
    else:
        config, seed = read_config(args.config)
        config = replace(config, **overrides)
        scans = read_scans(args.scans)
        reference = None

    slam = RadioSLAM(config, seed=seed)
    estimates = [slam.step(scan) for scan in scans]
    if not estimates:
        raise ValueError("The input contains no scans")
    output.mkdir(parents=True, exist_ok=True)
    save_results(output, config, seed, estimates)

    final = estimates[-1]
    print(
        f"{config.filter_name} | {config.particles} particles | {len(estimates)} scans "
        f"| frames {estimates[0].frame_id}..{final.frame_id} | {len(final.landmarks)} final landmarks"
    )
    metrics = None
    if reference is not None:
        write_jsonl(output / "scans.jsonl", map(scan_record, scans))
        metrics = score(estimates, reference)
        write_csv(output / "metrics.csv", metrics)
        for key, name, unit in (
            ("position_m", "Position", "m"),
            ("heading_deg", "Heading", "deg"),
            ("clock_m", "Clock bias", "m"),
        ):
            rmse = np.sqrt(np.mean([row[key] ** 2 for row in metrics]))
            print(f"{name} RMSE {rmse:.3f} {unit}")
    if not all(e.converged for e in estimates):
        print(
            f"Warning: {config.filter_name} association reached its iteration limit. See trajectory.csv."
        )
    if args.plot:
        plot_results(output / "overview.png", config, estimates, reference, metrics)
    print(f"Results saved in {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Run the synthetic one-lap example")
    demo.add_argument("--particles", type=int, default=64)
    demo.add_argument(
        "--initial-candidates",
        type=int,
        default=64,
        help="First-scan proposals per particle, 1 for ordinary prior sampling",
    )
    demo.add_argument(
        "--motion-candidates",
        type=int,
        default=32,
        help="Process proposals per ancestor, 1 for ordinary motion sampling",
    )
    demo.add_argument(
        "--scatterer-range",
        type=float,
        default=50.0,
        help="3D visibility radius for scatterers in metres (default 50)",
    )
    demo.add_argument("--seed", type=int, default=7, help="Simulation seed")
    demo.add_argument("--filter-seed", type=int, default=123, help="Independent particle seed")
    demo.add_argument("--frames", type=int, default=40)
    compare = commands.add_parser(
        "compare", help="Compare all five filters by frame on paired synthetic laps"
    )
    compare.add_argument("--trials", type=int, default=30, help="Paired laps, default 30")
    compare.add_argument("--first-seed", type=int, default=300, help="First simulation seed")
    compare.add_argument("--jobs", type=int, default=1, help="Parallel worker processes")
    compare.add_argument(
        "--output", type=Path, required=True, help="New or empty result directory"
    )
    replay = commands.add_parser("replay", help="Process unlabelled radio scans")
    replay.add_argument(
        "--config", type=Path, required=True, help="JSON with config and filter_seed"
    )
    replay.add_argument("--scans", type=Path, required=True, help="One JSON record per scan")
    convert = commands.add_parser(
        "convert-matlab", help="Convert a 5 by M measurement cell vector to JSONL"
    )
    convert.add_argument("--input", type=Path, required=True)
    convert.add_argument("--variable", default="measurements")
    convert.add_argument("--first-frame", type=int, default=1)
    convert.add_argument(
        "--first-time", type=float, required=True, help="Time of first scan in seconds"
    )
    convert.add_argument("--period", type=float, required=True, help="Seconds between scans")
    convert.add_argument("--speed", type=float, default=0.0, help="Horizontal speed in m/s")
    convert.add_argument("--turn-rate", type=float, default=0.0, help="Yaw rate in rad/s")
    convert.add_argument("--climb-rate", type=float, default=0.0, help="Vertical speed in m/s")
    convert.add_argument("--output", type=Path, required=True, help="New JSONL file")
    for command in (demo, replay):
        command.add_argument(
            "--filter", choices=FILTERS, help="Map backend (default pmbm or replay config)"
        )
        command.add_argument(
            "--bp-landmark-particles", type=int, help="Particles per landmark mode for bp-pf"
        )
        command.add_argument("--bp-max-iterations", type=int, help="BP graph iteration limit")
        command.add_argument(
            "--bp-tolerance", type=float, help="BP message convergence tolerance"
        )
        command.add_argument(
            "--output", type=Path, required=True, help="New or empty result directory"
        )
        command.add_argument("--plot", action="store_true", help="Save a headless overview PNG")
    try:
        run(parser.parse_args(argv))
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        parser.error('Install plotting support with pip install -e ".[plot]"')
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
