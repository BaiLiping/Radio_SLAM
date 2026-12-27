"""Run a radio SLAM demo, compare filters or replay recorded measurements."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from .experiments.indoor import PATH_SETS
from .io import (
    read_config,
    read_scans,
    save_results,
    scan_record,
    write_csv,
    write_jsonl,
)
from .model import FILTERS, Config
from .slam import RadioSLAM


def run(args):
    output = args.output
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Choose an empty output directory ({output} already contains data)")
    if args.command == "compare":
        from .experiments.comparison import compare

        compare(output, trials=args.trials, first_seed=args.first_seed, jobs=args.jobs)
        return
    if args.command == "indoor":
        from .experiments.indoor_comparison import compare_indoor

        compare_indoor(
            args.data,
            output,
            paths=args.paths,
            particles=args.particles,
            bp_landmark_particles=args.bp_landmark_particles,
            seed=args.filter_seed,
            jobs=args.jobs,
            position_std=args.position_std,
            yaw_std_deg=args.yaw_std_deg,
        )
        return
    overrides = {
        key: getattr(args, key)
        for key in (
            "bp_landmark_particles",
            "bp_max_iterations",
            "bp_tolerance",
            "isam2_min_hits",
        )
        if getattr(args, key) is not None
    }
    if args.filter is not None:
        overrides["filter_name"] = args.filter
    if args.command == "demo":
        from .experiments.simulation import demo_config, simulate

        config = demo_config(
            particles=args.particles,
            initial_candidates=args.initial_candidates,
            motion_candidates=args.motion_candidates,
            scatterer_range=args.scatterer_range,
            **overrides,
        )
        seed = args.filter_seed
    else:
        config, seed = read_config(args.config)
        config = replace(config, **overrides)

    if args.bundle_adjustment and config.filter_name != "isam2":
        raise ValueError("--bundle-adjustment requires --filter isam2")
    plot_results = None
    if args.plot:
        from .experiments.plot import plot_results

    if args.command == "demo":
        scans, reference = simulate(config, seed=args.seed, frames=args.frames)
    else:
        scans = read_scans(args.scans)
        reference = None

    slam = RadioSLAM(config, seed=seed)
    estimates = [slam.step(scan) for scan in scans]
    if not estimates:
        raise ValueError("The input contains no scans")
    output.mkdir(parents=True, exist_ok=True)
    if reference is not None:
        write_jsonl(output / "scans.jsonl", map(scan_record, scans))
    _save_pass(output, config, seed, estimates, reference, plot_results)
    if args.bundle_adjustment:
        adjusted = slam.bundle_adjust()
        offline = output / "bundle_adjustment"
        offline.mkdir()
        _save_pass(offline, config, seed, adjusted, reference, plot_results, offline=True)


def _save_pass(output, config, seed, estimates, reference, plot_results, *, offline=False):
    save_results(output, config, seed, estimates)
    final = estimates[-1]
    method = (
        "GTSAM iSAM2 | discrete MAP association"
        if final.isam2_association is not None
        else f"{config.filter_name} | {config.particles} particles"
    )
    if offline:
        method = "Offline bundle adjustment | fixed iSAM2 associations"
    print(
        f"{method} | {len(estimates)} scans "
        f"| frames {estimates[0].frame_id}..{final.frame_id} | {len(final.landmarks)} final landmarks"
    )
    metrics = None
    if reference is not None:
        from .experiments.simulation import score

        metrics = score(estimates, reference)
        write_csv(output / "metrics.csv", metrics)
        for key, name, unit in (
            ("position_m", "Position", "m"),
            ("height_m", "Height", "m"),
            ("heading_deg", "Heading", "deg"),
            ("clock_m", "Clock bias", "m"),
        ):
            rmse = np.sqrt(np.mean([row[key] ** 2 for row in metrics]))
            print(f"{name} RMSE {rmse:.3f} {unit}")
    if not all(e.converged for e in estimates):
        print(
            f"Warning: {config.filter_name} association reached its iteration limit. See trajectory.csv."
        )
    if plot_results is not None:
        plot_results(
            output / "overview.png", config, estimates, reference, metrics, offline=offline
        )
    print(f"Results saved in {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    methods = sorted(FILTERS, key=lambda name: name != Config.filter_name)
    demo = commands.add_parser("demo", help="Run the synthetic one-lap example")
    demo.add_argument(
        "--filter", choices=methods, help=f"SLAM method (default {Config.filter_name})"
    )
    demo.add_argument(
        "--particles", type=int, default=64, help="Receiver particles for RFS and BP"
    )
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
        "compare",
        help="Compare all installed methods on paired laps",
    )
    compare.add_argument("--trials", type=int, default=30, help="Paired laps, default 30")
    compare.add_argument("--first-seed", type=int, default=300, help="First simulation seed")
    compare.add_argument("--jobs", type=int, default=1, help="Parallel worker processes")
    compare.add_argument(
        "--output", type=Path, required=True, help="New or empty result directory"
    )
    indoor = commands.add_parser(
        "indoor", help="Compare all six methods in 2D on 60GHz_Indoor_Data"
    )
    indoor.add_argument(
        "--data", type=Path, required=True, help="Directory containing DATASET.json"
    )
    indoor.add_argument(
        "--output", type=Path, required=True, help="New or empty result directory"
    )
    indoor.add_argument(
        "--paths",
        choices=(*PATH_SETS, "paired", "tables"),
        default="canonical",
        help="Use combined for MATLAB strongest beam plus IEEE 99%%, paired for both survey peak sets, or tables for all table runs",
    )
    indoor.add_argument("--particles", type=int, default=64)
    indoor.add_argument("--bp-landmark-particles", type=int, default=128)
    indoor.add_argument("--filter-seed", type=int, default=123)
    indoor.add_argument("--jobs", type=int, default=1, help="Concurrent filter runs")
    indoor.add_argument(
        "--position-std",
        type=float,
        default=0.05,
        help="Motion standard deviation per horizontal axis in m per step",
    )
    indoor.add_argument(
        "--yaw-std-deg",
        type=float,
        default=1.0,
        help="Yaw process standard deviation in degrees per step",
    )
    replay = commands.add_parser("replay", help="Process unlabelled radio scans")
    replay.add_argument(
        "--config", type=Path, required=True, help="JSON with config and filter_seed"
    )
    replay.add_argument("--scans", type=Path, required=True, help="One JSON record per scan")
    replay.add_argument(
        "--filter",
        choices=methods,
        help=f"Override config.filter_name (defaults to {Config.filter_name} if omitted from JSON)",
    )
    for command in (demo, replay):
        command.add_argument(
            "--bundle-adjustment",
            action="store_true",
            help="After iSAM2, save offline estimates with fixed associations in bundle_adjustment/",
        )
        command.add_argument(
            "--isam2-min-hits",
            type=int,
            help="Hits before reporting an iSAM2 landmark (default 3, minimum 2)",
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
