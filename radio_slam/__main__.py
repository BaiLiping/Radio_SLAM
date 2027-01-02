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
from .model import METHODS, Config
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
        key: value
        for key in (
            "particles",
            "initial_candidates",
            "motion_candidates",
            "scatterer_range",
            "bp_landmark_particles",
            "bp_max_iterations",
            "bp_tolerance",
            "isam2_min_hits",
        )
        if (value := getattr(args, key, None)) is not None
    }
    if args.command == "replay":
        config, seed = read_config(args.config)
        if config.filter_name == "direct-slam" or args.filter == "direct-slam" or args.signals:
            if (
                config.filter_name != "direct-slam"
                or args.filter not in (None, "direct-slam")
                or args.signals is None
            ):
                raise ValueError(
                    "Direct-SLAM needs a direct-slam config and --signals signals.npy. Path filters need a path config and --scans."
                )
            if overrides:
                raise ValueError("Path filter settings cannot be used with Direct-SLAM")
            from .experiments.direct import run_direct

            run_direct(output, config, seed, args.signals, plot=args.plot)
            return
    elif args.filter == "direct-slam":
        if overrides or args.seed is not None or args.filter_seed is not None:
            raise ValueError(
                "Direct-SLAM uses fixed particle counts and --trial for both seeds. Omit path filter settings."
            )
        from .experiments.direct import demo_direct

        demo_direct(
            output, args.frames, args.bandwidth_mhz, args.trial, args.intensity_model, args.plot
        )
        return
    elif any(v is not None for v in (args.bandwidth_mhz, args.trial, args.intensity_model)):
        raise ValueError(
            "--trial, --bandwidth-mhz and --intensity-model require --filter direct-slam"
        )
    if args.plot:
        from .experiments.plot import plot_results

    if args.filter is not None:
        overrides["filter_name"] = args.filter
    if args.command == "demo":
        from .experiments.simulation import demo_config, score, simulate

        config = demo_config(**overrides)
        seed = 123 if args.filter_seed is None else args.filter_seed
        scans, reference = simulate(
            config, seed=7 if args.seed is None else args.seed, frames=args.frames
        )
    else:
        config = replace(config, **overrides)
        scans = read_scans(args.scans)
        reference = None

    if config.filter_name == "ba":
        from radio_slam import BundleAdjustment

        try:
            solver = BundleAdjustment(config)
        except ImportError as error:
            raise ValueError(str(error)) from error
        estimates = solver.solve(scans)
    else:
        slam = RadioSLAM(config, seed=seed)
        estimates = [slam.step(scan) for scan in scans]
    if not estimates:
        raise ValueError("The input contains no scans")
    output.mkdir(parents=True, exist_ok=True)
    save_results(output, config, seed, estimates)

    final = estimates[-1]
    if config.filter_name == "ba":
        method = "Offline bundle adjustment | GTSAM | GNN association"
    elif final.isam2_association is not None:
        method = "GTSAM iSAM2 | GNN association"
    else:
        method = f"{config.filter_name} | {config.particles} particles"
    print(
        f"{method} | {len(estimates)} scans "
        f"| frames {estimates[0].frame_id}..{final.frame_id} | {len(final.landmarks)} final landmarks"
    )
    metrics = None
    if reference is not None:
        write_jsonl(output / "scans.jsonl", map(scan_record, scans))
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
        if config.filter_name == "ba":
            print("Warning: Bundle adjustment did not converge. See trajectory.csv.")
        else:
            print(
                f"Warning: {config.filter_name} association reached its iteration limit. See trajectory.csv."
            )
    if args.plot:
        plot_results(output / "overview.png", config, estimates, reference, metrics)
    print(f"Results saved in {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    methods = sorted(METHODS, key=lambda name: name != Config.filter_name)
    demo = commands.add_parser(
        "demo", help="Run the synthetic lap or UCSD Direct-SLAM signal example"
    )
    demo.add_argument(
        "--particles", type=int, help="Receiver particles for RFS and BP (default 64)"
    )
    demo.add_argument(
        "--initial-candidates",
        type=int,
        help="First-scan proposals per particle (default 64), 1 for ordinary prior sampling",
    )
    demo.add_argument(
        "--motion-candidates",
        type=int,
        help="Process proposals per ancestor (default 32), 1 for ordinary motion sampling",
    )
    demo.add_argument(
        "--scatterer-range",
        type=float,
        help="3D visibility radius for scatterers in metres (default 50)",
    )
    demo.add_argument("--seed", type=int, help="Lap simulation seed (default 7)")
    demo.add_argument("--filter-seed", type=int, help="Lap particle seed (default 123)")
    demo.add_argument(
        "--frames", type=int, default=40, help="Frames (default 40, Direct-SLAM 1 to 679)"
    )
    direct = demo.add_argument_group("UCSD Direct-SLAM signal demo")
    direct.add_argument(
        "--bandwidth-mhz", type=int, choices=(300, 400, 600), help="Default 300"
    )
    direct.add_argument(
        "--trial", type=int, help="Signal and tracker trial from 1 to 100 (default 1)"
    )
    direct.add_argument("--intensity-model", choices=("A", "B", "C"), help="Default B")
    compare = commands.add_parser(
        "compare",
        help="Compare installed path methods on paired laps",
    )
    compare.add_argument("--trials", type=int, default=30, help="Paired laps, default 30")
    compare.add_argument("--first-seed", type=int, default=300, help="First simulation seed")
    compare.add_argument("--jobs", type=int, default=1, help="Parallel worker processes")
    compare.add_argument(
        "--output", type=Path, required=True, help="New or empty result directory"
    )
    indoor = commands.add_parser(
        "indoor", help="Compare all seven methods in 2D on 60GHz_Indoor_Data"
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
    replay = commands.add_parser("replay", help="Process unlabelled scans or Direct-SLAM I/Q")
    replay.add_argument(
        "--config", type=Path, required=True, help="JSON with config and filter_seed"
    )
    source = replay.add_mutually_exclusive_group(required=True)
    source.add_argument("--scans", type=Path, help="One JSON record per path scan")
    source.add_argument("--signals", type=Path, help="Direct-SLAM two-anchor I/Q array (.npy)")
    for command in (demo, replay):
        selection = command.add_mutually_exclusive_group()
        selection.add_argument(
            "--filter",
            choices=methods,
            help=(
                f"SLAM method (default {Config.filter_name})"
                if command is demo
                else f"Override config.filter_name (default {Config.filter_name} if omitted from JSON)"
            ),
        )
        selection.add_argument(
            "--bundle-adjustment",
            dest="filter",
            action="store_const",
            const="ba",
            help="Solve all scans together with offline GTSAM bundle adjustment (alias for --filter ba)",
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
