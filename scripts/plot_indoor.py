"""Compare indoor SLAM errors by frame from saved path and raw I/Q runs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from radio_slam.experiments.comparison import BA, NAMES

METHODS = ("isam2", BA, "pmbm", "gnn-pmb", "pmb", "bp-ekf", "bp-pf")
ROOT = Path(__file__).resolve().parents[1]
MOTION = {
    "survey": ("Survey increments", "#7346a6", "-"),
    "radio": ("Initial pose only", "#ae5800", "--"),
}
# Legend and RMSE values use the same order in every panel.
SOURCES = {
    "canonical": ("Original", "#1e4d7b", "--", None),
    "expanded": ("Expanded", "#bb4123", "-", None),
    "combined": ("MATLAB strongest beam + IEEE 99%", "#007f68", "-", "o"),
}


def read_run(folder):
    """Align the seven trajectories by frame ID, independent of the CSV row order."""
    with (folder / "frame-results.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    frames = sorted({int(row["frame_id"]) for row in rows})
    keys = [(name, frame) for name in METHODS for frame in frames]
    by_key = {(r["method"], int(r["frame_id"])): r for r in rows}
    if not frames or len(rows) != len(by_key) or set(by_key) != set(keys):
        raise ValueError(f"Missing, duplicate or unknown method/frame in {folder}")
    positions = [int(by_key[METHODS[0], frame]["position"]) for frame in frames]
    counts = [int(by_key[METHODS[0], frame]["paths"]) for frame in frames]
    errors = {}
    for method in METHODS:
        group = [by_key[method, frame] for frame in frames]
        if [int(r["position"]) for r in group] != positions or [
            int(r["paths"]) for r in group
        ] != counts:
            raise ValueError(f"Inconsistent source frames in {folder}")
        errors[method] = np.array([float(r["position_error_m"]) for r in group])
        if not np.isfinite(errors[method]).all() or (errors[method] < 0).any():
            raise ValueError(f"Invalid position error in {folder}")
    # Generated runs have one config per filter. The published tables share one.
    config = folder / "isam2/config.json"
    if not config.exists():
        config = folder / "config.json"
    if not config.exists():
        config = folder.parent / "config.json"
    settings = json.loads(config.read_text(encoding="utf-8"))
    return frames, positions, settings, sum(counts), errors


def read_direct(folder, frames, positions, seed):
    """Align signal runs with the path methods, preserving each independent seed."""
    with (folder / "frames.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    seeds = sorted({int(row["seed"]) for row in rows})
    if seed not in seeds:
        raise ValueError(f"No Direct-SLAM results for particle seed {seed}")
    by_key = {(r["mode"], int(r["seed"]), int(r["frame_id"])): r for r in rows}
    modes = [name + suffix for suffix in ("", "-pa") for name in MOTION]
    expected = {(mode, s, f) for mode in modes for s in seeds for f in frames}
    if len(by_key) != len(rows) or set(by_key) != expected:
        raise ValueError("Missing, duplicate or unknown Direct-SLAM mode, seed or frame")
    errors = {}
    for mode in modes:
        values = []
        for s in seeds:
            group = [by_key[mode, s, f] for f in frames]
            if [int(r["position"]) for r in group] != positions:
                raise ValueError("Direct-SLAM survey positions do not match the path runs")
            values.append([float(r["position_error_m"]) for r in group])
        errors[mode] = np.asarray(values)
        if not np.isfinite(errors[mode]).all() or (errors[mode] < 0).any():
            raise ValueError("Invalid Direct-SLAM position error")
    return seeds.index(seed), errors


def _direct_table(ax, signals, seed, ink):
    """Average survey RMSEs across particle seeds after scoring each run separately."""
    index, errors = signals
    ax.set_axis_off()
    ax.set_title(
        "Raw I/Q · position RMSE (m)", loc="left", fontsize=14, weight="bold", pad=13, color=ink
    )

    def row(y, label, values, *, color=ink, bold=False):
        ax.plot([0, 1], [y - 0.074] * 2, color="#dde6ed", lw=0.8, transform=ax.transAxes)
        for x, value in zip([0, 0.67, 0.97], [label, *values], strict=True):
            ax.text(
                x,
                y,
                value,
                ha="right" if x else "left",
                va="center",
                weight="bold" if bold else "normal",
                color=color if not x else ink,
                transform=ax.transAxes,
                fontsize=11,
            )

    n = len(errors["radio"])
    for top, label, suffix in [
        (0.96, "Direct-SLAM", ""),
        (0.44, "Station only (no map)", "-pa"),
    ]:
        row(top, label, [f"Seed {seed}", f"{n}-seed mean"], bold=True)
        for i, (mode, (name, color, _)) in enumerate(MOTION.items(), 1):
            rmse = np.sqrt(np.mean(errors[mode + suffix] ** 2, axis=1))
            row(
                top - i * 0.148, name, [f"{rmse[index]:.3f}", f"{rmse.mean():.3f}"], color=color
            )


def _rmse_table(ax, runs, ink):
    """Whole-survey RMSE for the path methods in the same source colours."""
    ax.set_axis_off()
    ax.set_title(
        "Path methods · position RMSE (m)",
        loc="left",
        fontsize=14,
        weight="bold",
        pad=13,
        color=ink,
    )
    columns = np.linspace(0.5, 0.97, len(runs))
    labels = {"canonical": "Original", "expanded": "Expanded", "combined": "Combined"}
    for x, name in zip(columns, runs, strict=True):
        ax.text(
            x,
            0.95,
            labels[name],
            ha="right",
            color=SOURCES[name][1],
            weight="bold",
            transform=ax.transAxes,
            fontsize=11,
        )
    for i, method in enumerate(METHODS):
        y = 0.81 - i * 0.13
        ax.plot([0, 1], [y + 0.09] * 2, color="#dde6ed", lw=0.8, transform=ax.transAxes)
        ax.text(
            0, y, NAMES[method], color=ink, va="center", transform=ax.transAxes, fontsize=11
        )
        for x, run in zip(columns, runs.values(), strict=True):
            rmse = np.sqrt(np.mean(run[-1][method] ** 2))
            ax.text(
                x,
                y,
                f"{rmse:.3f}",
                ha="right",
                va="center",
                color=ink,
                transform=ax.transAxes,
                fontsize=11,
            )


def plot(directory, tables=None, direct=None):
    """Include signal results when supplied or when rebuilding the published plot."""
    if direct is None and directory.resolve() == ROOT / "docs/indoor":
        direct = ROOT / "Experiment/outputs/indoor-direct"
    if tables is None and (directory / "tables").is_dir():
        tables = directory / "tables"
    folders = {key: directory / key for key in ("canonical", "expanded")}
    if tables is not None:
        folders["combined"] = tables / "combined"
    runs = {key: read_run(folder) for key, folder in folders.items()}
    frames, positions, settings, _, _ = runs["canonical"]
    for key, run in runs.items():
        if run[:3] != (frames, positions, settings):
            raise ValueError(f"Frame, position or configuration mismatch for {key}")
    seed = settings["filter_seed"]
    signals = read_direct(direct, frames, positions, seed) if direct is not None else None
    ink, muted = "#172e42", "#526675"
    fig = Figure(figsize=(14, 16.4 if signals else 13.6), dpi=150, facecolor="white")
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(5 if signals else 4, 2)
    axes = (
        grid[:4, :]
        .subgridspec(4, 2, hspace=0.54, wspace=0.12)
        .subplots(sharex=True, sharey=True)
    )
    fig.subplots_adjust(
        left=0.061,
        right=0.97,
        top=0.83,
        bottom=0.042 if signals else 0.065,
        hspace=0.82,
        wspace=0.12,
    )
    fig.text(0.05, 0.953, "2D indoor SLAM at 60 GHz", fontsize=23, weight="bold", color=ink)
    fig.text(
        0.05,
        0.92,
        f"Horizontal position error (m)   /   {len(frames)} survey frames   /   Particle seed {seed}   /   Path methods use exact survey increments",
        fontsize=12,
        color=muted,
    )
    for ax, name in zip(axes.flat[:-1], METHODS, strict=True):
        ax.set_title(NAMES[name], loc="left", fontsize=14, weight="bold", pad=13, color=ink)
        for source, (_, _, _, count, errors) in runs.items():
            label, color, style, marker = SOURCES[source]
            values = errors[name]
            ax.plot(
                frames,
                values,
                label=f"{label} · {count:,} paths",
                color=color,
                lw=2,
                ls=style,
                marker=marker,
                markevery=4,
                ms=4,
                mec="white",
                mew=0.55,
            )
    if signals:
        index, errors = signals
        ax = axes[-1, -1]
        ax.set_title(
            "Direct-SLAM · raw I/Q", loc="left", fontsize=14, weight="bold", pad=13, color=ink
        )
        for mode, (name, color, style) in MOTION.items():
            ax.plot(frames, errors[mode][index], label=name, color=color, ls=style, lw=2.2)
        ax.legend(
            loc="lower right",
            bbox_to_anchor=(1, 1.035),
            borderaxespad=0,
            frameon=False,
            ncols=2,
            fontsize=10,
            labelcolor=ink,
            columnspacing=1.2,
        )
        _rmse_table(fig.add_subplot(grid[4, 0]), runs, ink)
        _direct_table(fig.add_subplot(grid[4, 1]), signals, seed, ink)
    else:
        _rmse_table(axes[-1, -1], runs, ink)
    for ax in axes.flat:
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dde6ed")
        ax.tick_params(length=0, colors=muted, labelsize=10, pad=6)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.margins(x=0.01)
    axes[0, 0].set_ylim(bottom=0)
    axes[0, 0].set_xticks([frames[0], *(i for i in frames[1:-1] if i % 5 == 0), frames[-1]])
    for ax in (axes[-1, 0], axes[-1 if signals else -2, 1]):
        ax.tick_params(labelbottom=True)
        ax.set_xlabel("Survey frame", color=muted, labelpad=9)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="center left",
        bbox_to_anchor=(0.04, 0.881),
        frameon=False,
        ncols=len(runs),
        fontsize=12,
        handlelength=3,
        columnspacing=1.5,
        labelcolor=ink,
    )
    fig.savefig(directory / "comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Paired indoor result directory")
    parser.add_argument(
        "--tables",
        type=Path,
        help="Output of indoor --paths tables (defaults to DIRECTORY/tables when present)",
    )
    parser.add_argument("--direct", type=Path, help="Results from Experiment.indoor_trials")
    args = parser.parse_args()
    plot(args.directory, args.tables, args.direct)
