"""Plot the two 60 GHz experiments side by side from the paired per-frame CSV."""

import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from radio_slam.experiments.comparison import NAMES


def plot(directory):
    with (directory / "peak-impact.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    methods = ["isam2", "pmbm", "gnn-pmb", "pmb", "bp-ekf", "bp-pf"]
    ink, muted = "#172e42", "#526675"
    fig = Figure(figsize=(13, 10), dpi=150, facecolor="white")
    FigureCanvasAgg(fig)
    axes = fig.subplots(3, 2, sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.07, right=0.965, top=0.79, bottom=0.085, hspace=0.53, wspace=0.13
    )
    fig.text(0.055, 0.94, "2D indoor SLAM at 60 GHz", fontsize=23, weight="bold", color=ink)
    fig.text(
        0.055,
        0.9,
        "Horizontal position error (m)   /   Known survey increments   /   Seed 123",
        fontsize=12,
        color=muted,
    )
    frames = sorted({int(row["frame_id"]) for row in rows})
    for ax, name in zip(axes.flat, methods, strict=True):
        group = [r for r in rows if r["method"] == name]
        if [int(r["frame_id"]) for r in group] != frames:
            raise ValueError(f"Inconsistent frame order for {name}")
        count = sum(int(r["original_paths"]) for r in group)
        expanded = count + sum(int(r["extra_peaks"]) for r in group)
        ax.set_title(NAMES[name], loc="left", fontsize=14, weight="bold", pad=13, color=ink)
        for j, (field, label, color, style) in enumerate(
            (
                ("original_xy_m", f"Original · {count:,} paths", "#1e4d7b", "--"),
                ("expanded_xy_m", f"With extra peaks · {expanded:,} paths", "#b63b25", "-"),
            )
        ):
            values = np.array([float(r[field]) for r in group])
            ax.plot(frames, values, label=label, color=color, lw=2, ls=style)
            ax.text(
                0.77 + 0.23 * j,
                1.095,
                f"{np.sqrt(np.mean(values**2)):.3f} m",
                ha="right",
                color=color,
                weight="bold",
                transform=ax.transAxes,
                fontsize=11,
            )
        ax.text(0.555, 1.095, "RMSE", ha="right", color=muted, transform=ax.transAxes)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dde6ed")
        ax.tick_params(length=0, colors=muted, labelsize=10, pad=6)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.margins(x=0.01)
    axes[0, 0].set_ylim(bottom=0)
    axes[0, 0].set_xticks([frames[0], *(i for i in frames[1:-1] if i % 5 == 0), frames[-1]])
    for ax in axes[-1]:
        ax.set_xlabel("Survey frame", color=muted, labelpad=9)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="center left",
        bbox_to_anchor=(0.045, 0.86),
        frameon=False,
        ncols=2,
        fontsize=12,
        handlelength=3,
    )
    fig.savefig(directory / "comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Paired indoor result directory")
    plot(parser.parse_args().directory)
